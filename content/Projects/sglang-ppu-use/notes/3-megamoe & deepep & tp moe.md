# tp moe
TP MoE 就是把 dense MLP 的 Megatron TP 切法，套在每一个 expert 上：每个 rank 都有全部 256 个 expert，但每个 expert 只有 1/8。EP 正好反过来：每个 rank 只有 32 个 expert，但每个都是完整的。

## 先看一个 expert 长什么样

以 DeepSeek V3 为例，hidden = 7168，expert 的 intermediate = 2048，SwiGLU 结构：

```
h   = x · W_gate_up        # [M, 7168] × [7168, 2×2048] → [M, 2×2048]
a   = silu(gate) * up      # 逐元素，→ [M, 2048]
out = a · W_down           # [M, 2048] × [2048, 7168] → [M, 7168]
```

## TP8 怎么切这个 expert

沿 intermediate（2048）这一维切成 8 份，每个 rank 拿 256：

```
rank r:
  W_gate_up 的列 [r×256 : (r+1)×256]   → [7168, 2×256]
  W_down    的行 [r×256 : (r+1)×256]   → [256, 7168]
```

能这么切，是因为中间的 silu(gate)*up 是逐元素运算。第 j 个中间通道只依赖第 j 列的 gate 和 up，所以每个 rank 在自己那 256 个通道上能独立算完 gate_up → 激活 → down，中间不需要通讯。最后 down_proj 输出的是部分和（只用了 256/2048 的中间通道），8 个 rank 加起来才是完整结果。

## 一层 TP MoE 的完整流程

```
每个 rank 都有全部 token X [M, 7168]
  │
  ├─ router：每个 rank 都算一遍（结果一样），每个 token 选出 top-8 expert
  │
  ├─ 本地 grouped GEMM：按 expert 把 token 分组，
  │    对 256 个 expert 中被选中的每一个，用它的 1/8 切片算
  │    → 每个 token 得到 8 个 expert 的部分输出，按 router 权重加权求和
  │    → [M, 7168] 的部分和
  │
  └─ all-reduce（或 RS + AG）→ 每个 rank 拿到完整 MoE 输出
```

token 不搬家，也没有 dispatch/combine。通讯就是最后那一次 all-reduce，和 attention 的 o_proj 之后那次一模一样。你 profile 里看到的 MoE 后的 RS/AG 就是这一步。

## 和 EP 对比

| | TP8 MoE | EP8 MoE |
|---|---|---|
| 每 rank 存的权重 | 256 个 expert × 1/8 | 32 个 expert × 完整 |
| 每 rank 权重总量 | 全部的 1/8 | 全部的 1/8（一样） |
| token 在哪算 | 每个 rank 算全部 token | token 被发到 expert 所在的 rank |
| 通讯 | 一次 all-reduce（规整） | dispatch + combine 两次 a2a（不规整） |
| 单个 expert 的 GEMM 形状 | N 或 K 只有 256，很瘦 | 完整的 2048 |
| 负载不均衡 | 没有，每个 rank 干的活一样 | 热门 expert 所在的 rank 更忙 |

总计算量两者一样，只是分法不同。用一个比喻：TP 是每个专家都派 8 个分身，坐在 8 个工位，每个分身做 1/8 的步骤；EP 是每个专家本人只坐一个工位，题目送到他那去做。

## 为什么大规模部署更偏向 EP

- TP 下每个 expert 的权重切片太瘦（256），GEMM 的 tile 不好排，效率低。expert 的 intermediate 本来就小，再切 8 份更小。
- TP 下 router 在每个 rank 上重复算一遍，激活也要在每个 rank 上存全量的 [M, 7168]。
- 跨机扩展时，all-reduce 的规模是整个 TP 组，EP 的 a2a 只发给真正被选中的 expert，可以扩到几十上百张卡。

单机 8 卡、a2a 实现又不成熟时，TP MoE 是最稳的选择。这也是上一条建议第 2 步用"DP attention + TP MoE"的原因：attention 那边省掉重复 KV，MoE 这边仍然走你们已经调好的 RS/AG 路径。

# MegaMoE

> **先记一句：**MegaMoE 不改变 MoE 的计算含义；它把原本分开的通信、两段 GEMM、激活和结果合并，融合进一个持久运行的 GPU kernel，再让不同 warp 分工、按数据块流水执行。下面按你给的文章所描述的实现来讲。

## 1. 先看普通 MoE 一层做什么

每个 token 根据 router 选出 top-k expert，然后经历五步：发给 expert、做第一段全连接、做 SwiGLU、做第二段全连接、把结果送回并按路由权重合并。

~~~mermaid
flowchart LR
    X[输入 token] --> R[Router 选 top-k expert]
    R --> D[Dispatch：token 发往 expert 所在 rank]
    D --> F1[FC1：expert 第一段 GEMM]
    F1 --> A[SwiGLU × 路由权重]
    A --> F2[FC2：expert 第二段 GEMM]
    F2 --> C[Combine：结果返回并求和]
    C --> Y[MoE 输出]
~~~

传统实现把这些阶段拆成多个 kernel。阶段之间要等数据准备好；中间激活通常先写回显存，再由下一个 kernel 读出。通信也常由独立的通信 kernel 执行。

## 2. MegaMoE 改的是“怎么执行”

MegaMoE 将这些阶段放进**一个持久 kernel**：kernel 启动一次后持续处理任务，直到这一层的工作完成。它把 CTA 中的 warp 分成不同职责：

- **Dispatch warp**：准备路由元数据，并从源 rank 拉取 token 数据；
- **Loader warp**：把 token 和 expert 权重搬到 shared memory；
- **MMA warp**：发起矩阵乘；
- **Epilogue warp**：做 SwiGLU、量化、写回结果或执行局部合并；
- **Scheduler warp**：分配后续任务。

关键是这些 warp 不需要“等整层 dispatch 完了，才开始整层 GEMM”。某一块 token 到齐后，计算 warp 就能开始算这一块；通信 warp 同时准备后续数据。

## 3. 一块数据在 kernel 里的路径

~~~mermaid
flowchart LR
    subgraph COMM[通信 warp：准备下一批]
        M[写路由 metadata] --> P[从源 rank pull token]
        P --> R1[写入 routed L1 ring buffer]
    end

    subgraph COMPUTE[计算 warp：消费已到达的数据块]
        L[Token loader + weight loader] --> G1[FC1：MMA / GEMM]
        G1 --> S[SwiGLU × top-k 权重]
        S --> Q[量化并写入 L2 ring buffer]
        Q --> G2[FC2：MMA / GEMM]
        G2 --> O[写出 expert 部分结果]
    end

    R1 -->|该块 ready，counter 通知| L
    O --> B[写入原 token 所在 rank 的 combine buffer]
    B --> C[Combine：按 top-k 槽位读取并求和]
    C --> Y[最终 MoE 输出]
~~~

这里的 **ring buffer** 是循环复用的缓冲区：计算在消费第 N 块时，通信可以填充后续块。counter / barrier 负责表达“这块已写好，可以读”以及“这个槽位可以复用”，不必为整层数据设置一个大等待点。实际有更多同步细节，但先抓住“按块通知、按块开算”即可。

## 4. 跨 rank 通信为什么能放进 kernel

GPU kernel 本身只会读写指针。MegaMoE 在 kernel 启动前通过 **symmetric memory** 准备好各 rank 的对称缓冲区和远端地址表；因此 kernel 内的 warp 可以像访问已知地址一样，从远端缓冲区读取 token，或把 expert 结果写回源 rank 的 combine buffer。

**这没有消除跨卡通信。**数据仍要经过 GPU 互连传输，只是把原来独立通信 kernel 的工作交给融合 kernel 中的 warp，并能和计算按块重叠。

## 5. 收益从哪里来

1. **通信与计算按块重叠**：一批数据到达就能开算，不必等整个 dispatch 完成。
2. **少一次中间显存往返**：FC1 的 epilogue 可将 SwiGLU 后的量化结果直接写到 FC2 使用的缓冲区。
3. **减少 kernel 边界和尾部空转**：从多个 kernel launch 收敛到一次持久 kernel，SM 的工作也更连续。
4. **通信不再另占一组通信 kernel 资源**：通信 warp 与计算 warp 在同一 kernel 中协作。

因此，最核心的变化可以概括为：**把粗粒度的 stream / kernel 级重叠，推进到 kernel 内的 warp 级、数据块级流水线。**是否有收益取决于通信占比、batch、显存容量和硬件；文章中的实现还依赖较新的 GPU 指令与对称内存机制，不能把它当成对所有 MoE 场景都更快的通用替换。

参考：[MegaMoE：如何实现 warp 级通算融合](https://zhuanlan.zhihu.com/p/2067944896175068638)

