> 背景：主要结合 ==infrawaves 的 janus== 和 **==minimax 的 MFlashKV==（以及对应源码）分析当前 SSD-base kv storage 发展及对未来 pd 分离的思考**。
## basic experience
### ob1

核心结论就是单次 4KB 走 ssd->hbm 的 latency 是 32us（local）/65us（remote），以及 gpu 发起这个 read 操作的优势在于随着 ssd 数量线性增加 miops，并通过 batch 多个 4KB 的 read 指令，把单个的 latency 降低至 2us。

所以需要做一个：GPU 发起的 I/O路径，在 indexer 找出需要的 block 后，立即按页对齐并 batch 起来读取，且不能像 BaM 阻塞 gpu 的 stream 或者CoPilotIO 靠 cpu 轮询 cq。

![[0-ssd-tech-report 2026-12-09 15.48.13.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-09 15.48.13.excalidraw.md|🖋 Edit in Excalidraw]]%%

### ob2

当 64k 到 1m 上下文之后，即使主 kv offload 到了 ssd，且给 FP16 的 index keys 量化成 FP4，依然 index keys 会占用 0.3GB 到 4.78GB，所以需要进一步压缩 index key 的大小以及遍历的长度。

>tips:
>0.3GB = (68layers * 64 * 1024 * (256/4 + 8))B
>4.78GB = (68layers * 68 * 1024 * 1024 * (256/4 + 8))B

因此需要一种紧凑、常驻 HBM、且压缩方式与模型联合学习的索引:让索引扫描能藏进前面的计算,让索引驻留在主 KV 卸载后不再限制请求并发,同时保留决定选择结果的键。
![[0-ssd-tech-report 2026-12-09 17.25.34.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-09 17.25.34.excalidraw.md|🖋 Edit in Excalidraw]]%%

### ob3:

提前测试验证了三个位置的输出：把 the pre-attention state of layer l − 1 (1-A), and the pre-MoE (2-M) and pre-attention (2-A) states of layer l − 2 给目标 layer's indexer。此举用更早的输入改变选择的 token，导致准确率下降，影响的大小如下图。早起工作的Jauns 会重计算 indexer 结果和 prefetch 过来的对比，然后把 miss 的再补读进来==（所以又会导致关键路径上 overlap 不住）==。

MFlashKV 则在：更早的隐状态其实离目标层的输入不远——在目标层归一化下余弦相似度为 0.85 到 0.90 以上——这说明索引器可以学会从中准确选择。

![[0-ssd-tech-report 2026-12-09 20.02.56.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-09 20.02.56.excalidraw.md|🖋 Edit in Excalidraw]]%%

## methods

简言之，MFlashKV 训练两层 lookahead indexer，留出大概 1.5 层的窗口来 load ssd 的 kv cache。同时，使用可学习的 FP4 的 softmax pool 压缩 index key并存在 HBM 内，每次去扫描 block 的动作并入 MoE block 内。最后，用 prefill 预热的 HBM cache planner 对前者输出的 topk id 去查缓存，不在 HBM 的需要去 SSD 找，这些通过 GPU 驱动的 RDMA-NVMe batch 起来去分算的跨节点 I/O。

![[0-ssd-tech-report 2026-12-09 20.17.41.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-09 20.17.41.excalidraw.md|🖋 Edit in Excalidraw]]%%

### phase1. l-2 detach 出来的 residual 输入 l 的 indexer
> 文中说到，这里 prefill 本身在活跃请求的时候batch 的请求数量少，kv 和 compress 的 index已经放在 HBM 内了（ssd->HBM），只需要执行前 load 到 HBM 内，runtime 的看 prefix 就行。而 decode 需要batch 更多请求，且 dynamic 的选择 token block，所以没法全部都 load 到 HBM 内，只能在 HBM 内存好 sink 和 local token 以及 量化后的 index key。

dupilicate 出来的索引器在就绪后立刻在旁路流上运行,与源层 的 MoE 块并发;当专家跨 GPU 并行时,它正好填充该块的 all-to-all 阶段——此时 GPU 的计算单元本 会空闲。选择与规划完成后,I/O 引擎发出缺失读,第 l−1 层在读取飞行中继续推进,finish 在第 l 层 开始前将其收齐

![[0-ssd-tech-report 2026-12-09 20.57.35.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-09 20.57.35.excalidraw.md|🖋 Edit in Excalidraw]]%%

这里的计算在 stream 上的表现如下：

![[0-ssd-tech-report 2026-12-09 21.13.10.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-09 21.13.10.excalidraw.md|🖋 Edit in Excalidraw]]%%

其中 indexer 扫描 token 前已经对每个 block 内的 16 个 token 的 index key 池化为 4 个 pool key，query 进来的时候只需要遍历 1 / 4 的 key 就可以算完当前 block 的得分，最后返回 top-128 的 block id。

```
16 个 token 的主 KV block
├─ token 0–3   的 4 个 index keys → Softmax Pool → pooled key 0
├─ token 4–7   的 4 个 index keys → Softmax Pool → pooled key 1
├─ token 8–11  的 4 个 index keys → Softmax Pool → pooled key 2
└─ token 12–15 的 4 个 index keys → Softmax Pool → pooled key 3
                                                   ↓
                               query 与 pooled keys 算分，取 max 得 block score
```


注：
上面每个 block 的 16 token 的 kv cache 能正好对齐到 4KB 的是从 https://arxiv.org/html/2612.07395 内 minimax sparse attention 2 协同设计出来的。

### phase2. cache planner
> 这个的设计目标是 为了更高的平均命中率 和 更差的层也有更高的命中率。
> indexer 告诉 l 层你要读哪些 kv block，然后 attention 需要知道这个 kv block 都在哪

MFlashKV 需要自定义了 Inference engine 分出来的主 kv cache memory，并切分成了两个部分：

1. 0-1 层 KV，压缩的 index，运行时 buffer，sink/local blocks 等固定在 HBM 上
2. 剩下的 HBM 组成为一个 LRU pool（per rank），==cache planner ==来负责各个请求真正 batch 起来 running 的时候 SSD 与 HBM 之间来回 dynamic 的搬运。

==Cache planner 的执行逻辑：==

假设请求 A 和 B 共享前缀。在第 ℓ - 2 层，A 选中历史块 X、Y，B 选中 X、Z。这里的 X 是两者共享前缀里的同一层、同一块 KV。假设 X 已在 HBM 的 7 号槽，Y、Z 只在 SSD。于是，cache planner 会去：

1. Resolve：去重，Planner 识别出只有 X、Y、Z 三个不同的块。
2. Access：查位置、留位置	X 命中 7 号槽，把它移到 LRU 热端。Y、Z 未命中，分别从冷端取得可复用的槽，假设是 3 号和 9 号。此时槽位已经确定，数据还没到。
3. Emit：输出两张清单；
    1. 给 l 层 attention 的块表是 A → [7, 3]、B → [7, 9]
    2. 给 I/O engine 的读清单只有两项：读 Y → 槽 3、读 Z → 槽 9。I/O 完成后，attention 就能按块表取数据。

#### 为什么 LRU
> 被规划的放在热端，最多保留两层，可以防止后续从冷端取槽的时候碰到这些即将被试用的 slot。

上面设计存在保护机制（就是 LRU）去保护还没被消费的 slot，如下：
![[0-ssd-tech-report 2026-12-10 14.50.25.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-10 14.50.25.excalidraw.md|🖋 Edit in Excalidraw]]%%

#### prefill 怎么来降低 ssd 命中率

> 这一章文章内比较抽象 我这里说的也比较抽象

刚刚所说的 X 能直接命中是因为在 Decode 的 HBM 内，但是 pd 分离里面 prefill 算完新的输入的时候，decode 的 LRU pool 内对这个新输入的中间 kv 状态完全无感，而之前的 kv 已经在 ssd 内了，MFlashKV 想到与其等着 prefill 完全部新输入的 token 然后 rdma 给 decode 的 ssd，不如提前把新输入的尾部的 512 token 的每一层里面 indexer 频繁往前看到 kv block 标记一下，直接传给 decode 的 LRU pool。

上面预热理论上限的提前传输的 kv 量如下：
```
每层：512 个 token × 每个选 128 块 × 每块 4 KiB = 256 MiB
全层：256 MiB × 68 层 = 17 GiB / 请求
```

但是 MFlashKV 控制了每层的量就是 8MB * 64 个 moe 层 = 512MB（per request），下面有多组对比实验观察到了，选择 512 个 token 的 512MB 左右的 kv cache，使得 decode  去找 prefix 直接命中 LRU memory pool 的效果最好。
![[0-ssd-tech-report 2026-12-10 15.30.32.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-10 15.30.32.excalidraw.md|🖋 Edit in Excalidraw]]%%

### phase3. Internode GPU-Driven access
> 对于 pd 分离来说，核心三个难点：1. 每次 load SSD 的 kv cache 必须 latency 足够低，不能走 CPU 中转。2. load 期间不能抢占下一个 layer 做 attn 和 moe 的 sm 资源。3. decode 上需要考虑 gpu 发起的 batch load 操作能够被 graph 捕获。

![[0-ssd-tech-report 2026-12-10 16.09.15.excalidraw.svg|583]]
%%[[0-ssd-tech-report 2026-12-10 16.09.15.excalidraw.md|🖋 Edit in Excalidraw]]%%

本节主要通过 https://github.com/MiniMax-AI/MFlashKV.git 源码来解读上述的难点：

#### 难点1 和 2. latency 和 async submit

观察 1 说明了 4KB 的随机读在 CPU 上是有瓶颈的，所以这里在 gpu 侧 I/O 路径上发起 SSD 读写。且在后面进一步说明了需要加更多的 SSD 可以超过把数据放在 DRAM 的优势，如下：
![[0-ssd-tech-report 2026-12-10 19.16.32.excalidraw.svg]]
%%[[0-ssd-tech-report 2026-12-10 19.16.32.excalidraw.md|🖋 Edit in Excalidraw]]%%

单次的 read 流程如下：

```mermaid
sequenceDiagram
    participant R as Decode GPU rank
    participant N as Rank 本地 NIC/RNIC
    participant T as 存储端 NIC 与 staging
    participant S as NVMe SSD

    Note over R: Planner 已为缺失 KV block 预留 HBM 槽
    R->>R: issue kernel 构造一批 NVMe Read 命令
    R->>N: 发布批量 RDMA 工作请求
    N->>T: RDMA Write 命令到远端 NVMe SQ
    N->>T: 回读 SQE，确保命令可见
    N->>S: RDMA Write 更新远端 SQ doorbell
    S->>S: 控制器从 SSD 读取多个 KV block
    S->>T: DMA 写入远端 staging slots
    Note over R,S: SSD 读盘期间，GPU rank 可执行其他层的计算
    R->>R: finish kernel 检查完成并发起回传
    R->>N: RDMA Read 远端 CQ 和 staging 数据
    N->>R: 数据写入各 block 对应的本地 HBM 槽
    R->>T: 更新远端 CQ-head doorbell，回收完成项
    Note over R: KV blocks 就绪，attention 按 block table 使用
```


#### 难点3. for cuda graph

graph 确定了这次有哪些 kernel 、对应依赖关系、launch 配置和读什么设备内存地址。但是**可以指针指向的内存内容不一定固定**。

==MFlashKV 每次要去下自己的 submit 和 finish kernel 的时候这里需要动态告诉 kernel 你这一轮可以写处理多少个 ssd 的 4kb 到 HBM内；==

从源码层面看到 每次提交这俩 kernel 的第一个参数内包含了一个 struct，里面描述了：
```
items 数组： [请求0] [请求1] [请求2] [空位] [空位] [空位]
count：          3
capacity：       6
```
1. items：请求表。每一行描述一个 4 KiB 块的读或写，例如块号和对应 GPU 页地址。
2. count：本轮表里前面有多少行有效。kernel 只处理 items[0] 到 items[count-1]。
3. capacity：这张表实际分配了多少行。它规定最多能安全容纳多少个请求，也必须能容纳相同大小的结果数组。

从 cache planner 结束的时候就会更新这个设备侧的三个变量，故每次 kernel 自己的执行粒度就可预测，故被 graph reply 的时候是正确的。

# conclusion

如果想使用 MFLashKV，需要运维先去改集群插 SSD 到 pcie switch 的方式，改背板；其次需要改框架支持这种 LRU cache 和 cache planner；最后需要改模型的结构并训练；

# 未来pd分离？

**Incast / PFC 对 MFlashKV Decode 的影响远高于传统 PD**:

 1. MFlashKV 通过拓展多 SSD 来获得更高的读取带宽，但是一个 decode rank 要去 load 的 kv block 如果全在别的节点或者别的 GPU 的 pcie switch 下的 ssd 内，就得面临一堆 RNIC 从 staging buffer 往你的 HBM 拷贝时的 incast 流量。对于 decode 的部署角度看，大多都会开大 EP，全局有很多 a2a 同步，所以 incast 的出现程度应该是相当高的，且影响是巨大的。
2. prefill 会有 512MB 的 kv cache 去预热 decode 的 LRU memory pool

**IndexShare 的架构，类似 GLM 的话，本身就可以提前去 load SSD 的数据，对 decode 的影响？**：

如果可以把 kv cache 全部控制在一个 node 内的 SSD 不走网络全部走机内 NVLink 的话，性能是否可以超过 MFlashKV 靠堆 SSD 数量获得的带宽优势？？

```
Layer L:   [Indexer L] ──► [Attn L] ──► [MoE L]
                    │
                    ├── 立刻异步读 L+1 的 KV ──────────────► 在 [Attn L+1] 前就绪（白嫖 1 整层窗口）
                    ├── 立刻异步读 L+2 的 KV ───────────────────────────► 在 [Attn L+2] 前就绪（白嫖 2 整层窗口）
                    └── 立刻异步读 L+3 的 KV ────────────────────────────────────────► 在 [Attn L+3] 前就绪（白嫖 3 整层窗口）
```

* KV 与 PD 分离？？？
* 跨 AZ 的分布式 KVCache 池？？
* prefill as service？？

# ref
1. https://github.com/MiniMax-AI/MFlashKV.git 
2. https://mp.weixin.qq.com/s/8KHCtLByQXYrY770TSkAsA
3. 。。。