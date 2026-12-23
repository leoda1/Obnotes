# 背景

目标是 row-parallel GEMM + ReduceScatter：各 rank 沿 K 分工，产生 `[M,N]` 部分和；沿 M 分配 owner，最终每卡得到约 `[M/P,N]` 的完整结果。

当前设计以前述硬件约束为前提：PPU 的 AIU store 没有可直接用于该路径的远程 add / multimem 归约能力，因此先将部分和写到 owner 的独立 symm buffer，再由 owner 本地 reduce。这里不把该约束扩大为所有 PPU 指令均不支持原子操作。

现有 kernel 定义了 `NumMmaWarpGroups = 1`；每 CU 一个 CTA、没有余量另驻留 reduce CTA 是当前配置前提，不是仅凭该常量就能推导出的硬件结论。额外 reduce 必须占用现有线程时间，或放在 GEMM 结束后执行。

# 当前实现

尚未实现 PPU GEMM+RS 融合；以下是设计思路，未编译、未上机验证。

ACTLIZE 已有可供改造的 epilogue 路径，以非 EVT 的 `ppu_epilogue_vectorized.hpp` 为例：

- `:424` 将 accumulator 片段写入 shared memory，`:432` 读回整理后的寄存器片段。
- `:529` 通过 `epilogue_op` 转为输出类型，结果保存在 `tSR_rD`。
- `:540` 用 `CopyAtomR2G` 将 `tSR_rD` 写到 `tSR_gDmn`。这是替换目标地址和发送指令的候选切入点。

上述文件位于 `3rdparty/actlize/include/cutlass/epilogue/collective/`。实际使用 EVT 或其他 epilogue 时要在对应路径接入，不能只改这一份文件就认为生效。

# 设计思路

## 1. 核心收益：发送前不落本卡中间结果

**优先做 GEMM epilogue 直接发送部分和，owner 在后续 kernel 中 reduce。即使 reduce 尚未融合，也能保留省掉发送端中间写回和重读的机会。**

传统路径是 GEMM 输出写本卡显存，通信 kernel 再读出来发走。候选路径是在 epilogue 中拿到输出寄存器后，直接写 owner 的接收槽。允许经过片上 shared memory 做布局转换；“直接发”不要求 accumulator 原始布局能直接喂给发送指令。

这不代表整个 RS 不经过 HBM：owner 的接收槽仍是显存，reduce 仍需读取它们，最终结果仍需写回。准确说法是消除发送端为了通信而单独保存、重读完整部分和的中间步骤。实际省下多少 HBM 流量还取决于缓存命中，不能把逻辑读写字节全部当作实测 HBM 流量。

## 2. 数据布局：每个 sender 有独立槽

设 `C_r = A_r @ B_r`，owner `o` 负责行集合 `rows(o)`：

```text
sender r 的 epilogue：
  C_r[rows(o), :] -> recv[o][r, local_rows, :]

owner o 的 reduce：
  Y_o = sum_r recv[o][r, :, :]
```

- owner 上按 `[sender, local_M, N]` 分配接收区。同一输出位置来自不同 sender 的部分和写不同地址，避免普通 store 相互覆盖；`remote_store` 本身不执行加法。
- `o == r` 时直接写本卡对应槽，无需远程发送；其他 owner 使用已映射的 peer 地址。
- 首版使用完整接收区，不做循环槽。均匀分片时每卡接收区约为 `P × (M/P) × N × sizeof(partial)`，即一份完整部分和矩阵的大小；双缓冲会进一步增加容量。
- 尽量让 M tile 与 owner 行边界对齐；跨 owner 的 tile 按行拆开发送。尾部不足一个 bulk 的元素走有边界保护的普通 store。
- 首版限定每个输出 tile 已完成本 rank 全部 K 累加；Split-K / Stream-K 的中间片段不能直接当作完整 `C_r` 发布。

## 3. 发送路径：复用 epilogue 重排，接入 PCCL bulk

候选数据流是 `accumulator -> shared memory 重排 -> 输出寄存器 -> remote_store_bulk_ncp -> owner 接收槽`。先保留现有 epilogue 的布局整理和类型转换，再替换最后的写出。

PCCL 的 `src/collectives/device/common_kernel.h:1078` 封装 `RemoteBulkStore128(void* p, Pack128& v)`，`:1083` / `:1090` 将 `v.i4` 作为值操作数传给 `__ppu_remote_store_bulk_ncp_b32x4`。它不要求提供源 global 地址，因此具备从 epilogue 输出值直接发送的接口基础；是否有寄存器 spill 仍需编译产物确认。

PCCL bulk 的 warp 协作布局要与输出片段匹配，不能仅将原来每线程的 store 换一个函数名。`common_kernel.h:1096` 定义每 warp 512B 的处理量，`:1108`–`:1116` 使用不含 lane offset 的共同基址，各 lane 提供自己的 16B 值。**不能照普通向量 store 给每个 lane 再加 16B 地址偏移。** BF16 下每 lane 载荷为 8 个元素，但 `(lane, uint4 分量)` 到目标元素的精确映射仍待确认。

主体使用 full warp；尾部另走安全路径。首版可保守采用 512B 对齐槽，但源码只在 `common_kernel.h:1313` 起检查 4B 对齐，另有 128B 常量与 512B 注释，不能据此声称硬件强制 512B 对齐。

FlagGems 的 `1-store-bulk-compile.md` 中，810E、16 卡、C=28 的纯远程访存测试，bulk 相对普通向量 store 有约 1.29–1.35x 收益。它支持把 bulk 作为发送候选，但测试没有 GEMM、reduce 和 signal/wait，且机器是 810E；不能据此承诺 PPU890 上的融合收益或指令兼容性。

## 4. 确定的首版方案：全量 symm、逐 tile 发送、后置并行 reduce

本节确定的是实施方向，尚未实现。首版不使用有限循环槽，不在 GEMM CTA 中穿插 reduce，也不为 reduce 预留 CU。

symm 是从设备显存分配并向 peer 映射的接收区，不是 PPU890 固定容量的硬件存储。每 owner 预留 `P × ceil(M/P) × N × sizeof(partial)` 字节的上界，另计对齐、ready 状态和输出；整除时为 `M×N×sizeof(partial)`。部署时以最大支持 M 和实际空闲显存规划容量，超出容量必须一致地回退，不能越界写入。

对 TP8 的 kda_o，N=7168，BF16 部分和下 M=2048/4096/8192/12288/16384 分别需 28/56/112/168/224 MiB 的接收 payload／卡，最终 shard 另占其 1/8。FP32 部分和容量翻倍；多轮并发、双缓冲和 graph 专属池另计。无须每层永久保留独立接收区：允许复用的前提是先前消费和所有远端访问都已完成。

一个输出 tile 是 C 上的 `BM×BN` 区域；`BK` 是计算该区域时逐轮遍历的本地 K 长度。完成全部本地 K 后才发送该输出 tile。不同输出 tile 拼接，来自不同 rank 的相同坐标部分和相加。

### 发送与计算的重叠

目标是已完成输出 tile 的传输与后续／其他 CTA 的输出 tile 计算重叠；不是提前发送尚未完成 K 累加的片段。异步发送、背压和发布 fence 决定能否继续推进计算。寄存器容量大不自动保证预取或重叠；当前 tile 内下一 BK 的预取与下一输出 tile 的 prologue 是两种不同流水。

```text
计算： [输出 T0 全部本地 K][发出 T0][输出 T1 全部本地 K]...[最后 tile]
互联：                            [T0 传输──────]            [尾部传输]
归约：                                                      等齐 → reduce
```

不承诺 scatter 全部隐藏：还需支付可能的通信尾巴、发送背压和 epilogue 对 GEMM 的干扰。独立 reduce kernel 可使用多个 CU/CTA 并行处理不同输出区域，达到带宽饱和后更多 CTA 不必然更快；该阶段不与本卡 GEMM 争用 CU。

### 两阶段执行与复用

首版分为两个 kernel：

1. **GEMM + scatter**：每个 tile 算完即写到各 owner 的独立槽，完成数据发布后继续计算；生产者不在中途等待其他 rank 的 tile。
2. **owner reduce**：在本 rank GEMM kernel 之后启动，确认所有 sender 的对应数据可见，再沿 sender 维求和，写出本卡最终 shard。

这避免为 reduce 额外预留 CU，也避免 GEMM CTA 一边占满 CU、一边等待尚未获得调度的生产者。只有本卡 stream 顺序还不够，跨卡就绪必须由发布/等待协议保证；发送函数返回不能直接等同于远端数据可读。

全量槽首版只需保证每轮消费结束后才允许覆盖复用。将来若改成 tile 流水或循环槽，还需要逐槽 epoch/credit、消费完成确认，以及各 rank 相容的 tile 调度顺序。

后续才考虑在 persistent CTA 中穿插已就绪 tile 的 reduce，或为独立 reduce CTA 预留资源。前者占 GEMM 线程时间，后者减少 GEMM 可用资源，均需证明通信隐藏收益能覆盖 GEMM 降速。一个 GEMM tile 通常只覆盖部分 N；若再接 RMSNorm，还必须等该行所有 N tile 的归约结果齐备。

## 5. 同步、数值与拓扑边界

- 必须建立 `payload 写出 -> 远端可见性保证 -> ready 发布 -> owner 等待 -> 读取 payload` 的顺序。编译器 `memory` clobber 不能代替设备完成/内存顺序语义；直接复用 bulk 数据指令不等于复用了 PCCL 完整协议。
- PCCL SimpleBulk 的调用顺序是 worker barrier、`__ppu_threadfence_system_uncache()`、发布 tail（`src/collectives/device/prims_simple_base.h:123`、`:180`）；SignalBulk 则用 `__ppu_signal_peer`，接收端等待 marker 达到 `minPathNum` 后消费（`prims_signal_bulk.h:79`、`:91`），这里没有额外调用同一 fence。这些是两套协议，不能随意拼接；它们在任意 GEMM 多 CTA 结构中的覆盖范围尚未确认，一个 CTA 发布 ready 不代表整个 grid 已完成。
- 若基线先将 GEMM 部分和舍入到 BF16，首版也在发送前做相同转换。改发 FP32 可减少一次舍入，但会增加通信量和接收区容量，数值也不再等同于原路径。owner 的累加类型及顺序需单独确定。
- bias / residual 应在跨 rank 求和后加一次；若每个 sender 都加同一份，会被累加 P 次。
- 直接发 owner 是多目标 scatter，与 PCCL ring 的链路利用方式不同。810E 的 ring 带宽不能直接套用到任意 owner 的 peer 写；非直连路径、链路竞争可能抵消省下的本地访存。

## 6. Kimi-K3 推理接入边界

形状参照 `3rdparty/actlize/grtest/KIMI_K3_PPU890_GEMM.md:55`–`:73`，其记录版本是 sglang_infrawaves b24a67bd。另核对本机 `/Users/joker/Desktop/project/baai/sglang-ppu` 的 8b5d585 源码；以下调用位置来自该本机版本，实际部署须核对插件和版本，不能认为与旧测试版本完全相同。

### 两个投影不能套同一种通信

| 投影 | TP8 rank-local GEMM | 当前语义 | 接入方式 |
|---|---|---|---|
| kda_qkvg | A[M,7168] × W[6144,7168].T | MergedColumnParallelLinear，各卡算不同 q/k/v/g 输出列 | 先作为纯 GEMM 替换，保持本卡输出，无跨 rank 求和 |
| kda_o | A[M,1536] × W[7168,1536].T | RowParallelLinear，各卡计算同一输出的 K 部分和 | 可用直接 scatter + owner reduce，但必须匹配下游要求的布局 |

源码 `srt/models/kimi_k3.py:1245` 构造 fused_qkvg_proj，`:1596`–`:1597` 将输出拆成 qkv 与 gate。TP8 下各段为 q/k/v/g 各 1536 列，必须保持加载器的分段权重顺序和输出 stride，不能把它当作全局融合权重随意连续切一段。beta、forget_gate 另有 bfa/f_b 支路，替换 qkvg 不能遗漏这些消费者；已有副 stream 路径在 `:1573`–`:1594`。

`kda_o` 构造见 `:1434`，输入先经过 attention 和 gated output norm（`:1652`–`:1665`）。该 o_norm 位于输出投影之前，不能误搬到跨卡归约之后；它与投影之后的 residual/decoder norm 是不同操作。

### kda_o 的 RS 不能直接替代所有 AllReduce

普通路径需要完整 `[M,7168]` 输出；仅返回 `[M/P,7168]` 会改变下游语义。若保留原布局，需要 `直接 scatter + reduce + AllGather` 恢复完整结果，并将 AG 纳入收益评估。只有下游原本支持 token shard，或已完整改造对应消费者时，才能停在 RS。

本机源码已有 SP-MoE 延迟归约路径：`_finish_attn_reduce`（`:2014`）在 allow_scatter、token 数非零且可被 attention-TP 整除时走 RS，返回 shard 行偏移；其他情况回退 AllReduce（`:2029`–`:2045`）。这比直接改普通 o_proj 返回形状更接近本方案的接入点，但尚未确认生产是否启用该分支。

还要协调 `reduce_results`、`all_reduce_fusion`、`k3_gemm_ar.maybe_wrap_o_proj` 及 SP collective：新 kernel 已归约时，原框架不能再归约一次；原框架还需要部分和时，也不能把最终 shard 当作原 partial tensor。必须在投影和归约调用的交界一起接入，不能只替换 F.linear。

### 推理必须保持的契约

- **通信组**：使用实际 attention-TP group 的大小、rank 顺序和 peer 表，不能默认 world_size=8。DP-attention 下全局 TP 组可能包含不同请求，跨错组会算错或死锁。
- **动态 M 与 padding**：M 是本 rank 实际送入投影的 token 行数。prefill、chunked prefill、decode、target verify、idle 和非整除 M 均需明确路径；本机 `_run_self_attn`（`:2054`–`:2077`）会处理 idle 及真实行/补齐行，不能让无效行进入 attention state 或让 peer 等待从未发布的 tile。
- **分片后的消费者**：residual 取对应行且只加一次，保留 shard offset、token 顺序、路由及后续 AG 时机。不能因为 norm 可以逐行计算，就认为后续 column-parallel 投影只看本地 token 也自动正确；它可能仍需要全部 token 的本 rank heads。
- **dtype 与布局**：测试是连续 BF16 的 A/W 和 FP32 accumulator，真实 core_attn_out、融合输出切片和参数可能有不同 stride。确认权重实际为 BF16、布局及对齐可用；官方 MXFP4 标签不代表此处需要 FP4 GEMM。先保持部分和舍入位置，验证改变跨卡求和顺序的误差。
- **graph 与 stream**：capture 外完成对称分配、peer 映射和工作区准备，使用调用方当前 stream；graph replay 的 epoch 与复用确认必须真实推进，不能重复读取上一轮 ready。多个请求/stream/graph 共用池必须有明确所有权，不能互相覆盖。
- **容量与失败回退**：按最大 batch/graph bucket 分配工作区，计入模型和 KV cache 后的可用显存。各 rank 必须一致选择融合或原路径，避免一边等自定义 ready、一边走原 collective。
- **性能范围**：已有测试 M=2048–16384，不能推断小 M decode 也有收益。qkvg 的 K=7168 与 o 的本地 K=1536 计算通信比不同，o 的通信更难隐藏；先覆盖大 M prefill，其他形状保留原实现。

### 验证与接入顺序

1. 分开验证纯 qkvg GEMM 替换和 o 的 GEMM+通信路径，不把两者收益混在一起。
2. 同真实 TP 组验证 o 的直接 scatter、ready、并行 reduce 和连续多轮复用，逐元素对照原 collective；同时覆盖尾部与非整除 M 的回退。
3. 在启用 SP 的路径验证 shard、residual 和后续消费；普通路径若加 AG，按完整 AllReduce 语义测试。
4. 在模型中验证 prefill、decode/verify 回退、graph replay、请求交错与 KDA 状态连续性；数值检查不仅看独立 GEMM，也看 logits 和多步推理误差。
5. 比较实际生产路径的端到端耗时，包含 epilogue、通信尾巴、reduce、必要 AG、布局转换及框架开销；单卡形状测试不能证明整层或整模型收益。

## 7. 收益判断

对比 `原 GEMM + 原 RS` 与 `GEMM 直接 scatter + owner reduce` 的端到端时间。收益来源包括省下发送端中间写回/重读、提前发出已完成 tile；成本包括输出重排和发送使 GEMM 变慢、数据发布同步、owner 读槽归约，以及通信拓扑变化。

**不必一开始追求单 kernel。先确认“直接发 + 后置 reduce”整体快于基线，再决定是否值得把 reduce 塞回 GEMM。** 即使不能去掉中间落盘，融合也可能通过减少启动或重叠获益；只是本方案优先争取发送端的数据路径收益，不能将某一种收益视为唯一来源。

```text
各 rank：A_r @ B_r
          |
       完成一个 tile
          |
  epilogue 片上重排、输出类型转换
          |
          +-- owner 是自己 --> 本地 recv[self] 槽
          |
          +-- owner 是其他卡 --> remote bulk --> 对方 recv[r] 槽
          |
       完成数据发布
          |
owner：后置 reduce 等齐各 sender
          |
       沿 sender 维求和
          |
       写出 [M/P, N]
```

```
{'shape': [256, 256, 64], 'ranks': 8, 'repeats': 10, 'passed': True, 'max_error': 0.0}
  kernel us/iter (slowest rank): fused scatter 76.63 | fused reduce 76.83 | native gemm 199.68 | native rs 124.38
  e2e us/op (host wall, sync all after each op): fused 216.17 | native 377.57
{'shape': [513, 520, 72], 'ranks': 8, 'repeats': 10, 'passed': True, 'max_error': 0.0}
  kernel us/iter (slowest rank): fused scatter 76.63 | fused reduce 74.13 | native gemm N/A | native rs N/A
  e2e us/op (host wall, sync all after each op): fused 224.00 | native N/A
  native: M not divisible by ranks; native RS requires equal shards
{'shape': [3, 257, 72], 'ranks': 8, 'repeats': 10, 'passed': True, 'max_error': 0.0}
  kernel us/iter (slowest rank): fused scatter 73.00 | fused reduce 52.95 | native gemm N/A | native rs N/A
  e2e us/op (host wall, sync all after each op): fused 195.09 | native N/A
  native: M not divisible by ranks; native RS requires equal shards
{'shape': [1025, 768, 128], 'ranks': 8, 'repeats': 10, 'passed': True, 'max_error': 0.0}
  kernel us/iter (slowest rank): fused scatter 74.72 | fused reduce 73.95 | native gemm N/A | native rs N/A
  e2e us/op (host wall, sync all after each op): fused 216.75 | native N/A
  native: M not divisible by ranks; native RS requires equal shards
{'shape': [2048, 7168, 1536], 'ranks': 8, 'repeats': 1, 'passed': True, 'max_error': 0.0}
  kernel us/iter (slowest rank): fused scatter 265.38 | fused reduce 72.56 | native gemm 188.14 | native rs 173.08
  e2e us/op (host wall, sync all after each op): fused 465.80 | native 491.19
```

![image.png](https://liuda-1370225914.cos.ap-beijing.myqcloud.com/obsidian/picgo/20261113203419861.png)
