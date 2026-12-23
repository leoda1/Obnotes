
## 1. 概要

在 a/b/d/e 四台 H100 上跑 GLM-5.2-FP8 的 decode-only（tp=ep=dp=32，DeepEP 低延迟模式，`--fake-prefill`），用 a 节点 8 张 GPU 的 nsys 报告，把每层 forward 拆到 kernel 级，统计了 1k 输入/1k 输出（每 rank 32 条）和 32k 输入/1k 输出（每 rank 9 条）两轮。
在此基础上，评估两类改动：
一是在 dispatch 之前把 gate、topk、量化融合，直接写进 DeepEP 的对称内存；
二是 combine 这一侧的优化。EPLB、SBO、TBO 都不在本文讨论范围内。

**结论：
每个 step 里最大的一块是 combine 接收的等待（1k/1k 占 17.3 ms / 53.3 ms，32k/1k 占 7.3 ms / 36.7 ms）。
dispatch 之前的融合，收益来自去掉 5 到 6 个小 kernel 的固定开销，不来自按 token 流水，原因下面说，能确定的节省约为每 step 0.9 ms（1k/1k）和 0.8 ms（32k/1k），约 2%；
combine 这一侧有三个改动方向，其中修改 `silu_mul_quant_varlen` 的启动方式改动最小、估算收益（3.5% 到 4.9%）比 dispatch 侧融合能确定的部分更大。**

## 2. 环境与口径

| 项目  | 内容                                                                                                                                                                                                                                                                        |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 机器  | 4台 8 × H100 80GB，8 × 400 Gb/s RoCE（mlx5_100~107）                                                                                                                                                                                                                          |
| 模型  | GLM-5.2-FP8                                                                                                                                                                                                                                                               |
| 服务  | SGLang v0.5.13.post1（镜像 `lmsysorg/sglang:v0.5.13.post1-cu130`），tp=ep=dp=32，`--enable-dp-attention`，`--moe-a2a-backend deepep --deepep-mode low_latency`，`--cuda-graph-max-bs 32`，`--mem-fraction-static 0.78`，DSA backend `flashmla_sparse` / `flashmla_kv`，KV `fp8_e4m3` |
| 负载  | 1k/1k：1024 条并发（每 rank 32 条）；32k/1k：288 条并发（每 rank 9 条，受 KV pool 每 rank 340,544 token 限制）                                                                                                                                                                                  |


两个注意点：

- **stream 号不能用来区分主流和副流。** 代码里只有“当前流”和 `alt_stream` 两条流，但在 CUDA graph 回放下，nsys 显示的 stream 号在每层会换（例如某层主计算在 738、共享专家在 743，下一层反过来）。按单条 stream 过滤，会把两层的片段混在一起。
- **fake-prefill 的输入是随机 token**，路由接近均匀（跨机比例 75.0%），但各 rank 的负载仍有持续的不均：按 239 个满载 step 平均后，32 个 rank 中最忙的 rank 的条数是平均值的 3.25 倍（中位数）。

## 3. 一层 forward 的 kernel 清单

### 3.1 层的种类与 kernel 数量

| 层                 | 个数  | 每层 kernel 数              |
| ----------------- | --- | ------------------------ |
| dense 层（0~2），带索引器 | 3   | 42                       |
| MoE 层，带索引器        | 18  | 57                       |
| MoE 层，不带索引器       | 57  | 41                       |
| 每 step 合计         | 78  | 3529（1k/1k）、3532（32k/1k） |

**DSA 索引器每隔 4 层算一次。** `fused_store_indexer_cache` 每 step 出现 21 次，固定在第 0、1、2 层，以及 6、10、14、…、74 层。其余层跳过索引器，复用上一层选出的 top-2048 token。

### 3.2 不带 indexer 的 MoE 层（41 个 kernel）

[moe_layer_kernel_graph.html](<file:////Users/joker/Desktop/project/baai/sglang/liuda/notes/moe_layer_kernel_graph.html>)；

### 3.3 带 indexer 的层多出的 kernel（约 16 个）

取自第 0 层：`nvjet ... splitK` + `splitKreduce`、`triton_poi_fused_mul_0`、`per_token_group_quant`、一个额外的 `deep_gemm`、`layernormLayerNorm`、`fused_rope`、`fast_hadamard_transform` ×2、`fused_store_indexer_cache`、`_act_quant_kernel`、`triton_poi_fused_mul_unsqueeze_0`、`paged_mqa`（索引打分）、`topk`（选 top-2048）。对应 DSA 索引器：q、k 的投影、归一化、rope、Hadamard 变换，k 写入索引缓存，打分并选 top-2048。各 kernel 与具体步骤的对应是按名字推断的。

## 4. 实测每层时间分解

按 8 张 GPU × 19 step 统计，表格由 `analysis/gen_tables.py` 从 `analysis/layer_breakdown_*.json` 生成。

| 每层（µs，中位数 / p90） | 1k/1k 无索引器层 | 1k/1k 有索引器层 | 32k/1k 无索引器层 | 32k/1k 有索引器层 |
|---|---|---|---|---|
| attention 段（q_a_layernorm 开始 → o_proj 结束） | 143.7 / 145.3 | 178.1 / 179.6 | 119.8 / 121.0 | 185.1 / 186.7 |
| fused_add_rmsnorm（post_attention_layernorm） | 4.0 / 4.2 | 4.0 / 4.2 | 3.9 / 4.1 | 3.9 / 4.1 |
| norm 结束 → dispatch 发送开始（gate、两次 cast、topk、mask） | 26.1 / 27.2 | 25.9 / 27.1 | 23.8 / 25.2 | 23.8 / 25.3 |
| dispatch 发送 kernel | 17.9 / 20.1 | 18.5 / 20.7 | 14.4 / 15.7 | 14.5 / 15.9 |
| dispatch 接收 kernel | 49.6 / 117.1 | 51.1 / 109.7 | 29.5 / 46.8 | 30.7 / 52.8 |
| dispatch 接收结束 → combine 发送开始（专家计算） | 152.9 / 172.5 | 152.3 / 170.3 | 127.6 / 142.5 | 122.0 / 141.2 |
| 　其中 EP 计数补丁的 2 个 kernel | 3.7 / 3.9 | 3.7 / 3.9 | 3.7 / 3.9 | 3.7 / 3.9 |
| combine 发送 kernel | 15.0 / 21.1 | 15.0 / 20.8 | 12.9 / 14.7 | 12.9 / 14.7 |
| combine 接收 kernel | 208.3 / 300.3 | 235.7 / 354.5 | 82.2 / 129.2 | 88.4 / 125.3 |
| combine 接收结束 → 下一层 q_a_layernorm 开始 | 19.4 / 19.8 | 19.4 / 19.8 | 18.9 / 19.3 | 18.8 / 19.2 |
| 　其中 CUDAFunctor_add<BFloat16> | 1.8 / 1.9 | 1.8 / 1.9 | 1.6 / 1.7 | 1.6 / 1.7 |
| 　其中 fused_add_rmsnorm（下一层 input_layernorm） | 4.1 / 4.2 | 4.1 / 4.2 | 4.0 / 4.1 | 4.0 / 4.1 |
| 　其中 per_token_group_quant | 1.7 / 1.8 | 1.7 / 1.8 | 1.5 / 1.6 | 1.5 / 1.6 |
| 　其中 sm90_fp8_gemm_1d2d_impl（下一层 fused_qkv_a_proj） | 10.8 / 11.0 | 10.8 / 11.0 | 10.7 / 11.0 | 10.7 / 11.0 |
| **整层（q_a_layernorm 到下一层 q_a_layernorm）** | 644.5 / 768.2 | 721.7 / 829.9 | 438.6 / 478.5 | 502.3 / 540.4 |

dense 层（0~2）整层：1k/1k 560.5 µs（其中 NCCL 296.8），32k/1k 512.3 µs（其中 NCCL 256.7）。NCCL 是 dense MLP 按 32 路 TP 切分带来的 AllGather 和 ReduceScatter，每 step 6 个。

| 每 step 合计（ms，= 中位数 × 层数） | 1k/1k | 32k/1k |
|---|---|---|
| dense 层 ×3 | 1.68 | 1.54 |
| attention 段 ×75 | 11.40 | 10.16 |
| norm + norm→dispatch 发送 ×75 | 2.26 | 2.08 |
| dispatch 发送 + 接收 ×75 | 5.18 | 3.53 |
| 专家计算 ×75（含计数补丁） | 11.45 | 9.47 |
| combine 发送 + 接收 ×75 | 17.29 | 7.29 |
| combine 之后到下一层 ×75 | 1.46 | 1.41 |
| 合计 | 50.72 | 35.47 |
| 整层中位数直接相加（对照） | 51.41 | 35.58 |

专家计算段的组成（`analysis/expert_skew.py`，8 张 GPU × 1425 层）：

| | 1k/1k | 32k/1k |
|---|---|---|
| 专家 gate_up masked GEMM | 72.7 µs（31.3 ~ 128.3） | 56.6 µs（3.0 ~ 85.2） |
| `silu_mul_quant_varlen` | 28.1 µs（26.0 ~ 32.3） | 27.1 µs（25.9 ~ 29.6） |
| 专家 down masked GEMM | 42.2 µs（19.1 ~ 69.2） | 33.6 µs（3.6 ~ 50.3） |
| 同一层 8 张卡 dispatch 接收结束时刻之差 | 17.4 µs（p90 42.7） | 9.4 µs（p90 15.3） |
| 同一层 8 张卡 combine 发送开始时刻之差 | 58.5 µs（p90 105.4） | 52.6 µs（p90 73.6） |

## 5. dispatch 前融合

### 5.1 现状（中位数实测）

norm 结束到 dispatch 发送开始之间是 6 个串行 kernel：

| kernel                            | 1k/1k       | 32k/1k      |
| --------------------------------- | ----------- | ----------- |
| `nvjet ... splitK`（路由器 gate GEMM） | 5.02 µs     | 4.90 µs     |
| `splitKreduce`                    | 1.79 µs     | 1.92 µs     |
| `direct_copy` → float             | 4.32 µs     | 2.72 µs     |
| `grouped_topk_single_group`       | 7.84 µs     | 7.62 µs     |
| `mask_topk_ids_padded_region`     | 1.38 µs     | 1.38 µs     |
| `direct_copy` → long              | 1.95 µs     | 1.41 µs     |
| kernel 之间的空隙                      | 约 3.8 µs    | 约 3.9 µs    |
| **合计（norm 结束 → dispatch 发送开始）**   | **26.1 µs** | **23.8 µs** |
| 之后的 dispatch 发送 kernel            | 17.9 µs     | 14.4 µs     |

batch 从 32 降到 9，工作量只剩 28%，但这段只从 26.1 µs 降到 23.8 µs，说明时间几乎都是每个 kernel 的固定开销。真正的工作量很小：路由器 gate 的权重是 256 × 6144 × 2 B = 3.15 MB，按约 2.5 TB/s 读一遍约 1.3 µs；计算量约 0.1 GFLOP，可以忽略；topk 和量化读写只有几百 KB。

### 5.2 按 token 逐个处理(pass)

| 做法                                        | 问题                                                                                             |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------- |
| 每个 token 单独算 gate                         | 每个 token 都要读一遍 3.15 MB 的路由器权重。权重能留在 L2，但 32 个 token 加起来仍要读约 100 MB，而一次批量 GEMM 只读一遍             |
| 每个 token（或每批 token）单独调用一次 DeepEP dispatch | 每次调用都有一整套固定开销：给 256 个专家发计数信号、接收端等全部 32 个 rank 到齐。调用 N 次，这些开销就乘 N 倍，接收端也要等 N 次                  |
| 在一个 kernel 里“算完一个 token 就发”               | decode 时这些 token 本来就在不同 SM 上并行算，几乎同时算完，没有“前面的 token 先好”的错位可以利用；能和计算重叠的只有每 token 下 RDMA 请求那一点时间 |

所以按 token 流水本身带来的收益极小，大概率会更慢。

### 5.3 推荐的方案

每层仍然只调用一次 dispatch，DeepEP 的协议和接收端不变，只是把发送端前面的几步合进同一个 kernel：

1. **保留 `fused_add_rmsnorm` 单独一个 kernel。** 共享专家在 `alt_stream` 上只依赖它的输出，现在和 gate、topk、dispatch 发送重叠了约 37 µs（1k/1k）和 33 µs（32k/1k）。norm 合进去的话，共享专家要等整个融合 kernel 结束才能开始。
2. **融合 kernel 内部，先对全部 token 批量算路由打分**：让上百个 CTA 分担读取 3.15 MB 权重（按专家维和 hidden 维切分），再在 CTA 之间归约出每个 token 完整的 256 个打分。这一步需要 grid 级同步或原子操作。
3. **每个 token：topk、mask、量化，写进 DeepEP 的发送 buffer。** topk 要和 `grouped_topk_single_group` 完全一致（correction bias、缩放、同分时的选择规则），保留逻辑专家到物理专家的映射，以及 expert distribution recorder 的钩子。量化格式按 DeepEP 的消息布局：每 token 6352 B（16 B 头、6144 B FP8、48 个 scale）。
4. **每个 (token, expert) 发一条 RDMA 写或 NVLink 拷贝**，和现在的 DeepEP 一样；最后给 256 个专家各发一次计数信号，每层只发一次。
5. **DeepEP 接收端不改。**

### 5.4 收益：逐项节省多少

#### 1k/1k

| 现在的 kernel                                                  | 现在（实测，µs） | 节省（µs）          | 为什么能省 / 为什么不计                                                                                                                             |
| ----------------------------------------------------------- | --------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 路由器 gate GEMM（`nvjet ... splitK`）                           | 5.02      | 0.0             | 不计：融合后仍要读同样的 3.15 MB 权重、做同样的乘加；用更多 CTA 读得更快只是推断，现状 5 µs 也解释不了，按 0 计                                                                       |
| `splitKreduce`                                              | 1.79      | 0.0             | 不计：融合后仍要把各 CTA 的部分和归约到一起，还要一次 grid 级同步，代价不比现在小                                                                                            |
| `direct_copy` → float                                       | 4.32      | 4.3             | 整项省：它只是把 32×256 个打分从 BF16 转成 fp32，因为 topk kernel 只收 fp32；融合后打分不落成张量，直接在寄存器里用                                                              |
| `grouped_topk_single_group` + `mask_topk_ids_padded_region` | 9.22      | 2.0 ~ 2.5       | 只省 mask kernel 1.38 µs（只把 padding token 的 id 置 -1，融合后变成一次比较）和 topk 读打分、写结果的显存往返（理论 0.6~1.1 µs）；8 轮选择约 1.2~1.5 µs 原样保留；其余约 5 µs 原因不明，按 0 计 |
| `direct_copy` → long                                        | 1.95      | 1.9             | 整项省：它只是把 32×8 个 id 从 int32 转成 int64，因为 DeepEP 要 int64；融合后 id 在同一 kernel 内直接用来发送，combine 要的 int64 副本顺带写出，不在关键路径上                           |
| 这 6 个 kernel 之间及到 dispatch 的空隙（7 处）                         | 3.81      | 3.8             | 整项省：空隙是前一个 kernel 结束到下一个开始的调度间隔，合成 1 个 kernel 后这些边界不存在                                                                                    |
| dispatch 发送 kernel                                          | 17.95     | 0.0             | 不省：读 BF16、转 FP8、写发送 buffer、每个 (token, expert) 发一次、给 256 个专家发计数信号，这些融合后照做；其中约 13 µs 与 token 数无关                                            |
| **合计（norm 结束 → dispatch 发送结束）**                             | **44.1**  | **12.1 ~ 12.6** | 融合后约 31.5 ~ 32.0 µs                                                                                                                       |

每 step（× 75 个 MoE 层）节省 0.90 ~ 0.94 ms，占 step（53.3 ms）的 1.7% ~ 1.8%。

#### 32k/1k

| 现在的 kernel                                                  | 现在（实测，µs） | 节省（µs）         | 为什么能省 / 为什么不计                                                                                                                             |
| ----------------------------------------------------------- | --------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 路由器 gate GEMM（`nvjet ... splitK`）                           | 4.90      | 0.0            | 不计：融合后仍要读同样的 3.15 MB 权重、做同样的乘加；用更多 CTA 读得更快只是推断，现状 5 µs 也解释不了，按 0 计                                                                       |
| `splitKreduce`                                              | 1.92      | 0.0            | 不计：融合后仍要把各 CTA 的部分和归约到一起，还要一次 grid 级同步，代价不比现在小                                                                                            |
| `direct_copy` → float                                       | 2.72      | 2.7            | 整项省：它只是把 32×256 个打分从 BF16 转成 fp32，因为 topk kernel 只收 fp32；融合后打分不落成张量，直接在寄存器里用                                                              |
| `grouped_topk_single_group` + `mask_topk_ids_padded_region` | 9.00      | 2.0 ~ 2.5      | 只省 mask kernel 1.38 µs（只把 padding token 的 id 置 -1，融合后变成一次比较）和 topk 读打分、写结果的显存往返（理论 0.6~1.1 µs）；8 轮选择约 1.2~1.5 µs 原样保留；其余约 5 µs 原因不明，按 0 计 |
| `direct_copy` → long                                        | 1.41      | 1.4            | 整项省：它只是把 32×8 个 id 从 int32 转成 int64，因为 DeepEP 要 int64；融合后 id 在同一 kernel 内直接用来发送，combine 要的 int64 副本顺带写出，不在关键路径上                           |
| 这 6 个 kernel 之间及到 dispatch 的空隙（7 处）                         | 3.80      | 3.8            | 整项省：空隙是前一个 kernel 结束到下一个开始的调度间隔，合成 1 个 kernel 后这些边界不存在                                                                                    |
| dispatch 发送 kernel                                          | 14.40     | 0.0            | 不省：读 BF16、转 FP8、写发送 buffer、每个 (token, expert) 发一次、给 256 个专家发计数信号，这些融合后照做；其中约 13 µs 与 token 数无关                                            |
| **合计（norm 结束 → dispatch 发送结束）**                             | **38.1**  | **9.9 ~ 10.4** | 融合后约 27.7 ~ 28.2 µs                                                                                                                       |

每 step（× 75 个 MoE 层）节省 0.74 ~ 0.78 ms，占 step（36.7 ms）的 2.0% ~ 2.1%。
### 5.6 风险

- 要 fork DeepEP 的发送 kernel，在 DeepEP 之外拿到它的 QP 和对称内存，并严格遵守它的消息布局和计数协议。
- topk 数值必须和现有实现完全一致，否则会改变路由结果。
- 融合 kernel 占用的 SM 比现在的小 kernel 多，可能挤占同时运行的共享专家 GEMM，需要实测。

## 6. combine 这一侧

### 6.1 combine 之后的 kernel 是什么

combine 接收结束后，到下一层的 `q_a_layernorm` 之前只有 4 个 kernel，合计 19.4 µs（1k/1k）、18.9 µs（32k/1k）：

| kernel                      | 1k/1k   | 含义                               |
| --------------------------- | ------- | -------------------------------- |
| `CUDAFunctor_add<BFloat16>` | 1.8 µs  | 共享专家输出加到 combine 输出上             |
| `fused_add_rmsnorm`         | 4.1 µs  | 残差相加 + 下一层的 `input_layernorm`    |
| `per_token_group_quant`     | 1.7 µs  | 量化，供下一层 GEMM                     |
| `sm90_fp8_gemm_1d2d_impl`   | 10.8 µs | 下一层的 `fused_qkv_a_proj_with_mqa` |

你看到的 `fused_add_rmsnorm` 和 `gemm_1d2d` 其实已经是下一层的开头。combine 本身的代价在 combine 发送和接收这两个 kernel，以及它前面的专家计算，不在这个尾巴上。

### 6.2 combine 接收的时间花在哪里（估算）

| 组成 | 1k/1k（208 µs） | 32k/1k（82 µs） | 依据 |
|---|---|---|---|
| 等最慢的 rank 发回来 | 同节点 8 卡的发送时刻差 58.5 µs；跨节点更大，没测 | 52.6 µs；跨节点没测 | 实测（只有 a 节点有 nsys） |
| 线上传输 | 每 rank 每层跨机 1880 KB，按 50 GB/s 约 38 µs | 455 KB，约 9 µs | 字节数实测，时间估算 |
| 加权求和本身 | 约 8 µs（接收 kernel 的最短时间 8.2 µs） | 约 7 µs（7.3 µs） | 实测 |
| 其余 | 约 100 µs，推测主要是跨节点的快慢差 | 约 13 µs | 推测 |

快慢差是在专家计算这一段拉开的：dispatch 接收结束时，同节点 8 卡只差 17.4 µs 和 9.4 µs；到 combine 发送开始时已经差 58.5 µs 和 52.6 µs。原因是各 rank 收到的 token 数不同，gate_up masked GEMM 在 31 到 128 µs 之间波动。不用 EPLB 的话，这部分不均衡无法消除，能做的是把专家计算这段整体缩短，或者把传输藏到计算后面。

### 6.3 优化方向

**A. `silu_mul_quant_varlen` 按实际条数启动**？？？

这个 kernel 的启动方式在 `jit_kernel/csrc/deepseek_v4/silu_and_mul_masked_post_quant.cuh` 里：grid 是 `num_tokens × topk` 个 block，`num_tokens` 是 masked 布局按最大容量设的行数（nsys 里 grid = 32768，即 4096 × 8）。每个 block 先对全部专家的 `masked_m` 做一次前缀和，再判断自己是否落在有效范围内，不在就直接返回（`get_work()` 和 `if (!valid) return;`）。每 rank 每层实际只有约 203 条（1k/1k）和 50 条（32k/1k）要处理，99% 以上的 block 是空跑，所以耗时固定在约 27 µs，不随 batch 变化。

改成按 SM 数启动的常驻 grid，在 kernel 内按 `masked_m` 循环处理有效行，估计能降到约 3 µs。所有 rank 的专家计算都会缩短同样的时间，combine 发送和接收完成也随之提前。

**B. down GEMM 和 combine 发送融合**？

combine 的目标 rank 在发送前就已知（就是 token 的来源 rank），down GEMM 每算完一个 tile，就可以把结果写进发送 buffer 并发出 RDMA，让传输和 GEMM 重叠。最多能藏掉线上传输的时间：1k/1k 约 38 µs，32k/1k 约 9 µs。前提是传输处在关键路径上；需要同时改 DeepGEMM 的 epilogue 和 DeepEP 的发送协议。

**C. combine 接收的尾部融合**

DeepEP 的 combine 接收按 token 循环，一个 token 的完整 6144 维由同一个 SM 里的一组 warp 处理（`internode_ll.cu` 第 1036、1075 行附近的 `token_idx` 循环）。所以可以在加权求和之后，就地完成：加共享专家输出、加残差、RMSNorm、FP8 量化，直接输出下一层 GEMM 要的格式。能省掉 `CUDAFunctor_add<BFloat16>`、`fused_add_rmsnorm`、`per_token_group_quant` 这 3 个 kernel 和它们之间的空隙。

### 6.4 收益（估算）

| 方向                                | 每层节省            | 每 step 节省          | 占 step      |
| --------------------------------- | --------------- | ------------------ | ----------- |
| A：`silu_mul_quant_varlen` 按实际条数启动 | 约 25 µs / 24 µs | 约 1.9 ms / 1.8 ms  | 3.5% / 4.9% |
| B：down GEMM + combine 发送融合        | 最多 38 µs / 9 µs | 最多 2.8 ms / 0.7 ms | 5.3% / 1.9% |
| C：combine 接收尾部融合（加、norm、量化）       | 约 7 µs / 6.5 µs | 约 0.5 ms / 0.5 ms  | 1.0% / 1.3% |
| D：`zero_copy`                     | 几 µs            | 小于 0.4 ms          | 小于 1%       |

斜杠前是 1k/1k，后是 32k/1k。
