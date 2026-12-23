# DSV4-Flash prefill（PPU TP8，插件 + flagcx）asys 报告的 kernel 分析

## 1. 概要

分析 `prefill_fc_tp8_20261118-111849_3.asysrep`：DeepSeek-V4-Flash W8A8-INT8 在 PPU-175 上做 P 侧 TP8 prefill（插件 + flagcx），16K 输入、10 条请求，抓到 6 次 forward。在 PPU 上用 `asys export` 导出 sqlite，用 `nsys-kernel-graph` skill 按子层（每层的 attention 和 FFN 各算一个子层）切分 device 0 的 kernel，对照容器里 sglang 的 `models/deepseek_v4.py` 和 `deepseek_v2.DeepseekV2MoE` 标出含义和 shape，画了 c4 层 attention 和 FFN 的调用图。

**结论：第一个 8192 token 的 forward 里，c4 层的 attention 子层占 53.7%，其中 `flash_sparse_decode_fwd_kernel` 一项占整个 forward 的 36.3%；另外 `get_mla_metadata_kernel` 每层都要单独跑 1.6 到 1.7 ms（grid 只有 1 个 block），合计占 7.4%，是看起来最容易下手的一项，但它能否跨层复用还没有核实。**

## 2. 数据与口径

| 项目 | 内容 |
|---|---|
| 报告 | `/Users/joker/Desktop/project/baai/sglang-plugin-fl/liuda/new-ppu-dpsk-optim/asys/prefill_fc_tp8_20261118-111849_3.asysrep`（md5 `37e9ee5afa9b0bbbbe35ef13bbc8cf4f`，和机器上 `dpsk/asys/` 的一致） |
| 导出 | PPU-175 的 `liuda` 容器：`asys export -f true -o ... .asysrep`（Asight Systems v2.1.1），22 秒；sqlite 已拷回本地 `/Users/joker/Desktop/project/baai/sglang-plugin-fl/liuda/new-ppu-dpsk-optim/asys/sqlite/prefill_fc_tp8_20261118-111849_3.sqlite`（md5 `a8231bdbaf60361b8ec561f6d8ce1fd1`） |
| kernel 表 | `HGPTI_ACTIVITY_KIND_KERNEL`，列和 nsys 的 `CUPTI_ACTIVITY_KIND_KERNEL` 相同；8 张卡各 15734 个 kernel |
| 模型 | 43 层，hidden 4096，64 个头（每 rank 8 个），head_dim 512，q_lora 1024，o_groups 8，o_lora 1024；`hc_mult = 4`；256 个路由专家选 6，intermediate 2048，1 个共享专家；`compress_ratios`：第 0、1 层不压缩，偶数层 2~42 压缩比 4（带 indexer，`index_topk = 512`），奇数层 3~41 压缩比 128；前 3 层 hash 路由 |
| 口径 | 只看 device 0；子层用 `sm80_tf32_hc_prenorm_gemm_impl` 切分（每层 2 个），forward 用 `_hc_head_kernel` 切分；耗时取同类子层的中位数 |
| 已知限制 | 每种配置只抓了 1 轮；所有 kernel 都在同一条 stream 上串行，没有多流重叠 |

## 3. 总体耗时

### 每次 forward（device 0）

| forward | token 数（`_per_token_quant_int8` 的 grid） | kernel 数 | 跨度 ms | kernel 忙 ms |
|---|---|---|---|---|
| 0 | 8192 | 2560 | 1001.7 | 998.3 |
| 1 | 8192 | 2577 | 1231.4 | 1228.0 |
| 2 | 7623 | 2605 | 1791.3 | 1228.3 |
| 3 | 7643 | 2637 | 1235.5 | 1232.1 |
| 4 | 2279 | 2778 | 1028.6 | 394.1 |
| 5 | 1 | 2541 | 3186.3 | 216.8 |

### forward 0（8192 token）按子层类型

| 子层类型 | 个数 | 每个子层 ms | 合计 ms | 占 forward 忙 |
|---|---|---|---|---|
| attention，c4（带 indexer） | 21 | 25.52 | 535.9 | 53.7% |
| attention，c128 | 20 | 10.71 | 214.2 | 21.5% |
| FFN，gate 路由 | 40 | 5.29 | 211.7 | 21.2% |
| attention，不压缩 | 2 | 8.89 | 17.8 | 1.8% |
| FFN，hash 路由 | 3 | 5.24 | 15.7 | 1.6% |

### forward 0 耗时最多的 kernel

| kernel | 合计 ms | 占 forward 忙 |
|---|---|---|
| `flash_sparse_decode_fwd_kernel` | 362.4 | 36.3% |
| `Kernel` | 177.2 | 17.8% |
| `device_kernel` | 104.5 | 10.5% |
| `get_mla_metadata_kernel` | 73.7 | 7.4% |
| `pcclKernel_AllReduce_RING_LL_Sum___ppu_bfloat16` | 51.9 | 5.2% |
| `sm80_tf32_hc_prenorm_gemm_impl` | 41.2 | 4.1% |
| `gemm_ktype0_aiu1_mtype1_dtypeBF16xBF16xFP32xFP32xFP32_tile256x128x64x64x64x2_layout0x1x0x0` | 40.1 | 4.0% |
| `mhc_post_tilelang_kernel` | 25.5 | 2.6% |
| `gemm_ktype0_aiu1_mtype1_dtypeBF16xBF16xFP32xBF16xBF16_tile256x128x64x64x64x2_layout0x1x0x0` | 22.9 | 2.3% |
| `mhc_pre_big_fuse_with_norm_tilelang_kernel` | 15.9 | 1.6% |
| `_fwd_kernel_ep_gather` | 10.2 | 1.0% |
| `_per_token_quant_int8` | 9.6 | 1.0% |
| `_fwd_kernel_ep_scatter_2_optimal` | 9.2 | 0.9% |
| `fused_q_indexer_rope_hadamard_int8` | 7.1 | 0.7% |
| `vectorized_elementwise_kernel` | 6.5 | 0.6% |

各 forward 的 token 数和批次结构对得上之前的记录：前两次是不命中缓存的 8192 token 分块，之后是合批的请求。forward 5 只有 1 个 token，却有 216.8 ms 的 kernel 时间、3.2 s 的跨度；forward 2 的跨度比 kernel 时间多 563 ms。这两点的原因没有查。

## 4. c4 层 attention 子层的调用图（35 个 kernel）

c128 层少了整个 Indexer，Compressor 换成一次 `flash_c128_prefill`，共 24 个 kernel，每个子层 10.7 ms；第 0、1 层不压缩，共 21 个 kernel，每个子层 8.9 ms。

```mermaid
%% DeepSeek-V4-Flash W8A8-INT8 prefill on PPU-ZW810E, TP8, plugin + flagcx (prefill_fc_tp8_20261118-111849_3.asysrep).
%% Attention sub-layer of a compress-ratio-4 layer (layers 2, 4, ..., 42; 21 per forward), 35 kernels, all on one stream.
%% T = 8192 tokens (forward 0, first uncached 8192-token chunk). Local heads per rank = 64 / 8 = 8. Durations: median over the 21 layers, device 0.
%% Solid edge = confirmed in sglang deepseek_v4.py; dashed edge = inferred from kernel order and names.
%% legend: mhc = mHC（hc_mult=4 的残差流）
%% legend: attn = MLA 投影与写 KV
%% legend: idx = Indexer（选 top-512 压缩块）
%% legend: comp = Compressor（每 4 个 token 压成 1 个）
%% legend: core = 稀疏 attention
%% legend: comm = TP 通信
flowchart TD
  classDef mhc fill:#eaf6ea,stroke:#3c8a3c,color:#111
  classDef attn fill:#e8f1fb,stroke:#3b6ea8,color:#111
  classDef idx fill:#fdf2e3,stroke:#c07a12,color:#111
  classDef comp fill:#f3e8fb,stroke:#7a3ba8,color:#111
  classDef core fill:#fff2cc,stroke:#b8860b,stroke-width:2px,color:#111
  classDef comm fill:#fde8e8,stroke:#b03a3a,stroke-width:2px,color:#111
  classDef io fill:#ffffff,stroke:#555,color:#111

  IN["上一子层的 residual：[T, 4, 4096]（hc_mult = 4 条流）"]:::io

  subgraph PRE["mHC pre（attn_norm）"]
    direction TB
    P0["sm80_tf32_hc_prenorm_gemm_impl · 479.8 µs<br/>residual [T, 16384] × hc_fn^T [16384, 24]（tf32）→ [T, 24]，同时算平方和"]
    P1["mhc_pre_big_fuse_with_norm_tilelang_kernel · 183.5 µs<br/>20 轮 Sinkhorn → pre / post / comb<br/>x = Σ pre · residual，再 RMSNorm → x [T, 4096] bf16"]
    P2["_per_token_quant_int8 · 52.0 µs<br/>x → [T, 4096] int8 + scale [T]"]
  end

  subgraph QKV["q / kv 投影"]
    direction TB
    A3["cutlass::Kernel（deep_gemm int8）· 441.6 µs<br/>wqkv_a：[T, 4096] × [4096, 1536] → q_lora [T, 1024] + kv [T, 512]"]
    A4["elementwise_kernel direct_copy · 25.1 µs<br/>q_lora 切片转连续"]
    A5["rms_norm_kernel · 12.3 µs<br/>q_norm → q_lora [T, 1024]"]
    A6["_per_token_quant_int8 · 14.0 µs<br/>q_lora → int8"]
    A7["cutlass::Kernel（deep_gemm int8）· 383.4 µs<br/>wq_b：[T, 1024] × [1024, 4096] → q [T, 8, 512]"]
    A8["fused_q_norm_rope · 81.6 µs<br/>q 每头 norm + rope（后 64 维）"]
    A9["fused_k_norm_rope_flashmla · 39.2 µs<br/>kv_norm + rope，写入滑窗 KV cache"]
  end

  subgraph IDX["Indexer"]
    direction TB
    I10["gemm BF16 → BF16（tile256x64）· 91.6 µs<br/>x → 每个 index 头的权重 [T, 64]"]
    I11["_per_token_quant_int8 · 15.1 µs<br/>q_lora → int8"]
    I12["cutlass::Kernel（deep_gemm int8）· 759.4 µs<br/>indexer wq_b：[T, 1024] × [1024, 8192] → q_idx [T, 64, 128]"]
    I13["fused_q_indexer_rope_hadamard_int8 · 336.8 µs<br/>q_idx 做 rope + Hadamard 变换 + int8 量化"]
    I14["gemm BF16 → FP32（tile128x128）· 275.5 µs<br/>indexer 的 compressor 投影：x → 待压缩的 index key"]
    I15["flash_c4_prefill 128 · 7.0 µs + write_c4_prefill 128 · 2.9 µs<br/>每 4 个 token 压成 1 个 index key，写缓存"]
    I17["fused_norm_rope_indexer · 5.3 µs<br/>压缩后的 index key 做 norm + rope"]
    I18["Sm80PagedMqaLogits（device_kernel）· 4948.7 µs<br/>q_idx × 全部压缩 index key → 打分 logits"]
    I19["topk_512_transform_v3 · 201.6 µs<br/>每个 query 选 top-512 个压缩块（index_topk = 512）"]
  end

  subgraph CMP["Compressor（主 KV）"]
    direction TB
    C20["gemm BF16 → FP32（tile256x128）· 1032.4 µs<br/>compressor 投影：x → 待压缩的 KV"]
    C21["flash_c4_prefill 512 · 41.8 µs + write_c4_prefill 512 · 3.0 µs<br/>每 4 个 token 压成 1 个 KV（512 维），写缓存"]
    C23["fused_norm_rope_flashmla · 12.0 µs<br/>压缩 KV 做 norm + rope"]
  end

  subgraph CORE["稀疏 attention"]
    direction TB
    S24["get_mla_metadata_kernel · 1716.7 µs<br/>grid 1 × 1，block 32：生成 split-kv 调度元数据"]
    S25["flash_sparse_decode_fwd_kernel · 12366.2 µs<br/>q [T, 8, 512] 对滑窗 128 个 token + top-512 压缩块做 attention，带 attn_sink"]
    S26["flash_fwd_splitkv_mla_combine_kernel · 78.0 µs<br/>合并分块结果 → o [T, 8, 512]"]
    S27["deepseek_rope_kernel · 19.0 µs<br/>o 的 rope 部分做逆 rope"]
  end

  subgraph OUT["输出投影"]
    direction TB
    O28["gemm BF16 → BF16（tile256x128）· 523.2 µs<br/>wo_a（torch.einsum）：o [T, 1, 4096] × [1, 1024, 4096] → [T, 1024]"]
    O29["_per_token_quant_int8 · 14.4 µs"]
    O30["cutlass::Kernel（deep_gemm int8）· 383.1 µs<br/>wo_b：[T, 1024] × [1024, 4096] → 部分和 [T, 4096]"]
    O31["pcclKernel_AllReduce_RING_LL_Sum bf16 · 649.6 µs<br/>8 卡求和 → attn_out [T, 4096]"]
  end

  POST["mhc_post_tilelang_kernel · 296.2 µs<br/>residual = post · attn_out + comb · residual → [T, 4, 4096]<br/>之后 2 个 FillFunctor float（1.9 + 1.2 µs）清零缓冲区"]:::mhc
  NX["FFN 子层（下一个 mHC pre）"]:::io

  IN --> P0 --> P1 --> P2 --> A3
  A3 -->|"q_lora"| A4 --> A5 --> A6 --> A7 --> A8
  A3 -->|"kv"| A9
  P1 -->|"x"| I10
  A5 -->|"q_lora"| I11 --> I12 --> I13
  P1 -->|"x"| I14 --> I15 --> I17 --> I18
  I13 --> I18
  I10 -->|"weights"| I18
  I18 --> I19
  P1 -->|"x"| C20 --> C21 --> C23
  I19 -->|"top-512 索引"| S25
  A8 -->|"q"| S25
  A9 -->|"滑窗 KV"| S25
  C23 -->|"压缩 KV"| S25
  S24 -.-> S25
  S25 --> S26 --> S27 --> O28 --> O29 --> O30 --> O31 --> POST
  IN -->|"residual"| POST
  P1 -.->|"post, comb"| POST
  POST --> NX

  class P0,P1,P2 mhc
  class A3,A4,A5,A6,A7,A8,A9 attn
  class I10,I11,I12,I13,I14,I15,I17,I18,I19 idx
  class C20,C21,C23 comp
  class S24,S25,S26,S27 core
  class O28,O29,O30 attn
  class O31 comm
```

浏览器版：[dsv4_attn_c4_kernel_graph.html](<file:///Users/joker/Desktop/project/baai/sglang-plugin-fl/liuda/new-ppu-dpsk-optim/asys/analysis/dsv4_attn_c4_kernel_graph.html>)

## 5. FFN 子层的调用图（29 个 kernel）

```mermaid
%% DeepSeek-V4-Flash W8A8-INT8 prefill on PPU-ZW810E, TP8, plugin + flagcx (prefill_fc_tp8_20261118-111849_3.asysrep).
%% FFN sub-layer with gate routing (layers 3..42; layers 0..2 use hash routing: moe_hash_topk_fused replaces moe_fused_gate_kernel). 29 kernels, one stream.
%% T = 8192 tokens (forward 0). Experts: 256 routed, top-6, intermediate 2048; 1 shared expert. Durations: median over 39 layers, device 0.
%% Shapes marked "推断" assume experts and the shared expert are TP-sharded 8 ways (intermediate 2048 / 8 = 256 per rank).
%% legend: mhc = mHC（hc_mult=4 的残差流）
%% legend: shared = 共享专家
%% legend: route = 路由
%% legend: expert = 路由专家（grouped GEMM）
%% legend: comm = TP 通信
flowchart TD
  classDef mhc fill:#eaf6ea,stroke:#3c8a3c,color:#111
  classDef shared fill:#e8f1fb,stroke:#3b6ea8,color:#111
  classDef route fill:#fdf2e3,stroke:#c07a12,color:#111
  classDef expert fill:#f3e8fb,stroke:#7a3ba8,color:#111
  classDef comm fill:#fde8e8,stroke:#b03a3a,stroke-width:2px,color:#111
  classDef io fill:#ffffff,stroke:#555,color:#111

  IN["attention 子层之后的 residual：[T, 4, 4096]"]:::io

  subgraph PRE["mHC pre（ffn_norm）"]
    direction TB
    P0["sm80_tf32_hc_prenorm_gemm_impl · 478.3 µs<br/>residual [T, 16384] × hc_fn^T [16384, 24] → [T, 24]"]
    P1["mhc_pre_big_fuse_with_norm_tilelang_kernel · 185.1 µs<br/>Sinkhorn → pre / post / comb；h = RMSNorm(Σ pre · residual) [T, 4096]"]
    P2["_per_token_quant_int8 · 52.0 µs<br/>h → int8"]
  end

  subgraph SH["共享专家（先算）"]
    direction TB
    S3["cutlass::Kernel（deep_gemm int8）· 162.2 µs<br/>gate_up：[T, 4096] × [4096, 512] → [T, 512]（推断）"]
    S4["silu_mul_clamp_kernel · 6.2 µs<br/>SiLU(gate) × up，带 swiglu_limit 截断 → [T, 256]"]
    S5["_per_token_quant_int8 · 6.2 µs"]
    S6["cutlass::Kernel（deep_gemm int8）· 143.0 µs<br/>down：[T, 256] × [256, 4096] → shared_out [T, 4096]（推断）"]
  end

  subgraph RT["路由"]
    direction TB
    R7["gemm BF16 → FP32（tile256x128）· 182.4 µs<br/>router gate：h [T, 4096] × [4096, 256] → logits [T, 256] fp32"]
    R8["moe_fused_gate_kernel · 34.6 µs<br/>sqrtsoftplus 打分 + bias → top-6 专家和权重<br/>（第 0~2 层换成 moe_hash_topk_fused · 6.0 µs，按 token id 哈希选专家）"]
  end

  subgraph EX["路由专家"]
    direction TB
    E9["_per_token_quant_int8 · 45.8 µs<br/>h → int8"]
    E10["_count_expert_num_tokens · 9.2 µs<br/>统计每个专家分到的 token 数"]
    E11["_fwd_kernel_ep_scatter_1 · 27.2 µs + _fwd_kernel_ep_scatter_2_optimal · 214.8 µs<br/>按专家重排：T × 6 = 49152 行"]
    E13["computeBlockInfoKernel 128 · 3.3 µs<br/>grouped GEMM 的分块信息"]
    E14["cutlass::Kernel（deep_gemm int8 grouped）· 1179.8 µs<br/>gate_up：[49152, 4096] × 每专家 [4096, 512] → [49152, 512]（推断）"]
    E15["elementwise_kernel ×2（60.3 + 63.2 µs）+ CatArrayBatchedCopy（43.3 µs）<br/>推断：按 swiglu_limit 分别截断 gate 和 up，再拼回"]
    E18["act_and_mul_kernel（flashinfer）· 30.6 µs<br/>SiLU(gate) × up → [49152, 256]"]
    E19["_per_token_quant_int8 · 31.0 µs"]
    E20["computeBlockInfoKernel 64 · 3.9 µs"]
    E21["cutlass::Kernel（deep_gemm int8 grouped）· 1071.8 µs<br/>down：[49152, 256] × 每专家 [256, 4096] → [49152, 4096]（推断）"]
    E22["_fwd_kernel_ep_gather · 238.0 µs<br/>按 top-6 权重加权求和、还原 token 顺序 → [T, 4096]"]
  end

  A23["vectorized_elementwise_kernel AUnaryFunctor bf16 · 32.0 µs<br/>推断：乘 routed_scaling_factor = 1.5"]:::expert
  A24["vectorized_elementwise_kernel CUDAFunctor_add bf16 · 112.3 µs<br/>routed + shared_out"]:::io
  AR["pcclKernel_AllReduce_RING_LL_Sum bf16 · 572.7 µs<br/>8 卡求和 → ffn_out [T, 4096]"]:::comm
  POST["mhc_post_tilelang_kernel · 296.2 µs<br/>residual = post · ffn_out + comb · residual → [T, 4, 4096]<br/>之后 2 个 FillFunctor float 清零"]:::mhc
  NX["下一层的 attention 子层"]:::io

  IN --> P0 --> P1 --> P2
  P2 --> S3 --> S4 --> S5 --> S6
  P1 -->|"h（bf16）"| R7 --> R8
  P1 -->|"h"| E9
  R8 -->|"topk ids"| E10 --> E11
  E9 --> E11 --> E13 --> E14 --> E15 --> E18 --> E19 --> E20 --> E21 --> E22
  R8 -->|"topk 权重"| E22
  E22 --> A23 --> A24
  S6 -->|"shared_out"| A24
  A24 --> AR --> POST
  IN -->|"residual"| POST
  P1 -.->|"post, comb"| POST
  POST --> NX

  class P0,P1,P2 mhc
  class S3,S4,S5,S6 shared
  class R7,R8 route
  class E9,E10,E11,E13,E14,E15,E18,E19,E20,E21,E22 expert
```

浏览器版：[dsv4_ffn_kernel_graph.html](<file:///Users/joker/Desktop/project/baai/sglang-plugin-fl/liuda/new-ppu-dpsk-optim/asys/analysis/dsv4_ffn_kernel_graph.html>)

## 6. 观察

1. **稀疏 attention 是大头。** `flash_sparse_decode_fwd_kernel` 在 c4 层每次 12.4 ms，c128 层 4.8 ms，不压缩的层 3.3 ms，合计 362.4 ms，占 forward 0 的 36.3%。
2. **`get_mla_metadata_kernel` 每层都跑一遍，且几乎是单线程。** grid 1 × 1、block 32，每层 1.6 到 1.7 ms，43 层合计 73.7 ms（7.4%）。如果它的输出只取决于这一批请求和压缩比、和具体哪一层无关，那么每次 forward 按 3 种压缩比各算一次就够了，最多能省约 70 ms；这个前提没有核实，要先看这个 kernel 的输入。
3. **Indexer 的打分 kernel 占 10.5%。** `Sm80PagedMqaLogits` 只在 21 个 c4 层跑，每次 4.9 ms，合计 104.5 ms。
4. **mHC 的开销约 8%。** 每个子层都有 `sm80_tf32_hc_prenorm_gemm_impl`（0.48 ms）、`mhc_pre_big_fuse_with_norm_tilelang_kernel`（0.18 ms）和 `mhc_post_tilelang_kernel`（0.30 ms），86 个子层合计约 82.6 ms。
5. **TP8 的 all-reduce 每个子层约 0.57 到 0.65 ms**，86 次合计 51.9 ms（5.2%），在不压缩的层上是 0.96 ms，原因没查。
6. **FFN 子层 5.3 ms 里**，路由专家的两个 grouped GEMM 合计约 2.25 ms，按专家重排和还原（`_fwd_kernel_ep_scatter_*`、`_fwd_kernel_ep_gather`）约 0.48 ms，推断为 swiglu 截断的两个 elementwise 加一次拼接约 0.17 ms。

## 7. 未核实的地方

- 图里标“推断”的 kernel 含义和 shape 没有逐个对照源码：indexer 的 `weights_proj`、两个 compressor 投影的输出维度、专家和共享专家按 TP8 切分、两个 elementwise 是 swiglu 截断、`AUnaryFunctor` 是乘 `routed_scaling_factor`。
- 只看了 device 0，没有比较 8 张卡之间的差异。
- 没有和纯镜像（`prefill_ori_tp8_20261118-113325_1.asysrep`）逐 kernel 对比。

## 8. 产物索引

| 产物 | 路径（`/Users/joker/Desktop/project/baai/sglang-plugin-fl/liuda/new-ppu-dpsk-optim/asys/` 下） |
|---|---|
| 导出的 sqlite | `sqlite/prefill_fc_tp8_20261118-111849_3.sqlite` |
| 每种子层的逐 kernel 表（耗时、grid、shared memory、寄存器） | `analysis/fc_tp8_fwd0_dev0.md`、`.json` |
| 总体耗时表和生成脚本 | `analysis/summary_fc_tp8.md`、`analysis/summarize_fc_tp8.py` |
| 调用图 | `analysis/dsv4_attn_c4_kernel_graph.mmd` / `.html`，`analysis/dsv4_ffn_kernel_graph.mmd` / `.html` |
| 切分统计用的脚本 | `~/.claude/skills/nsys-kernel-graph/scripts/layer_kernels.py`（参数：`--marker 'sm80_tf32_hc_prenorm_gemm_impl' --forward-end '_hc_head_kernel' --forward-index 0`） |
