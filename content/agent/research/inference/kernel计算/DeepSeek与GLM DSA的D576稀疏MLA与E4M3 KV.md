# DeepSeek与GLM DSA的D576稀疏MLA与E4M3 KV

<!-- fetch-tech:evidence-cd65a766ca2e2af99e:begin -->
## 2026-11-09 · feat(prims_ts): DSA (GLM-5.3 / DeepSeek-V3.2) sparse MLA decode with an E4M3 KV cache through the sparse MLA wrapper (#6536)

来源：[原文](https://github.com/flashinfer-ai/flashinfer/commit/9487b7246bd2d5a5fd71269de7f70457df5aea5c) | 原始日期：2026-10-29T01:33:31Z | 状态：default_branch_commit | 日报：[[agent/research/weekly/2026-Q4#2026-11-09|2026-11-09]]

### 问题与结论

FlashInfer 固定提交 `9487b7246bd2d5a5fd71269de7f70457df5aea5c`（2026-10-29，default branch commit）把 DeepSeek-V3.2 / GLM-5.3 的 DSA sparse MLA 接入现有 Prim-TS sparse MLA wrapper。它不是另造 public API，而是用 `plan(kv_lora_rank=512, qk_rope_head_dim=64)` 选择 D576 模式；查询和 KV row 是 E4M3 的 576 维，其中前 512 维是 latent/value，后 64 维是 RoPE。

最重要的工程结论是：D576 的性能来自固定的 1CTA keeps-MMA-AB 配置、Gather4 row loads、按小 grid 选择 split-KV/V 维度拆分，以及 CUDA Graph 可复用的 plan。适用边界很窄：代码和测试只允许 SM100/SM103、E4M3 输入、64 或 128 query heads、单一 contiguous KV pool；不支持额外 pool、sinks、output quantization 或 tensor scales。它直接覆盖 DeepSeek/GLM DSA decode，但不能泛化为 Kimi 普通 MLA 或任意 NVIDIA GPU 的通用 kernel。

### 技术实现

入口 wrapper 通过 query 最后维度判断 D576，调用 `plan()` 固定 `kv_lora_rank=512` 和 `qk_rope_head_dim=64`。`run()` 将 `[N,576]` KV pool 视为一条 row stream，indices 是 storage-row INT32 map，允许任意位置的 `-1` holes；lengths 为每行的运行时长度。输出是 BF16 `[T,H,512]`，LSE 仍为自然对数。

kernel 配置是每个 token、64 heads 一个 CTA；H=128 时以两个物理 64-head position 表示。四个 loader warps 通过 Gather4 取 routed rows，使用 10-stage ring 和 compact 64B RoPE stage。代码注释记录 QK(t+1) 在 PV(t) 之前发出，V 再从 L2 gather；保留 V 会把 softmax 和下一轮 QK 串起来，因此这个布局不是简单的“把 KV 放 shared memory”。

小 grid 的 policy 从 `num_ctas = batch_size * max_seq_len_q * ceil(heads/64)` 和 top-k 计算 split。少于 96 CTAs 时，top-k 以 128-token tile 为单位切成 16/8/4/2 个连续范围；当 split grid 仍只占四分之一或二分之一 SM 时，再把 512 V columns 分成 4 或 2 片。V slice 会重复 QK/softmax，换取更高的并行度；达到一波工作量后恢复 `(1,1)`，避免 merge traffic。

split 结果由并行 global-memory reducer 合并。D576 计划从 Python 侧传正的 finite `softmax_scale`/`output_scale`，CUDA Graph 捕获后这些 scalar 是 capture-time 值；如果运行期需要变化，必须重新 plan 或改为上游稳定的配置，不应把 Python scalar 当作动态 device tensor。

### 调用逻辑

```text
batch_sparse_mla_decode_with_paged_kv_cache(query576, kv_cache, indices, lengths)
  └─ BatchSparseMLADecodePagedTSWrapper.plan()
       ├─ qk_rope_head_dim=64 → D576 config
       ├─ select_sparse_mla_d576_split()
       │    ├─ split-KV S ∈ {16, 8, 4, 2} for under-filled wave
       │    └─ V head-dim split 4 / 2 while grid ≤ 1/4 / 1/2 SMs
       └─ compile/cache one 1CTA keeps-MMA-AB kernel
            └─ wrapper.run(validate=False)
                 ├─ build/validate row maps and lengths
                 ├─ Gather4 routed E4M3 rows
                 ├─ QK(t+1) → softmax → PV(t) through 10-stage ring
                 ├─ split path: partial O + LSE → GMEM reducer + PDL
                 └─ store BF16 O and natural-log LSE
```

这是实际代码调用/数据流图；论文式“DSA indexer → sparse attention”不属于此提交，因此没有混入未实现的 upstream indexer 调用。`validate=True` 会同步检查元数据，CUDA Graph replay 应使用 `validate=False` 并保证 routes、pool 和 output lifetime 由调用方维护。

### 证据与实验

固定代码证据：`flashinfer/attention/prims_ts/mla_decode.py` 的 D576 `plan`/`run`/one-shot helper；`kernels/mla_decode/sparse_policy.py` 的 `D576_SPLIT_KV_MIN_CTAS`、`select_sparse_mla_d576_split`；`throughput_latency_1cta/kernel.py` 的 sparse D576 layout、Gather4 descriptor 和 producer dependency；测试 `tests/attention/test_attention_ts_sparse_mla.py` 的 D576 graph、forced split、packed MTP、invalid argument 和 capture tests。

作者在一张 B200、CUPTI cold L2、CUDA Graph、top-k 2048、GLM-5.3 shape、E4M3 cache 上比较 Prim-TS、FlashMLA 和 trtllm-gen。q_len=1、batch 1/2/4/8/16/32/64/128/148/256 的 Prim-TS 时间为 10.37/10.53/11.89/13.49/17.25/21.73/31.62/45.41/48.69/80.93 us，对 FlashMLA 的报告 speedup 为 2.17/2.29/2.06/1.81/1.63/1.55/1.62/1.73/1.88/1.73x。q_len=4、8K context 的 batch-token 1/2/4/8/16/32/64/128 对应 Prim-TS 11.14/13.12/16.38/19.76/28.27/40.29/73.39/139.63 us；8K×4 requests 的 context case 为 6475.77 us。

作者测试报告 D576 suite 31 passed，覆盖 top-k 4/66/136/1028/2048、H64/H128、holes、ragged/zero lengths、forced splits、CUDA Graph replay、packed MTP、NHD/HND layouts 和 invalid arguments。上述性能和测试是作者在 B200/GB200 条件下的报告，本 Mac 未执行 CUDA 编译或测试。固定提交本身是 default branch commit，不等于某个稳定 wheel 已包含全部依赖。

### 适用性与局限

对 DeepSeek-V3.2 和 GLM-5.3 DSA decode，代码的模型映射和 KV layout 直接对应；对 GLM 其他版本、DeepSeek V4 或 Kimi，要先核对 query dim、indexer/DSA 选择、KV row 格式和 serving wrapper。对 P/D 分离，这个改动属于 D 侧 sparse decode；P→D 的 KV transfer、跨节点 topology 和 lease 仍由另外的 transport 层解决。

它不支持 FP8 以外的 D576 input、page-padded pool、sinks、extra pool、output quantization 或超过 65535 query tokens 的单 plan。split launch 的 reducer 不是 bitwise 等价的 unsplit launch；LSE 的自然 log 约定和 zero-length 行的 `O=0, LSE=-inf` 是集成契约，不能沿用其他 combine kernel 的空行 sentinel。

### 待验证

- 在目标 DeepSeek-V3.2/GLM-5.x serving build 中确认上游 indexer 输出到 `indices/lengths` 的 shape、holes 和 row lifetime。
- 在 B200/GB200 上按真实 batch、top-k、MTP、context 重新 warm 每个 split bucket，报告 compile、graph capture、kernel 和端到端 decode 时间。
- 在跨 rank DSA/PD 场景验证 LSE 单位、empty-row 协议、route buffer 的 CUDA Graph 地址稳定性和 P→D KV cache 一致性。
- 补查后续 NVFP4 KV-cache draft；本提交明确将 NVFP4 variant 列为后续讨论，不能把 E4M3 D576 实现写成 NVFP4 支持。

### 可追溯证据
- [code_verified] A 576-wide query selects qk_rope_head_dim=64; run validates one E4M3 pool and launches the shared PrimTS decode helper with fixed plan state.：[证据](https://github.com/flashinfer-ai/flashinfer/blob/9487b7246bd2d5a5fd71269de7f70457df5aea5c/flashinfer/attention/prims_ts/mla_decode.py)，锚点：D576 plan/run and batch_sparse_mla_decode_with_paged_kv_cache, fixed SHA 9487b724
- [code_verified] Underfilled grids choose split-KV and V head-dimension splits based on top-k, CTA count and SM count.：[证据](https://github.com/flashinfer-ai/flashinfer/blob/9487b7246bd2d5a5fd71269de7f70457df5aea5c/flashinfer/attention/prims_ts/kernels/mla_decode/sparse_policy.py)，锚点：D576_SPLIT_KV_MIN_CTAS and select_sparse_mla_d576_split
- [code_verified] Fixed test diff covers E4M3 reference bounds, holes, ragged/zero lengths, CUDA Graph replay, packed MTP and forced split cases.：[证据](https://github.com/flashinfer-ai/flashinfer/blob/9487b7246bd2d5a5fd71269de7f70457df5aea5c/tests/attention/test_attention_ts_sparse_mla.py)，锚点：test_sparse_d576_graph, test_sparse_d576_forced_split, test_sparse_d576_packed_query
- [author_reported] B200/GB200 microbenchmarks and D576 suite counts are author reported; no local CUDA reproduction.：[证据](https://github.com/flashinfer-ai/flashinfer/commit/9487b7246bd2d5a5fd71269de7f70457df5aea5c)，锚点：commit description: Tests and Performance

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-cd65a766ca2e2af99e:end -->
