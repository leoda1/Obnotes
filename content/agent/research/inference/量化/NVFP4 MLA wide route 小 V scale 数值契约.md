# NVFP4 MLA wide route 小 V scale 数值契约

<!-- fetch-tech:evidence-3e6e0952005d09e119:begin -->
## 2026-11-06 · fix(cake_mla): keep small V block scales in the NVFP4 MLA paged decode wide route (#7163)

来源：[原文](https://github.com/flashinfer-ai/flashinfer/pull/8837) | 原始日期：2026-11-05T19:47:56Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-06|2026-11-06]]

### 问题与结论

FlashInfer PR #8837 修复 `cake_mla_nvfp4_paged_decode` 的 `main_wide` 路径在小 V block scale 下的数值错误。旧实现把每个 token 的 V scale 统一除以 8；当原 scale 小于 `2^-3` 时会下溢，某些 stale scale byte（作者举例 `0x97`）会被解释成 E4M3 NaN。新实现按 token 选择 `k ∈ [0,3]` 的最小值，使缩放后的 V 保持在 E4M3 范围内，再在 row sums 后把 P 乘回 `2^(k-3)`。

这是正确性修复，代价是 wide route 变慢。它直接服务 Kimi-K3 / DeepSeek-V3 几何（512 latent + 64 RoPE），但只覆盖 FlashInfer experimental Cake 的 NVFP4 paged decode；不能把固定 head 的结果写成所有 MLA 或所有量化路径的普遍结论。

### 技术实现

该 package 有 narrow `main_rt16/32/48`、wide `main_wide`、BF16->NVFP4 query quantizer 和 split-KV merge programs。请求超过 48 个 packed `(token, head)` rows 时进入两个 CTA 的 wide schedule。旧路径用一个全局 `2^-3` V shift，P 计算和最终输出归一化默认这个 shift。新路径保存每 token 的 `k`，让 V 用 `2^-k` 缩放；softmax row sum 完成后，P 或等价的权重恢复乘数使用 `2^(k-3)`，最后保留原有 `2^-3` normalization。

Host binding 增加了 CUDA tensor、dtype、contiguous、同 device、dense leading dims、unit inner stride 和 build CUDA version 检查；registry 把生成程序从 `e7cb...` 切换到 `32a47...`。这是 ABI/输入契约的一部分，避免 TMA descriptor 把非连续或无法 fold 的 leading dimensions 当成合法布局。

### 调用逻辑

```text
cake_mla_nvfp4_paged_decode(query, paged_kv, page_table)
  └─ host route by packed rows / heads
       ├─ <= 48 rows -> main_rt16/32/48
       └─ > 48 rows -> main_wide (two CTA cluster)
            ├─ load Q and NVFP4 K/V pages
            ├─ per-token choose k=0..3 for V scale range
            ├─ QK + online softmax
            ├─ PV with V shifted by 2^-k
            ├─ compensate P by 2^(k-3) after row sums
            └─ optional split-KV reducer -> BF16 O / LSE
```

代码调用逻辑中的 `main_wide`、binding 和 reducer 关系来自 fixed diff；没有声称当前仓库已有 GPU GET 或跨节点 transport。

### 证据与实验

- 代码：merged PR [#8837](https://github.com/flashinfer-ai/flashinfer/pull/8837)，固定 head `6d98fce38f481163df1a17d46fd1640eb1756ace`；关键目录为 `flashinfer/experimental/cake_mla_nvfp4_paged_decode/`，测试为 `tests/experimental/test_cake_mla_nvfp4_paged_decode.py`。
- 旧/new baseline：old wide program `e7cb458f5e586352cfcb`，new wide program `32a47bbfa05aebbc97c5`；CUDA 13.4、PyTorch 2.14.1+cu130；GB300 sm_103a 与 GB200 sm_100a，均 152 SM，page size 64；CUDA graph replay、cold L2、同一进程 A/B。
- 作者报告 wide route old/new 比值：GB300 0.934-0.993，GB200 0.937-0.981，即新修复约慢 0.7%-7.1%；narrow route 基本在约 ±1% 测量波动内。`mirror_h96_b8_q1_kv342305` 为 GB300 273.31 -> 292.58 us，GB200 307.44 -> 328.19 us；`mtp_h12_b8_q8_kv342305` 为 273.70 -> 292.93 us / 309.12 -> 329.86 us。
- `complete_call_h12_b8_q1_kv131072` 包含 attention 和 split-KV merge，GB300 85.73 -> 85.71 us，GB200 87.50 -> 87.52 us。作者说明部分 20-call drift gate 不稳定，若干行单独 400-call warmup 重测，因此数字不是统一的端到端 serving benchmark。

### 适用性与局限

目标模型映射是 Kimi-K3 / DeepSeek-V3 几何，而不是已验证的 GLM 或 MiniMax H3。它对 DSA/MLA 的启示是：量化 attention 的 scale shift 必须按 token 或 block 的真实动态范围保存恢复因子，不能为降低指令数强行使用固定 shift。适用硬件是 SM100/SM103，CUDA 13.4；Rubin 有单独 package，不能直接外推。

该修复没有改变 narrow route，也没有证明输出质量、长序列服务 TPOT 或 PD 分离收益。数值修复与性能回退之间的 trade-off 是明确的：旧路径可能生成错误/NaN，不能以旧的更快 latency 作为可接受 baseline。仓库生成源由 Cake exporter 维护，不能手改生成 CUDA 文件。

### 待验证

- 用固定输入覆盖 scale byte 接近 `2^-3`、更小 scale、stale page 和 split-KV，比较 O/LSE/NaN 以及 per-token k 的边界。
- 在 Kimi-K3、DeepSeek-V3.2/GLM sparse MLA 的实际 H/head/query length 组合中确认是否进入 wide route，并测完整 decode step，而不是只测 kernel call。
- 检查 CP/DCP 或 PD handoff 时 V scale 和 page table 的 owner/lifetime，避免把修复后的数值契约破坏在跨 rank cache packing 中。
- 用同一 warmup/drift gate 重测 GB200/GB300，分别报告 attention、reducer 和完整 serving latency。

### 可追溯证据
- [code_verified] Wide route uses the smallest per-token k in 0..3 that keeps V in E4M3 range and restores P by 2^(k-3).：[证据](https://github.com/flashinfer-ai/flashinfer/blob/6d98fce38f481163df1a17d46fd1640eb1756ace/flashinfer/experimental/cake_mla_nvfp4_paged_decode/README.md)，锚点：main_wide per-token 2^-k scale shift and P compensation
- [code_verified] Binding checks CUDA device, dtype, contiguity, foldable leading strides, unit inner stride and build CUDA version before launch.：[证据](https://github.com/flashinfer-ai/flashinfer/blob/6d98fce38f481163df1a17d46fd1640eb1756ace/flashinfer/experimental/cake_mla_nvfp4_paged_decode/csrc/cake_mla_nvfp4_paged_decode/cake_mla_nvfp4_paged_decode_32a47bbfa05aebbc97c5_binding.cu)，锚点：cake_ffi_checks.h and generated main_wide binding
- [author_reported] Author reports wide route old/new ratios 0.934-0.993 on GB300 and 0.937-0.981 on GB200, with narrow routes near measurement noise; no local GPU reproduction.：[证据](https://github.com/flashinfer-ai/flashinfer/pull/8837)，锚点：Performance table, CUDA 13.4, GB300/GB200, tests

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-3e6e0952005d09e119:end -->
