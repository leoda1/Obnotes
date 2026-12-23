# MLA上下文并行的低精度通信与延后展开

<!-- fetch-tech:evidence-816c12c417ee53de68:begin -->
## 2026-10-29 · [Perf][Attention][DCP] Gather the MLA chunked prefill context in fp8 under decode context parallelism

来源：[原文](https://github.com/vllm-project/vllm/pull/63935) | 原始日期：2026-10-27T04:22:04Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-10-29|2026-10-29]]

### 问题与结论

未读队列深读，原 PR #63935 创建于 2026-10-27。今天无法连通 GitHub，分析使用 10 月 28 日存档的 head `3a14805eaf07632296ea74f927a23a8b43eae0bd` 实际 9 文件 diff 和 PR 完整实验说明；当时为 open。没有刷新当前头或合入状态，不能写成今天刚发布。

普通 FP8 KV 在 MLA DCP chunked-context 路径中，原先先反量化成 BF16，再跨 DCP group all-gather。此改动推迟展开到通信之后，并用一个 Triton row-gather 同时完成重排与 FP8→BF16 展开。它优化的是 **DCP 组内读取历史上下文的路径**，不直接改变 P→D KV 传输协议。

确证是有条件的字节缩减和输入等价性；端到端收益远小于“通信字节减半”。完整旧 forward、collective manager 内部今天未能补取，以下只解释实际 diff 能证明的行为，不声称已走完全部运行时调用链。

### 技术实现

#### 何时可以直接传 FP8

`MLACommonMetadataBuilder.use_fp8_dcp_context()` 同时要求：后端显式 opt-in、DCP>1、prefill query 为当前平台 FP8、latent/RoPE 维度为 2 的幂，以及该 KV group 中每层均为普通 `fp8`/`fp8_e4m3`、`k_scale==1.0`、`kv_b_proj` 输入为 BF16。diff 只给 `TokenspeedMLAMetadataBuilder` 打开 `supports_fp8_dcp_context`，没有为所有 MLA backend 打开。

FP8 E4M3 的有限数值可精确表达为 BF16。当缩放为 1 时，先展开再传与先传再展开可得到相同元素；若缩放不为 1，这个简单变换不成立。`build()` 还检查启动后 scale 是否改变，改变就抛错，不尝试用已经分配为 FP8 的 workspace 悄悄回退。

`fp8_ds_mla` 等带专用 packing 的 cache 不在这条分支内。把“FP8”当成统一二进制格式会导致错误迁移。

#### Workspace 与 row mapping

builder 真正按 FP8 分配 chunked prefill workspace，而非将 BF16 buffer 重新 view。行宽为 `kv_lora_rank + qk_rope_head_dim`，总行数为配置 workspace 加每 DCP rank 的额外份额；通信 scratch 也从 dtype 得到字节数。对 512+64 维，一行 BF16 为 1152B、FP8 为 576B。该公式不含 row-index metadata 和最终 BF16 输出；不能说所有峰值临时显存都减半。

`dcp_context_row_indices()` 由每 request 的 padded local span、各 rank 实际长度与 chunk 起点构建 run。每个 `(request, rank)` 的有效 count 为 `min(max(local_len-start,0), padded)`；first row 为 `rank * num_local_context_tokens + request_padded_offset`。host 只准备 offsets/counts 的压缩 run，一次 H2D 后在设备端 `repeat_interleave` 展开成 int32 row index。这样去掉为每 request/rank 创建单独 `arange` 与切片的 Python 路径，但 metadata 构建仍有 host 与设备开销。

#### 传输之后再展开

`_context_parallel_compute_prefill_context()` 看到 chunk 有 `context_row_indices` 时，跳过原 `gather_and_maybe_dequant_cache`，用 `cp_gather_cache` 保留原始 FP8 行。all-gather 后不走 `reorg_kvcache`，改用 `gather_fp8_context_rows()`。

新增 Triton helper 每 program 处理32行，按 int32 row map 读取 FP8 source；分别写出 contiguous BF16 latent `[C,1,latent_dim]` 与 RoPE `[C,1,rope_dim]`，尾行 mask，0-row不 launch，四 warp。结果保持 BF16 的 `k_pe`，让下游 K/V pack 与原路径选择相同 kernel。diff 中后续投影、attention/LSE merge 算法没有因此换成另一种精度。

### 调用逻辑

```text
MLACommonMetadataBuilder 初始化
  └─ use_fp8_dcp_context() → group内每层与backend guard
       ├─ 不满足 → 保留原BF16/原cache路径
       └─ 满足 → 分配FP8 workspace，预热row-gather kernel
            └─ build() → 再查 k_scale → dcp_context_row_indices()
                 └─ _context_parallel_compute_prefill_context()
                      ├─ cp_gather_cache() → 原样FP8本地行
                      ├─ DCP all-gather（现有collective；内部未补读）
                      └─ gather_fp8_context_rows()
                           └─ Triton按row map读取 → 两路contiguous BF16
                                └─ 既有kv_b_proj / K-V pack / attention / LSE merge
```

### 证据与实验

代码范围：`mla_attention.py` builder guard 的新增函数（head L2406附近）、build 的 scale guard与 row map（L2747附近）、DCP loop（L3257附近）；新增 `mla_dcp_context.py` L14–76 为完整 kernel/helper。固定 diff 的 `test_mla_context_chunks.py` 包含 row map、空行/尾行和不合格配置测试；没有在本机执行。

作者 E2E：GB300、Kimi K3、两节点单服务、TP8/DCP8/EP8、FP8 KV、TOKENSPEED_MLA、prefix caching，nightly同镜像加减此diff，ABBA/BAAB、4 paired runs，每段重启服务，并发8，指标为未缓存prefill token/s。40K prompt、76% prefix hit 的作者报告从40003到40484，+1.2%，95% CI [+0.3,+2.1]。130K prompt、99%缓存/每次约1K新token平均 -4.5%，CI [-17.6,+8.6]，噪声大且未达预设目标；8K无缓存 control +0.1%，CI [-0.7,+0.9]。不把这些差异都写成加速。

作者32条长prefix greedy输出在4对实验中相同，GSM8K两臂各2638回答分数0.9723/0.9727。nightly早于另一项K/V pack融合，另做了cherry-pick后的smoke，不是同一组完整E2E。CUDA/驱动具体版本与网络没有完整披露，GPU微基准不可补猜。

E2E用 direct symmetric-memory gather；**没有覆盖 NCCL all-gather fallback 的端到端验证**。half bytes不是half latency，也不能直接换算到TTFT。没有本机GPU复现或可用官方关键图。

### 适用性与局限

Kimi K3有作者配置证据；DeepSeek/GLM需确认是否走该backend和普通FP8 cache，而不能仅因共享MLA就开启。混合模型的draft KV group可仍为BF16，不应统一改所有pool。

和 [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|同轨KV中转]] 可构成不同层次的研究：前者减少collective的bytes，后者改变P→D的网络路径；二者能否叠加必须实际测整条链。对CPU-bound小batch，row-map准备、同步和launch可能抵消网络收益。

### 待验证

- 网络恢复后补取整个固定head的DCP forward与symmetric-memory/NCCL分支，确认completion、stream依赖与buffer重用。
- 在目标cache scale、动态reload、混合draft/target group下测试guard，不让scale变化变成静默误差。
- 量化metadata、local gather、collective、row-gather与attention的时间占比，报告TTFT/P99而非只报bytes。
- 补测NCCL fallback和其他backend，取得完整GPU/网络/软件矩阵后再判断生产适用性。

### 可追溯证据
- [code_verified] back-end opt-in、所有层scale和输入精度共同决定是否原样FP8通信；scale改变时报错。：[证据](https://github.com/vllm-project/vllm/blob/3a14805eaf07632296ea74f927a23a8b43eae0bd/vllm/model_executor/layers/attention/mla_attention.py#L2406)，锚点：archived actual diff: use_fp8_dcp_context, dcp_context_row_indices, DCP chunk loop
- [code_verified] 按row index读取FP8，分别写contiguous BF16 latent/RoPE；空行跳过launch。：[证据](https://github.com/vllm-project/vllm/blob/3a14805eaf07632296ea74f927a23a8b43eae0bd/vllm/v1/attention/ops/mla_dcp_context.py#L14)，锚点：L14-76 full newly added Triton row-gather helper in archived diff
- [author_reported] GB300/KimiK3/TP8DCP8EP8并发8仅混合prefix workload有小幅显著收益；NCCL fallback未覆盖E2E。：[证据](https://github.com/vllm-project/vllm/pull/63935)，锚点：archived description: Validation E2E ABBA/BAAB, workload A/B/C and Not covered

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-816c12c417ee53de68:end -->
