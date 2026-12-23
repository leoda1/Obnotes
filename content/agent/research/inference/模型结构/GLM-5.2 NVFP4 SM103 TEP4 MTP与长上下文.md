# GLM-5.2 NVFP4 SM103 TEP4 MTP与长上下文

<!-- fetch-tech:evidence-e3b757fb151b553e3d:begin -->
## 2026-11-06 · [None][perf] modeling_v2 GLM-5.2 NVFP4 sm_103 tep4: faster prefill and decode, MTP3 / MTP5, long-context decode

来源：[原文](https://github.com/NVIDIA/TensorRT-LLM/pull/21695) | 原始日期：2026-11-05T06:37:49Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-06|2026-11-06]]

### 问题与结论

TensorRT-LLM PR #21695 为 `GLM-5.2-NVFP4` 增加 NVIDIA SM103、TP4/EP4 的完整 ModelingV2 目标，覆盖 context prefill、MTP1/3/5 decode、长上下文 sparse MLA、NVFP4/MXF8 路径和 TP4 通信。它不是一个单 kernel 微调，而是把 attention、MoE、量化、CUDA Graph、MTP 和 all-reduce 组合成目标专用 step program。

最有价值的变化是三类：context 步骤把 BF16 中间结果直接变成 MXF8 operand，减少写回和单独量化；MTP3/5 用 union sparse MLA 让同一序列的连续 query rows 共享 KV gather；长上下文 decode 用 index share、padding-width cells 和可选 GVR top-k 降低重复索引工作。作者在 4x B300/GB300 报告了明显收益，但当前 PR 是 open，且部分收益依赖主干状态和目标专用配置，不能外推成 DeepSeek/Kimi 通用收益。

### 技术实现

#### Context 的 MXF8 融合

`mlp_prefill_swiglu_mxf8.py` 直接读取 BF16 `[R, 2W]` 的 gate/up，按 served SwiGLU 计算后在同一 kernel 内执行 E4M3 + E8M0 block scale。`W` 必须是 128 的倍数；每个 256-thread CTA 覆盖 `16 * passes` 行和 128 列。`fast=False` 使用精确 `exp`/除法，`fast=True` 使用 dense MLP 的 `exp2/rcp` 近似路径，随后先舍入 BF16，再复用 activation quant 的 scale 规则。这样下游 MXF8 down projection 不再读取 BF16 SwiGLU 再启动独立 quant kernel。

#### Sparse MLA 与 MTP union

GLM-5.2 的 query/KV 几何是 576 = 512 latent + 64 RoPE，top-k 为 2048。MTP3/5 的连续 query rows 往往选择相近位置。`self_attn_fmha_sparse_mla_union_h16_qk576_v512_topk2048_fp8_bf16.py` 在 CTA 内建立 union mask：同一 KV 位置的 bit 表示它被哪一行选中；union tile 只 gather 一次，然后每行用自己的 bit mask 做 online softmax。超过 `MASK_CAP` 时退回逐行列表，因此 union 不是无条件成立。

Union 的 partial CTAs 通过 DSMEM 合并；correction warp 按 32 columns 分块保持寄存器压力。作者报告 B300 上 MTP5、32 sequences、3-row group、2 chunks 时 CTA 28.5 -> 24.6 us；MTP3、32 sequences、4-row group、4 chunks 时 27.2 -> 18.9 us，per-thread sums 为 17.8 us。这些是 CTA phase stamps，不是端到端 serving 数字。

#### Wide decode 的 V 复用与同步

`self_attn_fmha_sparse_mla_wide_h16_qk576_v512_topk2048_fp8_bf16.py` 让 PV 直接读取 QK 已 gather 的 K latent slots，去掉第二次 V gather；两个五-slot set 交替，使下一 tile 的 gather 与当前 tile 的 PV 重叠。它只服务 H16 wide route，输出对同 specialization 声称 bitwise identical。prefill sparse MLA 同时把 K/V ring 从 8 slots 增到 9 slots，把 epilogue staging 改为每次一个 token，并在 producer tail 等待最后的 mbarrier parity；退出前增加 tcgen05 fence，避免下一 CTA 复用 SMEM/TMEM 时序。

#### MTP / 长上下文 / 通信

PR 还加入 MTP3/5 的 wide decode、one-launch draft-loop bookkeeping、index share、GVR top-k 和 TP4 Lamport all-gather/all-reduce。`dense_topk_on_device` 是默认 false 的共享 metadata 字段，只有该 target opt-in，以绕开 host dense-topk table 构建。GVR 只在 `enable_heuristic_topk` 且 `max_seq_len > 16384` 时启用，可能在第 2048 个分数 tie 时改变集合。

### 调用逻辑

```text
ModelingV2 GLM-5.2 target admission
  └─ context / decode step planner
       ├─ context: MXF8 projection + fused SwiGLU quant
       │    └─ BF16 gate/up -> SwiGLU -> E4M3 + E8M0 scales -> MXF8 down GEMM
       ├─ sparse MLA
       │    ├─ indexer top-k / optional GVR or index share
       │    ├─ MTP3/5: union rows -> one KV gather + per-row bit mask
       │    └─ wide route: K gather -> shared V from K slots -> split reducer
       ├─ MTP draft loop
       │    └─ accepted rows -> next draft rows -> CUDA graph / fallback cells
       └─ TP4 communication
            └─ Lamport all-gather/all-reduce -> stream/event fence -> next step
```

这是固定代码 diff 中的调用/数据流摘要；具体 executor admission 和模型外部调度仍由 TensorRT-LLM 主干提供。

### 证据与实验

- 代码：open PR [#21695](https://github.com/NVIDIA/TensorRT-LLM/pull/21695)，固定 head `483b5acd2b886dde8c49c5cfd675d18d89da336b`；关键文件包括 `mlp_prefill_swiglu_mxf8.py`、`self_attn_fmha_sparse_mla_union_h16_qk576_v512_topk2048_fp8_bf16.py`、`self_attn_fmha_sparse_mla_wide_h16_qk576_v512_topk2048_fp8_bf16.py`、`tp4_allgather_lamport.py` 和对应测试。
- 作者报告：4x B300/GB300，realtext ISL 1k / OSL 8k / concurrency 32；MTP1 decode 18.02 vs 25.33 ms，prefill 128 vs 274 ms；MTP3 decode 22.04 vs 32.21 ms，prefill 134 vs 271 ms；MTP5 decode 25.63 vs 40.72 ms，prefill 130 vs 293 ms。作者称 acceptance 分别约 2.00、3.97、5.89；不是本机复现。
- 长上下文作者报告：disaggregated GB300，CTX DEP4 + GEN TEP4，MTP5，batch 2，ISL 160k，decode step 12.30 ms；聚合 4x B300、GVR、KV160k 为 12.69/12.85 ms 两次。GVR 可能改变 tie 集合，不能当无损优化。
- 测试：目标目录 attention 480 passed/1 skipped、gemm 346、moe 277 等；作者报告完整 l0 modeling_v2 三次运行 5342 passed/377 skipped，两个 env_scope failure 在 main 也存在。无法在当前 Mac GPU 复现。

### 适用性与局限

适用性已由 PR 明确绑定到 GLM-5.2-NVFP4、SM103、TP4/EP4、4x B300/GB300 和 TensorRT-LLM ModelingV2。它对 GLM-5.3 或 DeepSeek/Kimi 只能作为 kernel/data-layout 设计参考；576/512+64 sparse MLA 的共享 gather 可能可迁移，但 target-specific routing、MTP、专家 replica 和 NVFP4 weight layout 不能直接套用。对 PD 分离，报告有 CTX DEP4 + GEN TEP4 的 long-context 条件，但没有把每个 kernel 的收益分解为 P 与 D 的独立贡献。

重要负面证据：作者明确指出当前 main context step 仍 host-bound；MTP5 超过 42 sequences/256 rows 会 fallback；GVR 短 KV 在长 `max_seq_len` engine 上有固定 launcher 成本；部分 dynamic tile、two-shot all-reduce 的 bitwise 结论未验证。不同 batch 的 expert replica 可能改变 BF16 all-reduce 归约顺序。

### 待验证

- 读取固定 head 的 target runner/step program glue，逐项确认 P/D worker 的 kernel route、TP4 communicator 和 event fence 的实际先后。
- 在同一 B300/GB300 上比较 MTP1/3/5 的 union、wide、per-row 三条路径，分别记录 gather bytes、SMEM occupancy、split reducer 时间和端到端 TPOT。
- 对 DeepSeek-V3.2/GLM-5.3 的 DSA 形状核对 query row grouping、top-k prefix 规则和 KV layout，验证 union mask 不改变语义。
- 对 GVR ties、MTP5 fallback、expert replica 的 BF16 归约顺序补充 bitwise/质量测试。

### 可追溯证据
- [code_verified] Context BF16 gate/up 在同一 kernel 中完成 SwiGLU、BF16 rounding 和 E4M3/E8M0 MXF8 quant，减少中间写回。：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/483b5acd2b886dde8c49c5cfd675d18d89da336b/tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/mlp_prefill_swiglu_mxf8.py)，锚点：glm52_prefill_swiglu_mxf8_kernel / swiglu_mxf8
- [code_verified] MTP query rows construct a union mask, gather shared KV rows once, then apply per-row bit masks and split DSMEM reduction.：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/483b5acd2b886dde8c49c5cfd675d18d89da336b/tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/attention/self_attn_fmha_sparse_mla_union_h16_qk576_v512_topk2048_fp8_bf16.py)，锚点：union sparse MLA module docstring and _fmha_union_kernel
- [code_verified] Sparse MLA prefill trades epilogue staging for a ninth K/V ring slot and waits producer mbarriers/fences before CTA reuse and TMEM deallocation.：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/483b5acd2b886dde8c49c5cfd675d18d89da336b/tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/attention/self_attn_fmha_sparse_mla_prefill_h16_qk576_v512_topk2048_fp8_bf16.py)，锚点：ST_KV_DC=9, producer tails, tcgen05 fences
- [author_reported] Author reports 4x B300/GB300 results for MTP1/3/5 and long-context decode; the Mac did not reproduce these GPU measurements.：[证据](https://github.com/NVIDIA/TensorRT-LLM/pull/21695)，锚点：Results, Numerics and behaviour reviewers should know, Tests

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-e3b757fb151b553e3d:end -->
