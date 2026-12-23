# DeepSeek-V4.1 prefill的attention context parallel

<!-- fetch-tech:evidence-a42768e00c628287b2:begin -->
## 2026-12-04 · [None][feat] Add attention context parallelism for DeepSeek-V4.1 prefill

来源：[原文](https://github.com/NVIDIA/TensorRT-LLM/pull/23307) | 原始日期：2026-12-03T08:02:12Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-04|2026-12-04]]

### 问题与结论
DeepSeek-V4.1 prefill 提案将长 context chunk 切到 CEP ranks，同时复制 KV，使 attention-DP 下的 rank 负载更均衡。

### 技术实现
纯 host 计划按请求建立连续片段，内部边界按 alignment 对齐；较短块交由当前负载较低的 rank。每个 CP rank 持同一 batch 与字节一致的 cache replica；各层量化并 all-gather 本地 SWA/owner rows，再按各 rank 的 page table scatter。仅 gather 每个请求最后 token 的 logits rows。Disaggregated context 对 generation 仍呈现为 TP。

### 调用逻辑
```text
CEP executor 基于 host batch 构建 AttentionCpPlan
  ├─ 长 context → 对齐切片并轮换 tail owner
  ├─ 短 chunk → least-loaded rank 整块执行
  └─ 每层本地 attention → KV 行量化与 all-gather
       ├─ 各 rank scatter 至本地 cache replica
       └─ owner logits rows → gather → vocab-parallel lm_head
```

### 证据与实验
开放 PR；作者在单节点 B300、闭环 AgentX 多轮 agent trace 上将 CEP2 与 DEP2 同机并行交叉测量，context-only serving，TTFT 包含排队。2 至 32 用户吞吐提升 2.5%–14.6%，48 用户饱和时吞吐 -1.3%，TTFT p99 仍 -20%。数字在最新 rebase 前测得。CPU 计划测试及 B300 kernels 测试通过，另有部分 B200/H100 KV transfer 测试；未给具体网络型号。 [固定版本代码](https://github.com/NVIDIA/TensorRT-LLM/blob/fe6c17dceb8e85cb6d9ec137261d1e3befcf49f9/tensorrt_llm/_torch/attention/attention_cp_plan.py#L1-L239)。原始日期：2026-12-03。

### 适用性与局限
此功能专用于 DeepSeek-V4.1 prefill，作者明确拒绝 attention DP、spec decode、CUDA Graph、torch.compile 等组合。虽对 PD context worker 可用，配置与限制表明不是可直接移植的通用 attention-CP 机制。

### 待验证
固定最新 head 重跑 AgentX 与 DEP2，并测试 CEP4、TP4-to-DP4 传输以及 CUDA Graph 限制。。本次未发现需要附入主题笔记的图表。

### 可追溯证据
- [code_verified] 纯 host 计划按请求建立连续片段，内部边界按 alignment 对齐；较短块交由当前负载较低的 rank。每个 CP rank 持同一 batch 与字节一致的 cache replica；各层量化并 all-gather 本地 SWA/owner rows，再按各 rank 的 page table scatter。仅 gather 每个请求最后 token 的 logits rows。Disaggregated context 对 generation 仍呈现为 TP。：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/fe6c17dceb8e85cb6d9ec137261d1e3befcf49f9/tensorrt_llm/_torch/attention/attention_cp_plan.py#L1-L239)，锚点：tensorrt_llm/_torch/attention/attention_cp_plan.py L1-L239
- [author_reported] 开放 PR；作者在单节点 B300、闭环 AgentX 多轮 agent trace 上将 CEP2 与 DEP2 同机并行交叉测量，context-only serving，TTFT 包含排队。2 至 32 用户吞吐提升 2.5%–14.6%，48 用户饱和时吞吐 -1.3%，TTFT p99 仍 -20%。数字在最新 rebase 前测得。CPU 计划测试及 B300 kernels 测试通过，另有部分 B200/H100 KV transfer 测试；未给具体网络型号。：[证据](https://github.com/NVIDIA/TensorRT-LLM/pull/23307)，锚点：PR 描述与实验表

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-a42768e00c628287b2:end -->
