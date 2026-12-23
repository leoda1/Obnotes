# HeteroLLM的细粒度异构推理部署抽象

<!-- fetch-tech:evidence-dd0bd166353c9c8c5b:begin -->
## 2026-12-16 · HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference

来源：[原文](https://arxiv.org/abs/2612.15731) | 原始日期：2026-12-09T19:44:45Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-12-16|2026-12-16]]

## HeteroLLM 的细粒度异构推理部署抽象

### 问题与结论

arXiv:2612.15731v1，2026-12-09。论文把 PD 分离进一步推广为细粒度 operator/sub-computation disaggregation：agent workload 的 sparse attention、RAG、recurrent block 等部分具有不同计算/内存特征，手写 GPU-FPGA/异构 ASIC 部署成本高。

### 技术实现

MPP（Memory Processing Pipeline）提供 Python 风格开发抽象；modeling/profiling-guided explorer 搜索计算到设备的映射；unified runtime 在异构设备间动态调度。论文的核心收益是把内存处理、计算阶段和设备传输组合成可搜索的 pipeline，适用层级从 PCIe GPU+FPGA，到 Ethernet GPU+FPGA，再到 Trainium dense/GPSIMD engine。它不是现成 Mooncake/NIXL KV protocol，而是可借鉴的调度/映射层。

### 调用逻辑

```text
HeteroLLM pipeline
  ├─ workload/sub-computation profiler
  ├─ mapping explorer → device / memory pipeline candidates
  ├─ MPP program → heterogeneous runtime
  │    ├─ GPU/FPGA or ASIC stage executes
  │    ├─ interconnect transfers intermediate state
  │    └─ scheduler overlaps next stage
  └─ serving output / energy accounting
```

### 证据与实验

已读取 arXiv HTML 全文文本与摘要，论文给出：相对手写部署 3.5–63× 更少代码；PCIe GPU-FPGA 最多 1.66× speedup、1.17–2.70× energy reduction；AWS G6E+F2 Ethernet 最多 2.5×；Trainium 最多 1.14×。这些是论文报告，硬件分别为 AMD MI210+Alveo U55C、AWS G6E/F2 与 Trainium，不是本机或 NVIDIA 集群复现。当前状态为 preprint，论文全文尚未逐表核对，未下载有用图。

### 适用性与局限

可为 PD 调度系统提供更细的 operator-level 映射视角，尤其是把 prefill/decode 内部的 attention、KV load、RAG 或 recurrent block 分开考察。不能直接推导 DeepSeek/Kimi/GLM 或 MiniMax H3 的收益；实验平台与 Mooncake/NIXL 不同。

### 待验证

下载并核对论文实验表、模型 workload、网络带宽和 batch；用 NVIDIA GPU+RDMA 的真实 profile 对比单纯 PD、EPD 和 operator disaggregation。

### 可追溯证据
- [author_reported] 论文报告代码量与 GPU-FPGA、AWS、Trainium 结果：[证据](https://arxiv.org/abs/2612.15731)，锚点：Abstract; Sections on three integration levels

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-dd0bd166353c9c8c5b:end -->
