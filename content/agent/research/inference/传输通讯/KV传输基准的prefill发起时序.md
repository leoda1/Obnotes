# KV传输基准的prefill发起时序

<!-- fetch-tech:evidence-3d0a8cec4a1de115d1:begin -->
## 2026-11-30 · kvbench: Fix batched prefill compute estimation

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2730) | 原始日期：2026-11-22T08:46:19Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-30|2026-11-30]]

### 问题与结论
kvbench 把独立请求的 attention 开销逐条相加，修正批量 prefill 后过晚发起模拟 KV 传输的问题。

### 技术实现
长度为 sᵢ、隐维 H、层数 L 时，attention 项为 4HLΣsᵢ²，MLP 项为 16H²LΣsᵢ。原式将总长度平方后还乘 batch 数，既引入跨请求乘积，也对 MLP 重复计数。两项之和除以单卡 FLOP/s 与 TP 数的乘积。

### 调用逻辑
```text
工作负载生成器
  └─ estimate_compute_time(batch)
       ├─ 按请求累加 attention，按 token 累加 MLP
       └─ 写入 TransferMatrix.compute_time
            └─ 导出 sleep_before_launch_sec，乘以 (1 − prefix hit rate)
```

### 证据与实验
开放 PR，原始日期 2026-11-22。[固定版本源码](https://github.com/ai-dynamo/nixl/blob/905aac5897b57fba0b0cdb1f4bc5fa5145451c08/benchmark/kvbench/test/inference_workload_matgen.py#L349-L380)。新增测试给定长度 2、3，H=4、L=1、TP=1、32 FLOP/s，期望延迟 46.5 秒。这是合成算例。作者报告 49 项 CPU 测试通过，所列测试提交与当前 head 不同。

### 适用性与局限
可用于比较 PD 基准的流量到达时序。它省略 QKV 投影，假定稠密 MLP 和理想 TP 扩展；DeepSeek、Kimi、GLM 的 MoE、MLA 与通信等待均需独立校准。

### 待验证
对照固定 token 总数、不同长度分布的 P 实测时间与 KV 首包时间。 本次证据是代码与表格，无需归档示意图片。

### 可追溯证据
- [code_verified] 长度为 sᵢ、隐维 H、层数 L 时，attention 项为 4HLΣsᵢ²，MLP 项为 16H²LΣsᵢ。原式将总长度平方后还乘 batch 数，既引入跨请求乘积，也对 MLP 重复计数。两项之和除以单卡 FLOP/s 与 TP 数的乘积。：[证据](https://github.com/ai-dynamo/nixl/blob/905aac5897b57fba0b0cdb1f4bc5fa5145451c08/benchmark/kvbench/test/inference_workload_matgen.py#L349-L380)，锚点：benchmark/kvbench/test/inference_workload_matgen.py L349-L380
- [author_reported] 新增测试给定长度 2、3，H=4、L=1、TP=1、32 FLOP/s，期望延迟 46.5 秒。这是合成算例。作者报告 49 项 CPU 测试通过，所列测试提交与当前 head 不同。：[证据](https://github.com/ai-dynamo/nixl/pull/2730)，锚点：PR 说明及测试条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-3d0a8cec4a1de115d1:end -->
