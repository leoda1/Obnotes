# 分块prefill的KV页准入预算

<!-- fetch-tech:evidence-27777ef367e8754e62:begin -->
## 2026-11-30 · [Fix] scheduler: keep chunked prefill within allocatable KV under memory pressure

来源：[原文](https://github.com/sgl-project/sglang/pull/46643) | 原始日期：2026-10-26T19:57:53Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-30|2026-11-30]]

### 问题与结论
Kimi-K3 的 chunked prefill 在续块前同时检查 token 预算和可分配 KV 页，余量不足就推迟该块。

### 技术实现
从可用与可回收 KV 中扣除 current_offset 和分配器额外索取的一页，向下取整到页大小，再与 chunk_limit 和剩余 token 预算取最小值。CP 补齐只调整 token 预算分支；非正结果返回 None。

### 调用逻辑
```text
调度器重新尝试 prefill 准入
  └─ 续块预算 available_chunk_tokens
       ├─ remaining_total → 必要时按 CP 填充换算
       ├─ 可用及可驱逐 KV → 扣预留 → 按页取整
       └─ 三者取最小值 → 可继续的 token 数或推迟
```

### 证据与实验
开放 PR，原始日期 2026-10-26。[固定版本源码](https://github.com/sgl-project/sglang/blob/8cfd9968e07b4d978f1edf8138f1db345756ff91/python/sglang/srt/mem_cache/prefill_budget.py#L259-L268)。作者在 MI355X、TP8、Kimi-K3 混合 KDA/MLA 的生产构建上施加 48 并发、12 槽、40 分钟压力；901 个已完成请求均返回 200。该构建含多项修复，不能单独归因给页预算。

### 适用性与局限
调度层的页预算可供 NVIDIA 后端核对；aiter 的超容量回退是 ROCm 专用路径。未取得 NVIDIA 或独立 PD 部署的吞吐与尾延迟。

### 待验证
复查满页边界与回收失败时的行为，分别记录等待时长、decode 尾延迟和 KV 分配失败。 本次证据是代码与表格，无需归档示意图片。

### 可追溯证据
- [code_verified] 从可用与可回收 KV 中扣除 current_offset 和分配器额外索取的一页，向下取整到页大小，再与 chunk_limit 和剩余 token 预算取最小值。CP 补齐只调整 token 预算分支；非正结果返回 None。：[证据](https://github.com/sgl-project/sglang/blob/8cfd9968e07b4d978f1edf8138f1db345756ff91/python/sglang/srt/mem_cache/prefill_budget.py#L259-L268)，锚点：python/sglang/srt/mem_cache/prefill_budget.py L259-L268
- [author_reported] 作者在 MI355X、TP8、Kimi-K3 混合 KDA/MLA 的生产构建上施加 48 并发、12 槽、40 分钟压力；901 个已完成请求均返回 200。该构建含多项修复，不能单独归因给页预算。：[证据](https://github.com/sgl-project/sglang/pull/46643)，锚点：PR 说明及测试条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-27777ef367e8754e62:end -->
