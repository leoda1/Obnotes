# EP combine的输出缓冲区与完成事件

<!-- fetch-tech:evidence-3d433574a7e9101583:begin -->
## 2026-12-07 · Support Direct Write to caller-provided combine output

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2828) | 原始日期：2026-12-03T13:48:57Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-07|2026-12-07]]

### 问题与结论
NIXL EP 提议直接把 combine 的 BF16 归约结果写进调用者提供的目标张量，省去另一次结果复制。

### 技术实现
out 必须与输入同设备、连续、非负视图、16 字节对齐，形状为合并后 token 数乘隐藏维。指定 out 时 epilogue 直接取得其数据指针；未指定则创建输出。combined_x 与其他张量一起交给流控制逻辑，异步调用返回结果和完成事件。

### 调用逻辑
```text
ElasticBuffer.combine(out)
  └─ buffer::combine → 验证目标与形状
       ├─ 选择 out 或新存储
       └─ stream_control_before_epilogue → launch_combine_reduce_epilogue
            └─ stream_control_epilogue → 输出与 event
```

### 证据与实验
12 月 3 日提出。差异中新增 direct BF16 的 2→4 rank 扩容测试配置，并覆盖图模式输出；未给 GPU 型号、耗时或端到端吞吐。 [固定版本代码](https://github.com/ai-dynamo/nixl/blob/55360ff01031edf4ebb15c6fa79b228321b05735/runtime/ep/csrc/elastic/buffer.cpp#L924-L1038)

### 适用性与局限
适用于已有输出缓冲的 MoE 调用者。省去的复制取决于上层先前是否需要搬运。跨流读取仍需遵循 event 的完成边界。

### 待验证
验证调用方持有输出直到消费结束，对照分配次数及同形状 combine 延迟。 原始证据以代码或表格呈现，无关键原图。

### 可追溯证据
- [code_verified] out 必须与输入同设备、连续、非负视图、16 字节对齐，形状为合并后 token 数乘隐藏维。指定 out 时 epilogue 直接取得其数据指针；未指定则创建输出。combined_x 与其他张量一起交给流控制逻辑，异步调用返回结果和完成事件。：[证据](https://github.com/ai-dynamo/nixl/blob/55360ff01031edf4ebb15c6fa79b228321b05735/runtime/ep/csrc/elastic/buffer.cpp#L924-L1038)，锚点：runtime/ep/csrc/elastic/buffer.cpp L924-L1038
- [author_reported] 12 月 3 日提出。差异中新增 direct BF16 的 2→4 rank 扩容测试配置，并覆盖图模式输出；未给 GPU 型号、耗时或端到端吞吐。：[证据](https://github.com/ai-dynamo/nixl/pull/2828)，锚点：PR 正文与测试变更

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-3d433574a7e9101583:end -->
