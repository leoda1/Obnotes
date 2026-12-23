# TENT散布式KV的RDMA批提交热路径

<!-- fetch-tech:evidence-27e51726d2994b6c95:begin -->
## 2026-12-04 · [TENT] Optimize RDMA batch submit and worker routing hot paths

来源：[原文](https://github.com/kvcache-ai/Mooncake/pull/5992) | 原始日期：2026-12-01T04:20:53Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-04|2026-12-04]]

### 问题与结论
Mooncake TENT 提案为散布式 KV 批量传输缓存路由并减少逐请求查询和容器分配；64–512 个小块写入时，作者报告提交 CPU 时间下降约三分之二。

### 技术实现
根据已注册 BufferDesc.location 缓存 memory type；批次中复用 segment 与最近命中的 BufferDesc；均匀 GPU pool 缓存路由。将 Request 排序索引替代复制 Request，去除 commitPreparedSubmit 中多组 map，缓存完成计数，跳过空 inflight set 的逐轮超时扫描。transfer_sync_arrays 成功时 waitTransfer 不取逐项状态数组，直接填 COMPLETED；失败才回查状态。

### 调用逻辑
```text
SGLang Mooncake connector
  └─ submitTransfer / transfer_sync_arrays
       ├─ planTransport：复用 segment、buffer、route hints
       ├─ prepare / commit：批量构造 RDMA slices 并发布
       └─ worker CQ poll → completion cache
            └─ waitTransfer 成功 → 批量标记完成
                 └─ 失败时逐项查询状态并 settle
```

### 证据与实验
开放 PR，64–256 个 16/32/64 KiB 块；2×8 NVIDIA H20、ConnectX-7 400 Gb/s RoCEv2。submit p50 下降 64.4%–67.3%；跨节点 transfer_sync_arrays p50 为约 107–360 µs，effective BW 11.5–34.3 GB/s。作者另报 SGLang Qwen3 PD 测试，但不作为本任务模型证据。PR 声称 P/D 的 64–512 小块场景，数据面测试为 H20。 [固定版本代码](https://github.com/kvcache-ai/Mooncake/blob/cb23c122918e7b83e58711f7e0c6097e4f10c07a/mooncake-transfer-engine/tent/src/python/pybind.cpp#L862-L921)。原始日期：2026-12-01。

### 适用性与局限
固定 head 仍开放。CPU 提交开销优化较可能迁移至目标模型的 P/D KV 传输，但网络、GPU代际及 block大小不匹配时端到端收益未证实。勿把 Qwen serving 数字外推至目标模型。

### 待验证
检查 completion cache 与 handle 生命周期的并发正确性；在 H100/B200 与 DeepSeek/Kimi/GLM 的真实 KV block 分布上重跑。。本次未发现需要附入主题笔记的图表。

### 可追溯证据
- [code_verified] 根据已注册 BufferDesc.location 缓存 memory type；批次中复用 segment 与最近命中的 BufferDesc；均匀 GPU pool 缓存路由。将 Request 排序索引替代复制 Request，去除 commitPreparedSubmit 中多组 map，缓存完成计数，跳过空 inflight set 的逐轮超时扫描。transfer_sync_arrays 成功时 waitTransfer 不取逐项状态数组，直接填 COMPLETED；失败才回查状态。：[证据](https://github.com/kvcache-ai/Mooncake/blob/cb23c122918e7b83e58711f7e0c6097e4f10c07a/mooncake-transfer-engine/tent/src/python/pybind.cpp#L862-L921)，锚点：mooncake-transfer-engine/tent/src/python/pybind.cpp L862-L921
- [author_reported] 开放 PR，64–256 个 16/32/64 KiB 块；2×8 NVIDIA H20、ConnectX-7 400 Gb/s RoCEv2。submit p50 下降 64.4%–67.3%；跨节点 transfer_sync_arrays p50 为约 107–360 µs，effective BW 11.5–34.3 GB/s。作者另报 SGLang Qwen3 PD 测试，但不作为本任务模型证据。PR 声称 P/D 的 64–512 小块场景，数据面测试为 H20。：[证据](https://github.com/kvcache-ai/Mooncake/pull/5992)，锚点：PR 描述与实验表

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-27e51726d2994b6c95:end -->
