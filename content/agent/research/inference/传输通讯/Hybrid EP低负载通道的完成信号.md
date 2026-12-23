# Hybrid EP低负载通道的完成信号

<!-- fetch-tech:evidence-fa12390f7680fdcaf4:begin -->
## 2026-12-09 · [Draft] Hybrid EP: skip finish signals for empty channels (dispatch) and non-peers (combine)

来源：[原文](https://github.com/deepseek-ai/DeepEP/pull/837) | 原始日期：2026-11-24T00:27:01Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-09|2026-12-09]]

### 问题与结论
11 月 24 日 DeepEP 草案把完成通知限制在活跃通道及实际参与 combine 的对端；Kimi-K3 形状的小 token 批次受益最大。

### 技术实现
起始跨节点 barrier 后，每个 rank 一次通告本轮 num_tokens。channel_idx ≥ num_tokens 的通道无须发送 finish，接收 warp 据此跳过对应等待。dispatch 将发送对端掩码写入元数据末行第二字段，combine 用它限定等待集合。

### 调用逻辑
```text
dispatch 起始 barrier
  ├─ 通告每个 rank 的 num_tokens → 活跃通道发送 token 和 finish
  └─ forward warp 读计数 → 跳过空通道 → 保存对端掩码
combine
  └─ 仅向返还过 token 的对端发完成通知，按 dispatch 掩码等待
```

### 证据与实验
作者用 8 节点×8 B200、每 GPU 400 Gb/s RoCE、BF16、Kimi-K3 形状测最慢 rank 的 dispatch+combine。v2.5 叠加 #794，三轮随机顺序、每轮三样本。每 rank 一个 token 时，64 SM 从 413 到 213 µs，调为 16 SM 后从 237 到 215 µs；4096 token、64 SM 时反从 11365 到 11421 µs。 [固定版本源码](https://github.com/deepseek-ai/DeepEP/blob/ea07d421c435c73056660d4d1707b08915e4db23/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L397-L532)

### 适用性与局限
这是通信微基准与概念验证，未测服务端到端 TPOT。迁移到 GLM 或 DeepSeek 取决于实际路由稀疏度、SM 配额和节点拓扑。 此次复核使用 2026-11-25 UTC 保存的 diff；PR 状态以该快照为准。

### 待验证
用目标 decode 批次的路由分布对照手调 SM 基线，并验证 graph replay 中各轮信号复位。 归档证据没有可下载的关键图，实验条件见原 PR 表格或正文。

### 可追溯证据
- [code_verified] 起始跨节点 barrier 后，每个 rank 一次通告本轮 num_tokens。channel_idx ≥ num_tokens 的通道无须发送 finish，接收 warp 据此跳过对应等待。dispatch 将发送对端掩码写入元数据末行第二字段，combine 用它限定等待集合。：[证据](https://github.com/deepseek-ai/DeepEP/blob/ea07d421c435c73056660d4d1707b08915e4db23/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L397-L532)，锚点：deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh L397-L532
- [author_reported] 作者用 8 节点×8 B200、每 GPU 400 Gb/s RoCE、BF16、Kimi-K3 形状测最慢 rank 的 dispatch+combine。v2.5 叠加 #794，三轮随机顺序、每轮三样本。每 rank 一个 token 时，64 SM 从 413 到 213 µs，调为 16 SM 后从 237 到 215 µs；4096 token、64 SM 时反从 11365 到 11421 µs。：[证据](https://github.com/deepseek-ai/DeepEP/pull/837)，锚点：归档 PR 说明和实验条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-fa12390f7680fdcaf4:end -->
