# MiniMax-M3.1异构TP的Mooncake PD KV切片

<!-- fetch-tech:evidence-4678c9963e107222ef:begin -->
## 2026-12-16 · [AMD] minimax: PD with a pipeline-parallel prefill and a different decode attention TP (Mooncake)

来源：[原文](https://github.com/sgl-project/sglang/pull/58425) | 原始日期：2026-12-15T10:46:32Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-16|2026-12-16]]

## MiniMax-M3.1 异构 TP 的 Mooncake PD KV 切片

### 问题与结论

SGLang #58425（2026-12-15，open，head `eb99564d0c38f240d4e1f26b90536f8ddc06f859`）解决 MiniMax-M3.1 的 PP4×TP1 prefill 到 TP4 decode 不能启动的问题。原因有三层：dense KV 跨 attention TP 没有切片路径，FP8 pool 没有 staging slot，PP stage 只登记本地存在的 state 导致对端列表顺序不一致。PR 让 Mooncake 后端显式支持这些状态，NIXL 等后端仍拒绝异构 TP。

### 技术实现

MooncakeKVManager 设置 `supports_minimax_heterogeneous_tp=True`。`send_kvcache_slice` 接收可选的 source/destination keys、layer IDs 和 item lengths，因此 dense-layer token-major、head-sharded KV 可以复用主 KV 的 head slicing。没有相关层的 PP stage 返回 0。`build_staging_slot_metadata` 为 FP8 sparse pool 生成带全局层 ID 的 staging slots，同时检查 DSpark draft 的 geometry。握手阶段按整模型注册 index-K 和 dense-KV 的 state wire，避免 PP stage 缺失某类层时错配。index-K 仍按目标 decode rank 的复制语义选择发送者。

### 调用逻辑

```text
Mooncake PD bootstrap
  ├─ PP prefill stage 生成 state wire（含空 state）
  ├─ decode 校验 attention TP 不同
  │    └─ Mooncake capability=True → 继续握手；NIXL → 拒绝
  ├─ 建立 staging slot metadata → 按 global layer id 配对
  └─ send_kvcache_slice / page-row slice
       ├─ 计算 head slice 与 token/page offsets
       ├─ TransferEngine 逐 slot 提交写入
       └─ decode completion → 释放 staging / 进入 decode
```

### 证据与实验

作者报告测试：8×MI355X，ROCm 7.2.4 镜像，MiniMaxAI/MiniMax-M3.1-Flash revision `ce7f4df`；prefill TP1 PP4 在 GPU4-7，decode TP4 在 GPU0-3，单机 HIP IPC Mooncake。FP8 staging 的 21,993-token lookup 冷缓存正确；带 staging 的旧对照为 4.86 s，无 staging 为 28.2 s（最新 rebase 前）。GSM8K FP8 98.0/50题，NVFP4+DSpark 95.60/1319题。CI base/extra skipped；改动未在 NVIDIA 上测量，也未给端到端 TPOT/带宽分解。实际 diff 与测试文件已读。

### 适用性与局限

直接命中 MiniMax-M3.1 的 PD、PP、异构 TP 和 Mooncake 路径，但公开硬件是 AMD MI355X，不能代替 NVIDIA 证据。dense KV 采用 token-major/head-sharded 的判断需要和目标版本内存池确认。PR open；H3 是不同的视频模型，不能从该结果推导。

### 待验证

在 NVIDIA H100/B200/GB300 上重做 TP1→TP4、TP4→TP1 和 PP stage 空 state 测试；记录每层 KV bytes、每 token 小写入数量、staging HBM、TTFT/TPOT。补测 NIXL、不同 page size、draft geometry 和传输中断。

### 可追溯证据
- [code_verified] 跨 TP dense KV、FP8 staging 和 PP state wire 的实际实现：[证据](https://github.com/sgl-project/sglang/blob/eb99564d0c38f240d4e1f26b90536f8ddc06f859/python/sglang/srt/disaggregation/mooncake/conn.py)，锚点：supports_minimax_heterogeneous_tp、send_kvcache_slice 与 state pairing diff
- [author_reported] MI355X 8 卡、21,993-token lookup、staging 4.86 s 与无 staging 28.2 s：[证据](https://github.com/sgl-project/sglang/pull/58425)，锚点：Accuracy Tests / Speed Tests

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-4678c9963e107222ef:end -->
