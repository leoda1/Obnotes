---
title: Starbridge
type: moc
---

[[Projects/index|Projects]] · [[Knowledge/index|Knowledge]]

## PD 传 KV
- CP 原来发 `1/CP tokens × 全部层`，LayerSplit 改发 `全部 tokens × 1/CP 层`。TP 布局相同时，传输量没变，变的是 prefill 长期保留的 KV。
- `transfer_worker`：空页跳过主 KV；MLA 或两端 attention TP 相同时才判断 HiSparse。普通 MHA/GQA 跨 TP，先看 staging，容量不够再切 head。
- 10.16 那次 OOM：`used=0`，入队、relay 提交和完成字节都是 0。那轮没走 Bridge。
- SHM：`cuMemCreate` 分配共享区，UDS 传 fd。HiSparse 下主 KV 的目的端变成 host pinned memory。

## 相关笔记
- [[Projects/Starbridge/notes/design/Starbridge(kv cache transfer plan of pp and cp)|PP/CP 目标与时间线]] · [[Projects/Starbridge/notes/design/1. kv cache transfer plan of pp and cp|发送侧与接收侧方案]] · [[Projects/Starbridge/notes/design/1.3 pxn transfer engine test and optim|PXN 测试与优化]]
- [[Projects/Starbridge/notes/design/0. mooncake-connector|Mooncake 接口]] · [[Projects/Starbridge/notes/design/1.2 code structure|代码结构]] · [[Projects/Starbridge/notes/design/1.1. dev record|开发记录]]
- [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|同轨KV迁移与proxy GPU中转]] · [[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|KV传输描述符批量与完成轮询]]

[[Projects/MFlashKV/index|MFlashKV]] · [[Projects/FlagCX/index|FlagCX]] · [[Knowledge/Inference/index|推理系统]] · [[Knowledge/Communication/index|通信与互联]]

<!-- lb:notes -->
## Notes
- [[Projects/Starbridge/notes/0-Starbridge Profiling & Metrics|0-Starbridge Profiling & Metrics]]
- [[Projects/Starbridge/notes/1-1016 Bridge Fallback 与 KV OOM 排查|1-1016 Bridge Fallback 与 KV OOM 排查]]
- [[Projects/Starbridge/notes/2-cp-layer-split|2-cp-layer-split]]
- [[Projects/Starbridge/notes/3-kv-cache-transfer-path|3-kv-cache-transfer-path]]
- [[Projects/Starbridge/notes/4-shm-upgrade|4-shm-upgrade]]
- [[Projects/Starbridge/notes/5-hisparse-support|5-hisparse-support]]
<!-- /lb:notes -->
