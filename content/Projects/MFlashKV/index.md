---
title: MFlashKV
type: moc
---

[[Projects/index|Projects]] · [[Knowledge/index|Knowledge]]

## Janus / MFlashKV
- 4 KB 单次读的 latency 和 batch 摊到每个 block 的时间分开记。
- 远端读：SSD → target staging → RDMA Read → 本地 HBM。staging 是 target 分配的 DRAM 或导入的 HBM，不是 SSD 自带缓存。

## 相关笔记
- [[agent/research/inference/调度与系统/分层KV驻留与逐层前瞻预取|分层KV驻留与逐层前瞻预取]] · [[CUDA/kernel/6-通信Kernel#GPU 发起的远端 NVMe 读|GPU 发起的远端 NVMe 读]]

[[Projects/Starbridge/index|Starbridge]] · [[Knowledge/Storage/index|存储与缓存]] · [[Knowledge/Communication/index|通信与互联]] · [[Knowledge/GPU/index|GPU 编程与性能]]

<!-- lb:notes -->
## Notes
- [[Projects/MFlashKV/notes/0-ssd-tech-report|0-ssd-tech-report]]
<!-- /lb:notes -->
