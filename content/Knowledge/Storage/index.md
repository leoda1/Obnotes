---
title: Storage
type: moc
---

[[Knowledge/index|Knowledge]] · [[Projects/index|Projects]]

单个 4 KB 请求的延迟 ≠ 一批请求的总耗时 / block 数。记录 batch、并发度、local / remote 和 staging 的位置。

## KV 分层 / NVMe
- [[agent/research/inference/调度与系统/分层KV驻留与逐层前瞻预取|分层KV驻留与逐层前瞻预取]]
- [[Projects/MFlashKV/notes/0-ssd-tech-report|0-ssd-tech-report]]
- [[CUDA/kernel/6-通信Kernel#GPU 发起的远端 NVMe 读|远端 staging 与回读]]

## CUDA Graph
- [[CUDA/kernel/6-通信Kernel#CUDA Graph 与设备端动态请求|动态请求与容量限制]]
- [[Projects/MFlashKV/index|MFlashKV]]

## 缺页和传输回退
- [[Projects/Starbridge/index|Starbridge]]
- [[Projects/Starbridge/notes/1-1016 Bridge Fallback 与 KV OOM 排查|1-1016 Bridge Fallback 与 KV OOM 排查]]
- [[agent/research/inference/调度与系统/PD的KV传输失败分类与有界请求迁移|PD的KV传输失败分类与有界请求迁移]]
