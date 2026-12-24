---
title: sglang
type: moc
---

[[Projects/index|Projects]] · [[Knowledge/index|Knowledge]]

GLM-5.2 FP8，4 台 H100，TP=EP=DP=32，DeepEP low latency。两轮 decode：1K 输入每 rank 32 条，32K 输入每 rank 9 条。上下文和 batch 都变了。

## 相关笔记
- [[Knowledge/Inference/SGLang/profiler/0. how 2 use nsys|0. how 2 use nsys]] · [[CUDA/kernel/7-性能分析与调优|7-性能分析与调优]]

[[Projects/sglang-plugin-FL/index|sglang-plugin-FL]] · [[Projects/sglang-ppu-use/index|sglang-ppu-use]] · [[Knowledge/Inference/index|推理系统]] · [[Knowledge/GPU/index|GPU 编程与性能]] · [[Knowledge/Communication/index|通信与互联]]

<!-- lb:notes -->
## Notes
- [[Projects/sglang/notes/h100-decode4-ep-kernel-optimization|h100-decode4-ep-kernel-optimization]]
<!-- /lb:notes -->
