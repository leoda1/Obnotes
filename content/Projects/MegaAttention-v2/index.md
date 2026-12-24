---
title: MegaAttention-v2
type: moc
---

[[Projects/index|Projects]] · [[Knowledge/index|Knowledge]]

GEMM 按 K 切，每卡出 `[M,N]` 部分和。RS 按 M 分 owner，最后每卡拿到约 `[M/P,N]`。优化点在 epilogue 直接写 owner 的槽，后面还是得做 reduce。

## 相关笔记
- [[CUDA/kernel/3-TensorCore与MMA#片段布局|片段布局]] · [[CUDA/kernel/6-通信Kernel#GEMM epilogue 直接发送部分和|写回时直接发送]]

[[Projects/FlagGems/index|FlagGems]] · [[Projects/sglang-ppu-use/index|sglang-ppu-use]] · [[Knowledge/GPU/index|GPU 编程与性能]] · [[Knowledge/Communication/index|通信与互联]]

<!-- lb:notes -->
## Notes
- [[Projects/MegaAttention-v2/notes/0-fuse-gemm-rs|0-fuse-gemm-rs]]
- [[Projects/MegaAttention-v2/notes/1-ppu-gemm-rs-implementation|1-ppu-gemm-rs-implementation]]
<!-- /lb:notes -->
