---
title: FlagGems
type: moc
---

[[Projects/index|Projects]] · [[Knowledge/index|Knowledge]]

## 810E
- 纯 TP：AR 后每卡都做全部行的 add + RMSNorm；换成 RS + AG 后，每卡只算自己那份行。
- mHC prenorm 沿 K 拆 tile，有跨 block 同步。ring 的 1 ICN / 2 ICN 路径和寄存器压力分开看。

## 相关笔记
- [[CUDA/kernel/6-通信Kernel#RS 与逐行算子融合|跨卡分工]] · [[CUDA/kernel/7-性能分析与调优#通信指令与寄存器溢出|寄存器溢出]]

[[Projects/FlagTree-ld/index|FlagTree-ld]] · [[Projects/MegaAttention-v2/index|MegaAttention-v2]] · [[Projects/sglang-ppu-use/index|sglang-ppu-use]] · [[Knowledge/GPU/index|GPU 编程与性能]] · [[Knowledge/Communication/index|通信与互联]]

<!-- lb:notes -->
## Notes
- [[Projects/FlagGems/notes/0-rs-norm-ag-fuse-810e|0-rs-norm-ag-fuse-810e]]
- [[Projects/FlagGems/notes/1-store-bulk-compile|1-store-bulk-compile]]
- [[Projects/FlagGems/notes/2-rs-mhc-prenorm-big-code-review|2-rs-mhc-prenorm-big-code-review]]
<!-- /lb:notes -->
