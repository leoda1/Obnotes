---
title: sglang-ppu-use
type: moc
---

[[Projects/index|Projects]] · [[Knowledge/index|Knowledge]]

## 单机 16 卡
- Custom AG 首版 full mesh，输出按 rank 连续排。优化记录里对照 PCCL 和 ICN 路径。
- TP MoE 切每个 expert 的权重，EP 切 expert。RS + Norm + AG 要对齐上一层 MoE 留下的 residual。

## 相关笔记
- [[Knowledge/Inference/SGLang/jit_kernel/1-custom-all-gather|1-custom-all-gather]] · [[Projects/sglang-ppu-use/notes/0-custom-ag-design（PPU 810E，单机 16 卡）|0-custom-ag-design（PPU 810E，单机 16 卡）]] · [[Projects/sglang-ppu-use/notes/1-custom-ag-optim-log|1-custom-ag-optim-log]]

[[Projects/FlagGems/index|FlagGems]] · [[Projects/FlagTree-ld/index|FlagTree-ld]] · [[Projects/sglang-plugin-FL/index|sglang-plugin-FL]] · [[Knowledge/Inference/index|推理系统]] · [[Knowledge/Communication/index|通信与互联]] · [[Knowledge/GPU/index|GPU 编程与性能]]

<!-- lb:notes -->
## Notes
- [[Projects/sglang-ppu-use/notes/2-rs-norm-ag-fuse|2-rs-norm-ag-fuse]]
- [[Projects/sglang-ppu-use/notes/3-megamoe & deepep & tp moe|3-megamoe & deepep & tp moe]]
<!-- /lb:notes -->
