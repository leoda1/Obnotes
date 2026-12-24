---
title: vllm-plugin-FL
type: moc
---

[[Projects/index|Projects]] · [[Knowledge/index|Knowledge]]

GLM：`o_proj` 后和 MoE 后的通信边界，带 Indexer 的层单独看。DSV4-Flash 这版四处共用 `rs_mhc_ag_kernel`，每步这部分从 340 次 launch 减到 85 次。

## 相关笔记
- [[Projects/vllm-plugin-FL/notes/1-dsa-indexer-spaseAttention|1-dsa-indexer-spaseAttention]] · [[agent/research/inference/kernel计算/DSA索引器的在线筛选与相邻query的KV复用|DSA索引器的在线筛选与相邻query的KV复用]]

[[Projects/sglang-plugin-FL/index|sglang-plugin-FL]] · [[Projects/FlagGems/index|FlagGems]] · [[Knowledge/Inference/index|推理系统]] · [[Knowledge/GPU/index|GPU 编程与性能]]

<!-- lb:notes -->
## Notes
- [[Projects/vllm-plugin-FL/notes/0-glm52-optim-bw1100|0-glm52-optim-bw1100]]
- [[Projects/vllm-plugin-FL/notes/2-dpsk4flash-optim-bw1100|2-dpsk4flash-optim-bw1100]]
<!-- /lb:notes -->
