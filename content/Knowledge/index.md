---
title: Knowledge
type: moc
---

[[Projects/index|Projects]] · [[agent/research/index|Research]]

- [[Knowledge/Training/index|训练]] · Megatron / DModel，1F1B，EP overlap
- [[Knowledge/Inference/index|推理]] · vLLM / SGLang，PD，DSA
- [[Knowledge/Communication/index|通信]] · NCCL / FlagCX，DeepEP，RDMA
- [[Knowledge/GPU/index|GPU]] · CUDA，Triton，访存和同步
- [[Knowledge/Storage/index|存储]] · SSD，KV 分层，GPU 发起 I/O
- [[Knowledge/Engineering/index|C++ 和工具]] · C++ 并发，PyTorch，profiling

## 几条线
- **KV 分片、传输、落盘** · [[Projects/Starbridge/notes/2-cp-layer-split|2-cp-layer-split]] / [[Projects/Starbridge/notes/3-kv-cache-transfer-path|3-kv-cache-transfer-path]] / [[Projects/MFlashKV/notes/0-ssd-tech-report|0-ssd-tech-report]]
- **GEMM / RS / Norm** · [[Projects/MegaAttention-v2/index|MegaAttention-v2]] / [[Projects/FlagGems/index|FlagGems]] / [[Projects/sglang-ppu-use/index|sglang-ppu-use]]
- **MoE：训练和推理** · [[Knowledge/Training/Megatron/transformer-moe/1. MoE EP Overlap|1. MoE EP Overlap]] / [[Knowledge/Training/DModel/prac/1. backward ep overlap design(PASS|1. backward ep overlap design(PASS]] / [[Projects/sglang-ppu-use/notes/3-megamoe & deepep & tp moe|3-megamoe & deepep & tp moe]]
