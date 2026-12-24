---
title: Training
type: moc
---

[[Knowledge/index|Knowledge]] · [[Projects/index|Projects]]

Megatron 的 1F1B 拆 forward / backward；DModel 当时做的是 Wgrad 和 dispatch backward 的 All-to-All 重叠。TBO 是另一轮改动。

## DModel / torchtitan
- [[Knowledge/Training/DModel/DModel Training optimization|DModel 优化任务清单]]
- [[Knowledge/Training/DModel/learn/0. goin|DModel 与 torchtitan 的 All-to-All 调用]]

## Token dispatch、EP overlap
- [[Knowledge/Training/Megatron/transformer-moe/0.token dispatcher + fuse_a2a|Token dispatcher / fuse A2A]]
- [[Knowledge/Training/Megatron/transformer-moe/1. MoE EP Overlap|Megatron 1F1B / EP overlap]]
- [[Knowledge/Training/DModel/prac/1. backward ep overlap design(PASS|DModel 反向通信与 Wgrad]]
- [[Knowledge/Training/DModel/prac/2. DModel TBO|DModel TBO 验证记录]]

## Pipeline：原版 / overlap / combined
- [[Knowledge/Training/Megatron/pipeline_parallel/schedules-ori.py|schedules-ori.py]]
- [[Knowledge/Training/Megatron/pipeline_parallel/schedules-overlap.py|schedules-overlap.py]]
- [[Knowledge/Training/Megatron/pipeline_parallel/combined_1f1b.py|combined_1f1b.py]]

## 推理侧 MoE
- [[Projects/sglang-ppu-use/notes/3-megamoe & deepep & tp moe|3-megamoe & deepep & tp moe]]
- [[Projects/sglang/index|sglang]]

## 源码和记录
### Megatron/LLM
- [[Knowledge/Training/Megatron/LLM/Hugging face report|Hugging face report]]
