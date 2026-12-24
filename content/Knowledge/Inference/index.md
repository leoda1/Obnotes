---
title: Inference
type: moc
---

[[Knowledge/index|Knowledge]] · [[Projects/index|Projects]]

PD 分离里，调度决定发哪些页，connector 决定怎么发。CP 切 token 和按层保存 KV 是两件事。

## 调度 / KV 路由
- [[Knowledge/Inference/vLLM/src_code/4. vllm v1 调度逻辑 和 distributed 分布式原理|vLLM V1 调度]]
- [[Knowledge/Inference/vLLM/src_code/1. vllm 如何使用 mooncake 传输 kv cache|Mooncake 连接器]]
- [[Projects/Starbridge/notes/3-kv-cache-transfer-path|SGLang 路由顺序]]
- [[Projects/Starbridge/index|Starbridge]]

## Connector
- [[Knowledge/Inference/vLLM/src_code/0. vllm 如何使用 nccl 传输 kv cache|NCCL]]
- [[Knowledge/Inference/vLLM/src_code/2. vllm 如何使用 nixl 传输 kv cache|NIXL]]
- [[Projects/FlagCX/index|FlagCX]]

## DSA / HiSparse
- [[Projects/vllm-plugin-FL/index|vllm-plugin-FL]]
- [[Projects/Starbridge/notes/5-hisparse-support|5-hisparse-support]]
- [[agent/research/inference/kernel计算/DSA索引器的在线筛选与相邻query的KV复用|DSA索引器的在线筛选与相邻query的KV复用]]

## Prefill 和 decode 的 trace
- [[Projects/sglang-plugin-FL/index|sglang-plugin-FL]]
- [[Projects/sglang/index|sglang]]
- [[Projects/sglang-ppu-use/index|sglang-ppu-use]]

## 调研 / 分层存储
- [[agent/research/inference/index|推理调研六个方向]]
- [[Knowledge/Storage/index|存储与缓存]]

## 源码和记录
### adaptor
- [[Knowledge/Inference/Adaptation/0. ppu 独立优化可行性分析|0. ppu 独立优化可行性分析]]
### feature
- [[Knowledge/Inference/Parallelism/0-pcp-dcp-learn|0-pcp-dcp-learn]]
### SGLang / PTD
- [[Knowledge/Inference/SGLang/jit_kernel/1-custom-all-gather|custom AG]] · [[Knowledge/Inference/PTD/0-PTD-monitor|PTD monitor]] · [[Knowledge/Inference/PTD/1-ptd-usage|PTD usage]]
### sglang/jit_kernel
- [[Knowledge/Inference/SGLang/jit_kernel/0-custom-all-reduce|0-custom-all-reduce]]
### vllm
- [[Knowledge/Inference/vLLM/framework|framework]]
### vllm/practice
- [[Knowledge/Inference/vLLM/practice/1. Bugfix for vllm deepseek v3.2 1p1d|1. Bugfix for vllm deepseek v3.2 1p1d]]
- [[Knowledge/Inference/vLLM/practice/2. vllm use vllm-plugin-fl、flagGemms and flagcx run Deepseek v3.2|2. vllm use vllm-plugin-fl、flagGemms and flagcx run Deepseek v3.2]]
- [[Knowledge/Inference/vLLM/practice/4. vllm mooncake&&nixl connector test|4. vllm mooncake&&nixl connector test]]
### vllm/profiler
- [[Knowledge/Inference/vLLM/profiler/0. how 2 use profiler vllm|0. how 2 use profiler vllm]]
