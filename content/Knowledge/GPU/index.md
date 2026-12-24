---
title: GPU
type: moc
---

[[Knowledge/index|Knowledge]] · [[Projects/index|Projects]]

`GEMM + RS`：沿 K 拆出来的是部分和，沿 M 分的是最终输出。直接写到 owner ≠ 已经做完规约。

## CUDA
- [[CUDA/index|CUDA / kernel]]
- [[CUDA/kernel/0-硬件与执行模型|0-硬件与执行模型]]
- [[CUDA/kernel/1-访存与SharedMemory|1-访存与SharedMemory]]
- [[CUDA/kernel/2-异步拷贝与TMA|2-异步拷贝与TMA]]

## MMA / 写回
- [[CUDA/kernel/3-TensorCore与MMA|3-TensorCore与MMA]]
- [[Projects/MegaAttention-v2/index|MegaAttention-v2]]
- [[CUDA/kernel/6-通信Kernel|6-通信Kernel]]

## 通信融合
- [[Projects/sglang-ppu-use/index|sglang-ppu-use]]
- [[Projects/FlagGems/index|FlagGems]]
- [[Projects/FlagTree-ld/index|FlagTree-ld]]
- [[CUDA/kernel/7-性能分析与调优|7-性能分析与调优]]

## Triton / 编译
- [[CUDA/Triton/learn/0. 入门指南|0. 入门指南]]
- [[CUDA/compiler/ppu-triton-compiler/0-Triton-to-machine-code|0-Triton-to-machine-code]]
- [[CUDA/kernel/8-国产卡适配|8-国产卡适配]]

## 源码和记录
### CUDA/Documentation/0 basic
- [[CUDA/Documentation/0 basic/1. 必要|1. 必要]]
### CUDA/Documentation/6 Modules
- [[CUDA/Documentation/6 Modules/6.1 Device Management|6.1 Device Management]]
- [[CUDA/Documentation/6 Modules/6.14 Virtual Memory Management(VMM)|6.14 Virtual Memory Management(VMM)]]
- [[CUDA/Documentation/6 Modules/6.16. Multicast Object Management(组播对象管理)|6.16. Multicast Object Management(组播对象管理)]]
- [[CUDA/Documentation/6 Modules/6.4 Stream Management|6.4 Stream Management]]
### CUDA/GPU-MODE
- [[CUDA/GPU-MODE/lecture notes|lecture notes]]
### CUDA/PMPP
- [[CUDA/PMPP/Chapter 7 Floating Point Considerations|Chapter 7 Floating Point Considerations]]
- [[CUDA/PMPP/Chapter1-3 Basic|Chapter1-3 Basic]]
### CUDA/PTX/basic
- [[CUDA/PTX/basic/Parallel Thread Execution(PTX) Programming Guide|Parallel Thread Execution(PTX) Programming Guide]]
### CUDA/kernel
- [[CUDA/kernel/5-PTX与内联汇编|5-PTX与内联汇编]]
