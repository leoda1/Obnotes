---
title: Communication
type: moc
---

[[Knowledge/index|Knowledge]] · [[Projects/index|Projects]]

NCCL：`init` 建通信器，`enqueue` 组织任务，`transport` 选通路。DeepEP 和 NVSHMEM 各有一份 `ibgda_device.cuh`。

## NCCL
- [[Knowledge/Communication/NCCL/overall|结构总览]]
- [[Knowledge/Communication/NCCL/init.cc|init.cc]]
- [[Knowledge/Communication/NCCL/enqueue.cc|enqueue.cc]]
- [[Knowledge/Communication/NCCL/transport.cc|transport.cc]]
- [[Knowledge/Communication/NCCL/transport/p2p.cc|p2p.cc]]

## Buffer 注册
- [[Knowledge/Communication/NCCL/NCCL-start/用户缓冲区注册|用户缓冲区注册]]
- [[Knowledge/Communication/FlagCX/P2P/Asymmetric Register P2p(Zerocopy)|Asymmetric Register P2p(Zerocopy)]]
- [[Projects/FlagCX/index|FlagCX]]

## RDMA
- [[Knowledge/Communication/RDMA/learn/基本概念|基本概念]]
- [[Knowledge/Communication/RDMA/question/RC && DCT&&DCI&&QP|RC && DCT&&DCI&&QP]]
- [[Knowledge/Communication/RDMA/RNIC 指令|RNIC 指令]]
- [[Knowledge/Communication/Mooncake/Transfer-engine/0. mooncake rdma transfer|0. mooncake rdma transfer]]

## IBGDA
- [[Knowledge/Communication/DeepEP/ibgda_device.cuh|DeepEP 设备端]]
- [[Knowledge/Communication/NVSHMEM/ibgda_device.cuh|NVSHMEM 设备端]]
- [[Knowledge/Communication/NVSHMEM/ibgda.cpp|ibgda.cpp]]

## 跨机 EP
- [[Knowledge/Communication/DeepEP/internode.cu|internode.cu]]
- [[Knowledge/Communication/DeepEP/internode_ll.cu|internode_ll.cu]]
- [[agent/research/inference/传输通讯/DeepEP共享事件的epilogue完成边界|DeepEP共享事件的epilogue完成边界]]
- [[Projects/sglang/index|sglang]]

## 项目 / MPI
- [[Projects/Starbridge/index|Starbridge]]
- [[Projects/MFlashKV/index|MFlashKV]]
- [[Knowledge/Communication/MPI/MPI Tutorial|MPI Tutorial]]

## 源码和记录
### VCCL
- [[Knowledge/Communication/VCCL/fault-tolerance|fault-tolerance]]
- [[Knowledge/Communication/VCCL/flow-telemetry|flow-telemetry]]
- [[Knowledge/Communication/VCCL/pcie-heterogeneity|pcie-heterogeneity]]
- [[Knowledge/Communication/VCCL/sm-free-overlap|sm-free-overlap]]
- [[Knowledge/Communication/VCCL/topology-aware|topology-aware]]
### FlagCX/Adapor
- [[Knowledge/Communication/FlagCX/Adapor/0. Flagcx <--> gloo|0. Flagcx <--> gloo]]
- [[Knowledge/Communication/FlagCX/Adapor/2. 多后端多线程的 ibrc p2p 方案设计|2. 多后端多线程的 ibrc p2p 方案设计]]
- [[Knowledge/Communication/FlagCX/Adapor/3. flagcx ibrc p2p RPC 服务 + flagcx connector 改动|3. flagcx ibrc p2p RPC 服务 + flagcx connector 改动]]
### FlagCX/optim/0.Research
- [[Knowledge/Communication/FlagCX/optim/0.Research/FlagCX-vllm|FlagCX-vllm]]
### FlagCX/optim
- [[Knowledge/Communication/FlagCX/optim/1. 不连续kv transfer benchmark 设计开发测试|1. 不连续kv transfer benchmark 设计开发测试]]
### Nixl Lib
- [[Knowledge/Communication/NIXL/0. nixl research|0. nixl research]]
- [[Knowledge/Communication/NIXL/1. what does UCCL do within Nixl|1. what does UCCL do within Nixl]]
- [[Knowledge/Communication/NIXL/3. One side flagcx nixl engine design|3. One side flagcx nixl engine design]]
- [[Knowledge/Communication/NIXL/4. Two-side flagcx nixl engine design|4. Two-side flagcx nixl engine design]]
- [[Knowledge/Communication/NIXL/nixl  support flagcx backend|nixl  support flagcx backend]]
### NCCL/NCCL-start
- [[Knowledge/Communication/NCCL/NCCL-start/Clean up after p2p|Clean up after p2p]]
- [[Knowledge/Communication/NCCL/NCCL-start/GroupStart和GroupEnd|GroupStart和GroupEnd]]
- [[Knowledge/Communication/NCCL/NCCL-start/NCCL abstract|NCCL abstract]]
- [[Knowledge/Communication/NCCL/NCCL-start/NCCL|NCCL]]
- [[Knowledge/Communication/NCCL/NCCL-start/原生a2a|原生a2a]]
### NCCL/NCCL4PY
- [[Knowledge/Communication/NCCL/NCCL4PY/nccl4py|nccl4py]]
### NCCL/device
- [[Knowledge/Communication/NCCL/device/prims_simple.h|prims_simple.h]]
- [[Knowledge/Communication/NCCL/device/sendrecv.h|sendrecv.h]]
### NCCL/feature/2.28
- [[Knowledge/Communication/NCCL/feature/2.28/ceAlltoall的完整实现：|ceAlltoall的完整实现：]]
- [[Knowledge/Communication/NCCL/feature/2.28/nccl改动目录|nccl改动目录]]
### NCCL/feature
- [[Knowledge/Communication/NCCL/feature/NVLS && NVLS Tree AllRuduce|NVLS && NVLS Tree AllRuduce]]
### NCCL/graph
- [[Knowledge/Communication/NCCL/graph/paths.cc|paths.cc]]
### NCCL/modify
- [[Knowledge/Communication/NCCL/modify/1. psm_p2p structure design|1. psm_p2p structure design]]
- [[Knowledge/Communication/NCCL/modify/2. PXB Problem|2. PXB Problem]]
- [[Knowledge/Communication/NCCL/modify/3. Symmetric Memory P2p Design|3. Symmetric Memory P2p Design]]
- [[Knowledge/Communication/NCCL/modify/4. vccl alltoallv dev log|4. vccl alltoallv dev log]]
- [[Knowledge/Communication/NCCL/modify/5. Zerocopy p2p design|5. Zerocopy p2p design]]
- [[Knowledge/Communication/NCCL/modify/6. vccl v2(p2p+a2av) release|6. vccl v2(p2p+a2av) release]]
- [[Knowledge/Communication/NCCL/modify/7. vccl v1 重构 与 hang 分析|7. vccl v1 重构 与 hang 分析]]
### NCCL/register
- [[Knowledge/Communication/NCCL/register/sendrecv_reg|sendrecv_reg]]
### NCCL/transport
- [[Knowledge/Communication/NCCL/transport/nvls.cc|nvls.cc]]
- [[Knowledge/Communication/NCCL/transport/p2p structure|p2p structure]]
- [[Knowledge/Communication/NCCL/transport/shm.cc|shm.cc]]
