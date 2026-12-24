---
aliases:
  - "Big Feature/Sm-free Dispatch && Combine"
---
## 1. 概述
### a. Megatron
* [Buffer](https://infrawaves.feishu.cn/wiki/Cscdw9sF8iDntlknRFocHRFNnrc?fromScene=spaceOverview) 的创建，这个部分需要提前创建出来对称内存提供给permute+layout部分使用。
* permute+layout部分的流程为 [[0.token dispatcher + fuse_a2a]]
* megatron 侧 alltoallv 所有改动：[[1. MoE EP Overlap]]
### b. NCCL4PY
* 涉及内存alloc和vccl alltoallv的c++接口怎么直接给上层使用 [[nccl4py]]
### c. VCCL
* 完整的无核alltoallv的开发[[4. vccl alltoallv dev log]]
* B300 atoallv测试数据
* 发版: [[6. vccl v2(p2p+a2av) release]]
### d. VCCL Document
* 简洁明了的对外说明： [[vccl alltoallv for moe training]]

## 2. timeline
- [x] 过一遍当前进度，弄清楚现在的buffer设计：[vccl moe in feishu](https://infrawaves.feishu.cn/wiki/Oi8twqYNLizawSk0LCPcCpQen4b) 🛫 2026-01-14 ✅ 2026-01-15
- [x] 增加alltoallv接口，修改sendcounts/recvcounts为指针，增加relay_buffer和它的长度，直接使用nccl4py调用，设计开发测试 🛫 2026-01-15 ✅ 2026-01-16
- [x] layout部分完成input/output split正确写到sendcounts/recvcounts内，第一行保存每个rank自己在input buffer的长度，第二行保存每个rank自己在input buffer上的开始地址。 ✅ 2026-01-16
- [x] taskAppend to planner  ✅ 2026-01-27
- [x] scheduleRmaTaskToPlan调度：1234(signal) 5(signal)6(signal)7(signal) ✅ 2026-01-29
    - [x] 按Node算调度逻辑。不按group整了（前面要拿的信息封到一个struct里面由一个func返回）。 ✅ 2026-01-27
    - [x] 主for loop以batch来，不按group来。 ✅ 2026-01-27
    - [x] batchWork在for loop里创建&enqueue(ncclMemoryStackAlloc) ✅ 2026-01-28
    - [x] 考虑batch为空的情况，跳过 ✅ 2026-01-28
    - [x] phase1 and phase4内考虑relaybuff切换 ✅ 2026-01-29
    - [x] 每个batch里面的所有CeWait合并成一个，所有的ProxyWait合并成1个 ✅ 2026-01-29
    - [x] 完成self-copy，phase1-4的所有调度 ✅ 2026-01-29
    - [x] delta从0开始 ✅ 2026-01-29
- [x] 在 alltoallv 的开始增加一个 barrier 来确保 coll 算法不会出现 wrong ✅ 2026-03-04
- [x] 如何在另一个ctx内增加proxyPut/proxyWait来让relaybuffer不会机间影响机内，📅 2026-03-05，讨论后认为复杂度太高，目前优先级降低。 ✅ 2026-03-06
- [x] 等待 cq 确定 max_connections的 bug 出现在哪一侧 去追这个 bug 跑一下 nccl 最佳 benchmark(max_connections=32) ✅ 2026-03-16
- [x] 优化 nccl4py 内的 cpu 调用减少了抖动，略微增加性能 ✅ 2026-04-26
- [x] release 完整的 vccl v2 [[6. vccl v2(p2p+a2av) release]]✅ 2026-05-11
- [x] B300 跑通 deepseek/qwen 训练 https://infrawaves.feishu.cn/wiki/SDqdwRVdjiPojDk0ZBHcBsuRnBf?from=from_copylink ✅ 2026-05-21
- [x] debug 现在的 v2 代码为什么会出现 sub->reg失败，nccl-test正常能注册额，但是训练的时候强行注册反而失败。 机器gid 选择问题✅ 2026-06-08
- [x] 调整 batch0 的机内 alltoall 调度（把自己拷贝自己的 cudaMemcpyAsync 调度到机内 batch0 的最后一次） https://github.com/sii-research/VCCL/pull/57 ✅ 2026-06-24