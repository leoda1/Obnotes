# NCCL P2P图注册的双端协商与回退

<!-- fetch-tech:evidence-38bb83583a3b8f6d28:begin -->
## 2026-11-28 · Agree on P2P graph registration between peers

来源：[原文](https://github.com/NVIDIA/nccl/pull/2650) | 原始日期：2026-11-26T07:47:32Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-28|2026-11-28]]

### 问题与结论

NCCL #2650 于 2026-11-26 创建，今天仍为 open。已读完整五文件 diff 和固定 head `a047534f3231a63770a7f47a675a68837d40c81f` 的 enqueue、P2P transport、device primitive 上下文。它修复的是 **CUDA Graph 捕获的跨进程 P2P IPC 两端对注册状态意见不一致**：一端采用 direct-pointer 协议，另一端没有发布对应指针，首次 replay 可永久自旋。

典型触发是 cuMem/VMM 可导出 buffer 与 `cudaMalloc` buffer 混用，同时默认关闭 legacy CUDA IPC 注册。新方案在捕获期间先协商注册资格，再协商实际注册结果；任何一端不满足就共同退回原非注册路径。它是正确性修复，不是新增跨机 RDMA 加速；同进程多 GPU、collective 注册、活图期间同 VA 换物理页都不在修复范围内。

### 技术实现

#### 为什么只检查本地注册成功不够

`src/device/prims_simple.h::setDataPtrs` 的 direct write 分支由 receiver provider 发布指针、sender acceptor 等待；direct read 分支由 sender provider 发布、receiver acceptor 等待。等待依赖 `ptrExchange` 的对端配合。旧 `addP2pToPlan` 分别设置每端 `sendIpcReg/recvIpcReg`，本地能导出并不证明对端也进入相同协议。

新协商只在 IPC P2P READ/WRITE、persistent graph plan、`NCCL_GRAPH_REGISTER=1`、新增 `NCCL_P2P_GRAPH_REG_AGREE=1`、存在序列号存储且对端为不同进程时启用。后者通过 host/pid hash 判断；同进程 rank 的 host planning 由同一线程依次进行，直接等待对方会引入死锁，因此保留旧行为。

#### 两阶段协商及回退

`p2pRegAgreeMsg` 携带 `{seq, bytes, phase, ok}`，按 `(peer, direction)` 累加序列号，tag 为 `0x52474100 + 2*phase + sender_direction`。接收端使用反方向 tag，并验证序列号、字节数和阶段；不匹配返回 `ncclInvalidUsage`。这能识别已收到的错误配对，不能让永远不参与协商的 peer 自动恢复。

第一阶段以 `ncclIpcCanRegisterBuffer` 检查地址区间、cuMem allocation handle、requested handle type 和 legacy fallback 资格。两个方向先发出 phase-0 消息，再等待结果，避免同一 P2P round 的环形等待。只有双方都可注册才实际调用 `ncclRegisterP2pIpcBuffer`；资格预检不保证后续资源操作必定成功。

第二阶段交换实际 `regFlag`。双方成功才更新 direct 地址及 work 的 IPC 标志；一端成功、一端失败时，成功端立即撤销本次注册。为不破坏旧 graph/legacy 资源，代码在 plan cleanup queue 和 communicator legacy cleanup queue 上保存注册前后的队列边界，只执行并摘掉新增 callback 区间。处理方向为 1 再 0，保证后一次注册保存的前驱指针在摘链时仍有效。这不是清空整个 communicator 的注册表。

`src/transport/p2p.cc` 另补两处生命周期约束：不可导出 handle type 提前退出；单段 POSIX FD export 或 FD exchange 失败时释放 `cuMemRetainAllocationHandle` 获得的引用，并处理已导出 FD。没有这些清理，owner 即使 unmap/release 也可能不能回收物理内存。图注册成功的清理由 `ncclIpcGraphRegisterBuffer` 加入 callback；注册失败的局部对象走 deregister 路径。

### 调用逻辑

```text
捕获 grouped ncclSend/ncclRecv（不同进程、IPC P2P）
  └─ addP2pToPlan()
       ├─ ncclIpcCanRegisterBuffer() → 本地可注册资格
       ├─ 两方向 p2pRegAgreePost(phase=0) → 再 Wait 校验 seq/bytes
       └─ 双方资格都满足
            ├─ 标记 plan / legacy cleanup queue 的原边界
            ├─ ncclRegisterP2pIpcBuffer()
            │    └─ ncclIpcGraphRegisterBuffer() → 映射及清理 callback
            ├─ Post(phase=1, regFlag) → 两方向发布后再等待
            └─ 按 dir=1、0 接收结果
                 ├─ 双方成功 → sendIpcReg/recvIpcReg + direct pointer
                 └─ 一侧失败 → p2pQueueDropRange() 仅释放本次新增注册
图 replay（不再执行上述 host 协商）
  └─ device Primitives::setDataPtrs()
       └─ 双端一致地选择 direct provider/acceptor 或非注册协议
```

### 证据与实验

代码锚点均固定在上述 head：`src/enqueue/enqueue.cc:981–1051` 为消息及 callback 摘链，`1175–1265` 为资格和双阶段结果；`src/transport/p2p.cc:1139–1175` 为 handle/FD 清理，`1329–1410` 为资格和 graph 注册；`src/device/prims_simple.h:835–932` 为指针交换。完整 diff 中未加入仓库级回归测试，PR 正文附最小 C++ reproducer，本机没有执行。

作者报告的正确性条件为：单节点 8×B300 NVLink，最小复现使用 GPU0/1、两个进程、每进程一卡；CUDA 13.0，driver 595.112.07；1 MiB cuMem send 对 cudaMalloc recv。原 NCCL 2.31.2 和 2.32.7 均在 30 秒超时，补丁后数据正确；关闭 `NCCL_P2P_GRAPH_REG_AGREE` 再次挂起。这是作者测试，非本 Mac 复现。

扩展测试使用 nccl-tests 2.22.0（`826b3e6`）、8 个 MPI 进程、Graph 开启，8 B 至 1 GiB、尺寸因子 4、warmup 5、迭代 20、数据检查开启。mixed sendrecv/alltoall 仅补丁组通过；**mixed all_gather 在三组配置都于 128 MiB 挂起**，属于未改动的 collective 注册路径。每个 case 仅跑一次，cudaMalloc all_reduce 等组存在明显带宽波动，不能据此宣布普遍无性能回退。

作者还报告未具名 MoE 的 vLLM fork（DP2/EP2）冷启动及两轮 sleep/wake 通过，捕获耗时 73 秒与 72 秒。没有模型名、完整长度/并发和重复统计，不能标成 DeepSeek/Kimi/GLM 已验证；两次成功也不证明同 VA 换物理页已解决。最多两轮 bootstrap 交换发生在捕获期，replay host 路径不变，但不同拓扑和操作数量的捕获成本仍需测量。原材料没有需要下载的示意图，以代码调用图记录。

### 适用性与局限

对目标大 MoE 的价值在于识别“双方进同一通信协议”的必要条件，尤其是 graph 下混用 VMM workspace 与框架 caching allocator 的 grouped P2P。它可能影响 P 或 D 内部 EP 通信，但未验证目标模型，也不直接覆盖 P→D 的 NIXL/Mooncake KV 迁移。

同进程多 GPU、eager 与 capture 混配、NET P2P、NVLS/CollNet/collective 注册维持原约束。图 replay 不回到 host 注册代码，owner 在同 VA remap 新物理页时 peer 仍可能映射旧页，必须另有图/注册失效协议。

与 [[agent/research/inference/传输通讯/NCCL提交阶段的Graph状态复用|Graph 状态复用]] 的区别是这里协商用户 buffer 的双端注册，而不是缓存 capture 查询。生命周期问题可接到 [[agent/research/inference/传输通讯/CUDA checkpoint后的NIC注册与通信句柄生命周期|checkpoint 后通信资源生命周期]]；IPC 映射和 NIC MR 仍是不同资源。

### 待验证

- 用目标 DeepSeek/Kimi/GLM 引擎的真实 allocator 组合复现，拆开 P/D 内部 EP 和跨节点 KV 路径，不混用结论。
- 对 phase-0 合格但 phase-1 失败、单方向失败、seq/bytes 不匹配、多个 callback 相邻区间注入错误，验证无残留映射和悬空前驱。
- 增加同进程与 collective 负例，记录明确未覆盖，避免把环境开关当通用修复。
- 测多节点/多 round 捕获耗时及重复 replay；对 sleep/remap 必须验证 peer 实际物理页更新，而非只观察一次程序退出。

### 可追溯证据
- [code_verified] 捕获期资格与实际结果两轮协商，双向先post再wait；只撤销本次新增callback，保持双端注册模式一致。：[证据](https://github.com/NVIDIA/nccl/blob/a047534f3231a63770a7f47a675a68837d40c81f/src/enqueue/enqueue.cc#L981-L1265)，锚点：p2pRegAgreePost/Wait, p2pQueueDropRange, addP2pToPlan
- [code_verified] 检查cuMem可导出类型，失败释放保留的handle引用，并按graph callback管理注册。：[证据](https://github.com/NVIDIA/nccl/blob/a047534f3231a63770a7f47a675a68837d40c81f/src/transport/p2p.cc#L1139-L1410)，锚点：ipcRegisterBuffer, ncclIpcCanRegisterBuffer, ncclIpcGraphRegisterBuffer
- [code_verified] direct read/write的provider与acceptor需要对应指针交换，单侧不进入协议可使对端自旋。：[证据](https://github.com/NVIDIA/nccl/blob/a047534f3231a63770a7f47a675a68837d40c81f/src/device/prims_simple.h#L835-L932)，锚点：Primitives::setDataPtrs
- [author_reported] 作者在B300/CUDA13.0的混合buffer P2P测试观察补丁解决hang，但mixed all_gather和同VA remap仍不解决；单次测量不构成无回退保证。：[证据](https://github.com/NVIDIA/nccl/pull/2650)，锚点：Reproducer, Testing, Limitations; captured head a047534f

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-38bb83583a3b8f6d28:end -->
