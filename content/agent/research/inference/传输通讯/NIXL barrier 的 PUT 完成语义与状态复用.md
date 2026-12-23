# NIXL barrier 的 PUT 完成语义与状态复用

<!-- fetch-tech:evidence-1c8287442321fd0b5d:begin -->
## 2026-11-02 · nixl_ep: wait for the barrier's put before returning (#2442)

来源：[原文](https://github.com/ai-dynamo/nixl/commit/48d531f9e6988d80c61d1395eb6bc6f6e7e7ffb8) | 原始日期：2026-10-26T12:59:45Z | 状态：default_branch_commit | 日报：[[agent/research/weekly/2026-Q4#2026-11-02|2026-11-02]]

### 问题与结论

NIXL EP 的低延迟 barrier 在固定 commit `48d531f9e6988d80c61d1395eb6bc6f6e7e7ffb8` 中修复了一个异步 PUT 与下一轮计数更新之间的竞态。旧路径只等待远端计数到达本轮 `expected_cnt`，没有确认本端的 `nixlPut` 已经从源地址取走数据；CPU proxy 路径的延迟足够大时，下一轮会修改同一源字，远端可能收到 `-2` 而不是等待的 `-1`。

这项改动已通过固定 SHA 的 CUDA diff 核实，属于通信完成语义和错误隔离修复，不是带宽优化。它直接影响 EP dispatch/combine 或 PD KV 传输这类“提交后马上复用状态”的路径，但本次没有在 Mac 上执行 CUDA，也没有把作者的 GB200/H100 结果当成本机复现。

### 技术实现

在 `examples/device/ep/csrc/kernels/nixl_ep_ll.cu` 的 `barrier<kNumThreads>` 中，`nixlPut` 现在接收 `nixlGpuXferStatusH xfer_status`。同一个 `timeout_cycles` 从发起 PUT 后开始计时，流程分成两类完成条件：

1. `ld_acquire_sys_global(sync_buffer_ptr + dst_rank)` 读到 peer 的 `expected_cnt`，证明对端已经看到本轮计数。
2. `nixlGpuGetXferStatus(xfer_status)` 返回 `NIXL_SUCCESS`，证明本端 PUT 已完成，源地址可以进入下一轮生命周期。

只要接收计数不匹配或 PUT 状态不是成功，就打印实际计数与状态；有 mask buffer 时屏蔽该 rank，没有 mask buffer 时 `trap()`。因此“远端已经回包”不再单独构成 barrier 返回条件。

### 调用逻辑

```text
barrier_kernel<<<1, 32>>>(gpu_nixl_ctx, mask_buffer, timeout_cycles)
  └─ barrier<32>()：每个 thread 负责一个非本 rank peer
       ├─ atomicAdd(sync_count[dst], -1) → expected_cnt
       ├─ nixlPut<THREAD>(local counter → remote barrier counter, &xfer_status)
       ├─ 轮询 ld_acquire_sys_global(sync_buffer[dst])
       │    └─ 收到 expected_cnt → peer 已看到本轮值
       ├─ 轮询 nixlGpuGetXferStatus(xfer_status)
       │    └─ NIXL_SUCCESS → 本端 PUT 完成，源 counter 可安全复用
       └─ 任一条件超时/失败
            ├─ mask_buffer != nullptr → atomicExch(mask_buffer[dst], 1)
            └─ 否则 trap()
```

上图是固定代码中真实存在的调用与完成语义；`nixlPut` 的底层 NIC/CPU proxy 实现不在这个 commit 的 diff 内，不能继续虚构其线程或网络队列层级。

### 证据与实验

代码证据是固定 commit 和固定文件：`nixl_ep_ll.cu` 的约 1146-1195 行，新增 `xfer_status`、接收计数局部变量和 PUT 状态轮询。原始 commit 日期为 `2026-10-26T12:59:45Z`，状态是 default-branch commit。

作者报告的外部验证条件是：一个 GB200 tray 的 CPU proxy/NVLink 场景，`expansion_fault_contraction` 在旧实现 5/5 失败、修复后 5/5 通过；8x H100 单节点 direct mode、Kineto 开启、6 个 elastic plans、NVLink/RDMA 两种路径共 36/36 通过。报告中的硬件测试不是本机测试，也没有给出 PD KV 迁移的端到端吞吐。

### 适用性与局限

对 DeepSeek/Kimi/GLM 的 EP 或 PD 系统，这个修复的可迁移价值在于明确区分“远端观察到值”和“本地源 buffer 可复用”。如果 KV 发送完成回调或 EP dispatch 的状态区复用依赖同一类异步 PUT，应该检查是否已有等价的 completion handle；不能仅因为使用 NIXL 就自动假定所有传输都受这个 commit 修复。

它没有改变消息格式、KV 布局、RDMA rail 选择或调度策略；两次轮询共享一个 deadline，可能增加 barrier 的等待路径，且对 CPU proxy 慢路径更敏感。commit 只改 NIXL EP 示例 kernel，生产插件和其他 NIXL backend 需要分别核对。

### 待验证

- 在真实 CUDA/NIXL EP 环境复现 CPU proxy 延迟，记录 PUT status 的时间分布和 mask 触发率。
- 检查 NIXL 其他 GPU-level PUT 调用是否也在源内存即将复用前缺少 completion handle。
- 将 barrier completion 与 Mooncake/NIXL PD KV 发送的 batch 状态对齐，分别测 post、remote arrival、local completion、slot reuse 四个时间点。
- 在 DeepSeek/Kimi/GLM 的 MoE dispatch 与 decode KV handoff 中验证失败 rank 的隔离是否会改变 admission/retry 语义。

### 可追溯证据
- [code_verified] nixlPut receives xfer_status and the barrier polls both remote counter and local PUT completion within one deadline.：[证据](https://github.com/ai-dynamo/nixl/blob/48d531f9e6988d80c61d1395eb6bc6f6e7e7ffb8/examples/device/ep/csrc/kernels/nixl_ep_ll.cu)，锚点：barrier<kNumThreads>, lines 1146-1195

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-1c8287442321fd0b5d:end -->

<!-- fetch-tech:evidence-5ec3a635715fa5d24c:begin -->
## 2026-11-24 · DEVICE/PROXY: Fix barrier deadlock with direct access to NVLink peers

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2701) | 原始日期：2026-11-18T17:39:10Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-24|2026-11-24]]

### 问题与结论

这次追加的是 NIXL #2701，原始创建于 2026-11-18，2026-11-22 合并。它和本主题 11 月 2 日关于“等待 PUT 完成再复用源 counter”的修复相互补充：即使 barrier 等待语义正确，如果 GPU kernel 等 CPU proxy，而 proxy 又在同步 CUDA 调用中等这个 kernel，系统仍会形成等待环。

固定 head `013c0533621771f0d8d6cb484e9ce0a30e6b9de5` 为 proxy 模式增加了条件直访：PUT 的源/目标都有 direct pointer 时由 GPU 自行复制；counter 有 direct pointer 时由 GPU 执行 system-scope atomicAdd。没有 direct pointer 的操作继续进入 proxy ring。该改动解决特定可直访 peer 的等待依赖，没有证明所有 NVLink peer 都可直访，也没有取消跨节点 RDMA 或整个 CPU proxy。

### 技术实现

完整 diff 涉及两个文件。`proxy_memview_manager.cpp::prepLocal()` 现在对 VRAM_SEG 描述符收集 `desc.addr`，通过 `createView()` 发布为 local direct pointer 表；其他内存类型没有这条新规则。remote view 的指针解析属于已有 UCX proxy 路径：尝试 `ucp_rkey_ptr`，成功的项可保留本进程可访问地址，不可解析的项仍为空。判断依据是实际映射能力，不是仅靠 peer 标签或拓扑名称。

`device_proxy.cuh` 的 `detail::getPtr()` 检查索引是否在 `direct_ptr_count` 内，`elemPtr()` 再加 descriptor offset。`put<level>()` 中只有该 cooperative level 的 leader 进行分支选择和拷贝；direct PUT 使用设备 `memcpy`，随后 `__threadfence_system()`，最后可选地产生完成 handle。这不是多个线程协作搬大块数据的新带宽 kernel。

direct counter 分支使用 `cuda::atomic_ref<uint64_t, cuda::thread_scope_system>` 和 `fetch_add(value, cuda::memory_order_release)`。PUT 的 system fence 与 atomic 的 release 解决发送侧顺序的一部分；接收方仍需遵守相应 acquire/flag 协议，不能把这两个调用说成“接收方业务已经消费数据”。`broadcastStatus<level>()` 负责 THREAD/WARP/BLOCK/GRID 范围的状态传播或同步，GRID 使用 cooperative grid 同步，不能忽略 cooperative launch 等调用约束。

完成状态有一个很容易读错的细节。direct 分支没有把局部 `status` 从初始 `NIXL_IN_PROG` 改成 SUCCESS，所以 `put()`/`atomicAdd()` 的即时返回仍是 IN_PROG。`completeDirect()` 在请求 handle 时写入 `{&direct_completion_slot, opIdx=0}`；静态 completion slot 的 completed_idx/failed_idx 默认为 0。`pollXferStatus()` 使用 acquire 读取索引，先查非零 failed_idx，再以 `completed_idx >= opIdx` 判成功，于是 direct handle 立即 poll 为 SUCCESS。slot 的默认 completion_status 虽为 IN_PROG，在没有 failed_idx 时并不决定返回值。

慢路径依旧 `enqueue()` 到 `(channel, peer)` ring：抢 ticket，等待 ring 空位，写 command，再 release 发布 `op_idx=ticket+1`。正常 handle 指向该 ring 的 completion slot；poll 使用同一套 completed/failed 索引协议。direct handle 是已完成操作的哨兵，不能拿它追踪任意后续业务或异步 proxy 操作。

### 调用逻辑

```text
proxyMemViewManager::prepLocal(VRAM descriptors)
  └─ direct_ptrs = descriptor.addr → createView() → 发布 GPU view
remote view 准备（已有 UCX 路径）
  └─ ucp_rkey_ptr 尝试解析地址 → 可解析项有 pointer，其他项为空

GPU barrier / device put 调用 proxy::put<level>()
  └─ isLeader<level>()
       ├─ elemPtr(src) 与 elemPtr(dst) 都非空
       │    └─ putDirect()
       │         ├─ memcpy(dst, src, size)
       │         ├─ __threadfence_system()
       │         └─ completeDirect() → handle 指向静态 slot，opIdx=0
       └─ 任一 pointer 为空
            └─ proxyDeviceContext::enqueue()
                 ├─ 获取 ticket；ring 满则 acquire 等 consumer_idx
                 ├─ 写 command → release 发布 op_idx
                 └─ CPU proxy progress → 更新 completion slot
  └─ broadcastStatus<level>() → direct 即时返回也仍为 IN_PROG
       └─ getXferStatus() / pollXferStatus()
            ├─ failed_idx 非零且覆盖当前 op → 错误
            └─ completed_idx >= opIdx → SUCCESS

GPU counter 更新 → proxy::atomicAdd<level>()
  ├─ counter 可直访 → system-scope release atomic → direct 完成 handle
  └─ 否则 → 原 proxy enqueue / completion 路径
```

等待环的改变是：对于有可用 direct pointer 的本次操作，GPU 不再必须等 CPU proxy 取得进展；它不构成 proxy 对所有操作均无阻塞的证明。

### 证据与实验

已读完整两文件 diff，并检查相同 SHA 下的 `device_proxy.cuh` 25-137 行、`device_proxy_ring.cuh` 59-136 行、`proxy_protocol.h` completion slot 定义、`proxy_memview_manager.cpp`、`proxy_runtime.cpp`、`ucx_proxy_engine.cpp` 和 `level_utils.cuh`。本项是代码及生命周期检查，没有本地执行 CUDA/NIXL。

PR 正文由作者说明死锁触发与“不是性能优化”的目的。其 Performance 数字位于 CodeRabbit 自动生成段落内：CPU proxy NIXL EP，2×4 GB200、16 channels、128 tokens、每 rank 32 experts，每个版本仅一次；main 为 78.2 GB/s、281.8 us，PR 为 76.7 GB/s、287.4 us。该数据的原始测量链条和完整参数未独立确认，且表面方向是略慢；不能把它作为加速收益或统计稳定回归的证据。diff 没有新增测试文件，也没有完整模型、跨节点拓扑及精度矩阵验证。

### 适用性与局限

本主题前一条证据修复 barrier 的源 counter 复用，本条修复可直访操作对 proxy progress 的依赖。两个条件都需要成立：等待了正确的完成对象，同时产生该完成事件的执行路径能够取得进展。对 DeepSeek/Kimi/GLM 的 MoE EP 有明确的机制相关性；对 PD KV 传输仅当走同一 device/proxy 实现时可类比，不能说所有 NIXL connector 都已获得此修复。

direct path 与 proxy path 混用的跨 channel/跨操作顺序、接收者 acquire 协议，以及 view/buffer 的生命周期仍由更高层组合保证。`proxyRuntime::releaseMemView()` 会排空关联 proxy 通道，但“没有排队 proxy command”不证明已经没有 GPU direct 用户；销毁映射或复用源/目的内存前仍须完成相应 GPU 工作。与 [[agent/research/inference/传输通讯/KV向量传输的协作式proxy调度与MR生命周期|proxy 调度与 MR 生命周期]] 可一起检查。

此外，direct PUT 是 leader memcpy，无分块并行或自适应大消息阈值证据；用它消除 barrier 小消息死锁，不意味着适合所有大 KV 搬运。非 direct peer 仍可能有不同的 progress 约束，需要独立压力测试。

### 待验证

- 最小复现中同时放入可直访与不可直访 peer，记录 GPU 等待、proxy CUDA 同步与 completion 更新时间，确认只对目标路径打断等待环。
- 回归源 counter 快速复用、PUT 后 flag 发布、多个 channel 混合 direct/proxy、超时与 view 释放；接收侧验证 acquire 语义。
- THREAD/WARP/BLOCK/GRID 分别覆盖调用参与者与 handle 可见性，尤其检查 GRID cooperative launch 和 barrier 的调用一致性。
- 在 H100/GB200/GB300、节点内/节点间和不同消息大小上分开测试延迟、带宽与失败语义，再讨论是否需要 copy 并行化。
- 本次没有可用原始关键图；代码调用图作为机制说明，不把自动生成段落的单次数字绘成性能结论。

### 可追溯证据
- [code_verified] leader direct memcpy+system fence或system release atomic；direct路径未改初始IN_PROG返回值，完成handle用slot/opIdx0。：[证据](https://github.com/ai-dynamo/nixl/blob/013c0533621771f0d8d6cb484e9ce0a30e6b9de5/src/api/device/gpu/impl/proxy/device_proxy.cuh)，锚点：detail::putDirect/completeDirect; put/atomicAdd lines 39-137
- [code_verified] ring通过release发布command、acquire读取completion；零初始化completed/failed配opIdx0使direct handle立即SUCCESS。：[证据](https://github.com/ai-dynamo/nixl/blob/013c0533621771f0d8d6cb484e9ce0a30e6b9de5/src/api/device/gpu/impl/proxy/device_proxy_ring.cuh)，锚点：enqueue 59-115; pollXferStatus 123-136; proxy_protocol.h completion slot definition
- [code_verified] 本地VRAM descriptor发布direct pointers；没有可用pointer则保留proxy操作路径。：[证据](https://github.com/ai-dynamo/nixl/blob/013c0533621771f0d8d6cb484e9ce0a30e6b9de5/src/utils/device/proxy/proxy_memview_manager.cpp)，锚点：prepLocal and createView
- [code_verified] 远端直访取决于rkey地址解析是否成功，不能把NVLink拓扑等同于所有项可直接访问。：[证据](https://github.com/ai-dynamo/nixl/blob/013c0533621771f0d8d6cb484e9ce0a30e6b9de5/src/plugins/ucx/ucx_proxy_engine.cpp)，锚点：ucp_rkey_ptr remote pointer resolution
- [unverified] 作者说明CPU proxy与kernel的等待环；单次2×4 GB200性能数字位于自动生成段，原始测量链未独立确认，不能据此宣称加速。：[证据](https://github.com/ai-dynamo/nixl/pull/2701)，锚点：What/Why and How; auto-generated Performance block

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-5ec3a635715fa5d24c:end -->
