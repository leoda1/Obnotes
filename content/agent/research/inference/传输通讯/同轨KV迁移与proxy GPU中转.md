<!-- fetch-tech:evidence-1ec9e2c5fd656a2c1f:begin -->
## 2026-10-28 · [TransferEngine] Add PXN: same-rail KV cache transfer via local proxy GPU

来源：[原文](https://github.com/kvcache-ai/Mooncake/pull/4898) | 原始日期：2026-10-23T11:53:40Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-10-28|2026-10-28]]

### 问题与结论

Mooncake PR #4898 在 Classic Transfer Engine 的 RDMA 发送侧增加本地 proxy GPU 中转。目标不是提高单条 400Gb/s 链路的理论带宽，而是把本来要经过共享 spine 的跨 rail KV 流量改为同轨发送，减轻共享网络上的拥塞和 PFC 扩散风险。

截至本次采集，该 PR 仍为 **open**，不能当成已发布版本功能。已核对实际 diff 和 head `196e3ac7e029a6b6fd4440c96becea9a44a1452b` 的实现；本机没有执行 NVIDIA/RDMA 性能测试。

### 技术实现

#### 路由与分段

`PxnPlanAndPack` 先检查回退条件：重试请求、`MC_WITHOUT_PXN=1` 和 READ 操作直接进入 bypass。它根据远端 buffer 的 GPU 属性、推荐设备和远端 NIC 名称寻找本地同轨 NIC，再结合源 GPU 与本地 NIC 的拓扑关系选 proxy GPU。不存在合适映射、rail 暂停、源或目的不是 GPU buffer 时，不强行使用 PXN。

请求按远端和本地注册 buffer 边界切段，避免一个 slice 使用错误的 MR/rkey。每段继续按 `slice_size` 和 `fragment_limit` 拆分；以 CopyWorker 汇集待 copy 的连续范围，再通过 shell slice 进入 worker shard。分片键为 `(target_id * 10007 + peer_device_id + src_gpu_id) % worker_count`，这里解决的是发起线程到 dispatcher 的并发归属，不是网络层的多路径负载均衡。每个发起线程的 `per_shard` scratch 使用 `thread_local`，避免不同 submitter 互相覆盖。

#### 两段异步传输与两个完成条件

第一段是源 GPU 到本地 proxy GPU 的异步复制；第二段才是从 proxy buffer 发起的 RDMA。dispatcher 把请求放入 slot，copy backend 提交后记录 CUDA event。`PxnDispatcherProcessAllSlots` 只有在 `cudaEventQuery` 成功后，才把 RDMA slice 的 `source_addr` 改成 `proxy_pool_base + slot_idx * slot_size + offset`，并把 source lkey 改成 proxy pool 的 MR，再放进常规发送队列。

关键不变量是 **copy 完成不等于 slot 可复用**。`pxnSliceCompletion` 对 CopyWorker 的 RDMA 子 slice 做原子引用计数；最后一个子 slice 完成后，才唤醒同一 slot 的下一个 cascade worker，或者释放 `pxn_used`。任务释放另有 `pxn_task_refcount`，防止还被任务持有的 CopyWorker 提前回到对象池。

相邻步骤的时间关系可以用下面的分析式表示，而非作者实测公式：

$$T_{relay}\approx T_{queue}+T_{copy}(B)+T_{event}+T_{rdma}(B).$$

其中 B 为分块字节数。流水线稳定后，吞吐上限由 copy 与网络两段较慢者以及 slot 并发共同约束，不能把两段带宽直接相加。收益成立的关键是节省跨 rail 拥塞等待足以抵消额外 copy 和排队。

默认 slot 大小 1024KB，每 worker 16 个 slot；参数分别为 `MC_PXN_SLOT_SIZE_KB` 和 `MC_PXN_SLOT_COUNT_PER_WORKER`。较大的 slot/更多 slot 会增加 staging 显存，并不必然改善 TTFT 尾部。

### 调用逻辑

```text
RdmaTransport 提交请求
  └─ PxnPlanAndPack()
       ├─ READ / 重试 / 无可用 proxy → bypass 原传输路径
       └─ buffer 分段、CopyWorker 打包
            └─ PxnRouteSlicesToShards() → dispatcher shard queue
                 └─ PxnRunDispatcherOnce()
                      ├─ PxnSubmitPendingWorkers() → 领取 staging slot
                      ├─ PxnSubmitBatchMultiEvent() → GPU 间异步 copy + event
                      └─ 后续轮询 cudaEventQuery() 成功
                           └─ 替换 source_addr/lkey → 常规 RDMA 发送队列
                                └─ CQ 完成 → pxnSliceCompletion()
                                     ├─ 尚有子 slice → 不复用 slot
                                     └─ 最后一个完成 → 唤醒 cascade / 释放 slot
```

### 证据与实验

源码锚点：`pxn_runtime_manager.cpp` 的 480 行起为规划，708 行起为 shard 路由，893 行附近检查 copy event，965 行起为 dispatcher；`pxn_slice_completion.cpp` 24–62 行处理 slot 的完成与复用。永久链接见文末证据列表。

设计文档报告同一 SGLang 服务比较：请求率 10 req/s、最大并发 64、成功请求 100；Mean TTFT 从 1365.68ms 降至 1184.27ms，P99 TTFT 从 1529.34ms 降至 1454.31ms。它同时报告 P99 ITL 从 13.43ms 降至 11.8ms。这些都是 **作者报告**，不是本机复现；文档没有完整交代 GPU 型号、模型、精度、输入长度分布和所有并行参数，不能据此推导普遍收益。

文档给出 P 侧 PP4/TP2/DP2、D 侧 PP1/TP8/DP8 的示例拓扑以及 400Gb/s NIC，用来说明 fan-in 与同轨路径；不要把该示例直接当成完整 benchmark 配置。PR 说明 hardware-free 单测覆盖规划/shard，并声称双机 RoCE 与服务压力测试；测试证据的可信程度与本地独立复现应分开。

### 适用性与局限

对 DeepSeek/Kimi/GLM 的适用性首先取决于上层是否通过此 Classic TE RDMA 路径传输 KV，而不是模型名称。MLA 压缩缓存会改变 B 和传输频率，PP/TP/DP 异构会改变 rail 映射；不能把一种模型的分块和拓扑结果直接移植。

构建要求 `USE_CUDA=ON` 与 `USE_PXN=ON`；PR 明确要求 NVLink、本机 nvidia_peermem、proxy GPU 的 GDR 能力及跨节点一致的 NIC 名称。READ 分支不做该 proxy WRITE 中转。默认构建关闭 PXN，TENT 路径也不能因同属 Mooncake 就视为自动受益。

### 待验证

- 在相同 release 基线、模型、GPU/NIC/交换网络上比较跨 rail 字节、PFC pause、队列等待、copy event 等待和 TTFT/ITL 分位数。
- 分别观察大块吞吐与小块高并发；对 slot 数、slot 大小、dispatcher 分片做敏感性测试。
- 模拟 CQ 失败、rail 暂停、任务取消与 CopyWorker 跨任务持有，核对无提前复用或悬挂。
- 与现有 Starbridge 同轨/relay 方案比较路径、生命周期和可观测性；此处仅建立研究联系，不改已有笔记。

### 研究判断

同轨 KV 迁移可以把跨机网络拓扑问题转换为机内 NVLink copy 加同轨 RDMA，但必须分别处理 **copy ready、RDMA complete、task ownership**。中转 buffer 的生命期不能只依赖 CUDA event。Mooncake PXN 的实现以 slot/cascade 和两类引用计数保存这三个边界，值得作为跨轨 relay 的设计对照。

研究和复现应把“少走 spine”与“提高 NIC 带宽”区分开：该路径的潜在收益来自降低拥塞和尾延迟，代价是 staging 显存、额外 copy、队列调度及错误恢复复杂度。对 PD 的价值需结合 KV 布局、分块和并行映射评估，不能仅按模型标签推断。

### 可追溯证据
- [code_verified] WRITE 规划同轨 proxy 路径，copy event 完成后才把 RDMA source 改为 staging buffer。：[证据](https://github.com/kvcache-ai/Mooncake/blob/196e3ac7e029a6b6fd4440c96becea9a44a1452b/mooncake-transfer-engine/src/transport/rdma_transport/pxn/pxn_runtime_manager.cpp#L480)，锚点：PxnPlanAndPack L480; PxnRouteSlicesToShards L708; event query L893
- [code_verified] 最后一个 RDMA 子 slice 完成才释放/级联 slot；task ownership 单独计数。：[证据](https://github.com/kvcache-ai/Mooncake/blob/196e3ac7e029a6b6fd4440c96becea9a44a1452b/mooncake-transfer-engine/src/transport/rdma_transport/pxn/pxn_slice_completion.cpp#L24)，锚点：pxnSliceCompletion L24-L62; pxnFreeTaskCws L68
- [author_reported] 作者报告 TTFT/ITL 改善，但完整 GPU/模型/长度设置缺失，不能泛化。：[证据](https://github.com/kvcache-ai/Mooncake/blob/196e3ac7e029a6b6fd4440c96becea9a44a1452b/docs/source/design/transfer-engine/rdma-pxn-samerail-send.md)，锚点：TTFT performance comparison table

### 本地图片
![[agent/research/assets/images/614e6b05e76516cc/518b2a6724e1145b6bc0.png]]

PXN disabled：未启用 PXN 的跨 rail fan-in；官方设计图。（[原始来源](https://github.com/kvcache-ai/Mooncake/pull/4898)）

![[agent/research/assets/images/614e6b05e76516cc/d6c9c5fefa4f9311dd90.png]]

PXN enabled：本地 proxy GPU 中转后同轨发送；官方设计图，不是本机实测。（[原始来源](https://github.com/kvcache-ai/Mooncake/pull/4898)）
<!-- fetch-tech:evidence-1ec9e2c5fd656a2c1f:end -->
