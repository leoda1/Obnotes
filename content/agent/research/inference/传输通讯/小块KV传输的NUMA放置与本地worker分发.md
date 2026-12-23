# 小块KV传输的NUMA放置与本地worker分发

<!-- fetch-tech:evidence-250852630c1fbe0130:begin -->
## 2026-11-12 · [TENT] Add configurable RDMA worker NUMA placement and local dispatch

来源：[原文](https://github.com/kvcache-ai/Mooncake/pull/5355) | 原始日期：2026-11-09T03:52:47Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-12|2026-11-12]]

### 问题与结论

2026-11-12补读Mooncake #5355（11月9日创建，当前open），固定head `3c20f23786768f7d44655dcf2ec6b7f0f8c32da3`，base `c5c7711ef48f36f390d1eee8013252af205a8279`。已读12文件变更中的全部文本、同SHA transport/workers上下文、原始CSV和PNG；二进制图片没有文本diff，已单独下载核对。

TENT小块RDMA频繁触碰CPU提交队列、完成和回收状态。该补丁增加worker NUMA放置与提交者本地worker选择，减少跨socket共享状态的潜在成本。**作者的71.8%/42.1%是非连续CPU-memory RDMA WRITE的两组独立对照，不是DeepSeek的PD吞吐，也不是GPU显存传输结果。** 二者不能叠乘。

这与 [[agent/research/inference/传输通讯/Mooncake EFA拓扑本地NIC注册与PD启动|EFA注册]] 不同：本条控制CPU worker执行位置和分发，前者控制设备buffer注册哪些NIC。它也不同于 [[agent/research/inference/传输通讯/KV向量传输的协作式proxy调度与MR生命周期|UCCL请求轮转]]，没有新增小请求优先级。

### 技术实现

#### 严格配置与CPU亲和性

新增`transports/rdma/workers/numa_nodes`默认`[]`，`prefer_local`默认false。单node应用全部worker，多node列表长度须等于`num_lanes`；重复node合法。`parseWorkerNumaConfig`直接读取JSON，拒绝字符串、浮点、负值、越界整数和非bool策略，避免普通`Config::get<T>`错误类型静默default。节点存在性在transport install、创建contexts前验证。

opt-in绑定使用`bindRdmaWorkerToNode`：取node CPU mask，与线程继承的affinity求交后`pthread_setaffinity_np`，不扩大taskset/cpuset。失败保留原affinity，node状态维持-1并打印warning；该worker仍可接global fallback。默认两个开关都不启用时沿用原`bindToSocket`，不能声称所有旧绑定行为都被修正。

worker成功后release-store `WorkerContext::numa_node`；submit端acquire-load。`Workers::start()`没有等待全部绑定完成的barrier，初始未发布worker不参与local集合，允许global fallback。配置在初始化读取，修改live Config不会自动重绑。

#### 每次提交采样局部性

`RdmaTransport::submitTransferTasks`每批调用`localSubmissionWorkers()`，由`SYS_getcpu`读取当前提交线程的NUMA node，收集成功绑定到同node的worker。thread-local caller id仅用于本批round-robin起点；局部集合不长期cache，下一批重新查询，因此提交线程跨NUMA迁移不会永久带着旧路由。

对于本批每个slice，`selectSubmissionWorker(sequence, worker_count, local_workers)`在local子集轮转；未知node/无本地worker回到全局轮转。这是采样快照：批处理中线程再次迁移不会立即刷新；也不是按负载动态选最空闲local worker。偏斜submitter会把工作集中到少数lane，可能造成吞吐或尾延迟回退。

请求仍按现有`planRdmaSlices`切片，再为每个worker聚链，`workers_->submit(list,i)`记录`owner_worker/counted_lane`、入priority queue并必要时唤醒线程。worker循环仍`asyncPostSend -> asyncPollCq`，闲置后condition_variable等待。重试/回收的显式owner路径未改，不把新local选择应用到已经在飞的slice。

### 调用逻辑

```text
RdmaTransport.install
  └─ convertConfToRdmaParams -> parseWorkerNumaConfig -> 节点可用性校验
       └─ Workers.start -> workerThread(id)
            ├─ node CPU mask ∩ inherited affinity -> 尝试绑定
            └─ 成功: numa_node.store(release)，失败保留-1

RdmaTransport.submitTransferTasks(batch, requests)
  ├─ localSubmissionWorkers -> SYS_getcpu + numa_node.load(acquire)
  ├─ planRdmaSlices -> 在local集合/全局集合round-robin分链
  └─ Workers.submit(list, explicit lane)
       ├─ 记录owner和inflight -> priority queue -> 必要时唤醒
       └─ workerThread: asyncPostSend -> asyncPollCq -> 原完成/重试路径
```

以上为固定源码链；提交成功不是远端数据已可消费，完成语义沿用原引擎，未从这个NUMA补丁证明全部RDMA故障路径。

### 证据与实验

代码锚点：`worker_numa.h`完整105行；`workers.cpp` L273-385初始化/提交、L1336-1404局部集合/worker；`rdma_transport.cpp` L256附近校验、L541-649切片分发。新测试覆盖格式拒绝、不可用节点、继承单CPU affinity、local子集/global fallback和发布状态；本Mac只静态阅读。

作者性能：node pair 100→099，NIC与payload均在NUMA0，**非连续CPU-memory WRITE**，每请求间隔64B；2 submitters、2 workers、2 data QPs、API batch64、总在飞batch window16、每QP depth512、64KiB slicing。每点3次，1s warmup、约5s测量含drain，计completed payload字节，服务器共享。没有报告可核对的CPU/NIC具体型号、驱动和网络拓扑，不据约378Gb/s平台推断400G硬件。

| 专项32KiB比较 | before median | after median | 作者增幅 |
| --- | ---: | ---: | ---: |
| submitters固定NUMA0，worker从默认改为全部NUMA0 | 165.44Gb/s | 284.24Gb/s | 71.8% |
| submitters/workers分布NUMA0/1，仅开启local dispatch | 168.80Gb/s | 239.83Gb/s | 42.1% |

专项区间分别163.99-171.02→279.13-288.34Gb/s、166.85-170.17→210.97-242.47Gb/s。原图CSV属于另一组13尺寸×4配置×3重复的156试验；其32KiB medians为154.977→284.237和174.054→254.926，不能拿专项倍率标在CSV线上。CSV的128KiB同NUMA/局部dispatch约377.803/377.829Gb/s，4MiB各路线接近，说明优化更针对小请求的host开销。原图带宽单位是Gb/s，非GB/s。

测试/测量基于patch叠在`5afbe8aa...`，不是今日base `c5c7711...`的直接A/B；作者称source/artifact SHA256核对、CUDA关闭的TENT/RDMA Release构建和68个CTest groups通过，另有30专项试验。最终payload/gaps/guards检查不能替代逐transfer epoch证明。没有真实目标模型、TP/EP/序列长度实验。

### 适用性与局限

DeepSeek/Kimi/GLM的PD如果经TENT提交大量小KV片段，可将本条作为CPU拓扑诊断方案。先看submitter、queue metadata、payload、NIC所在node，不能照抄node0。Classic TE/EFA配置不同，本PR只处理TENT RDMA worker。

该改动不增加链路带宽、不改QP数量或message格式，不改变completion协议；NVIDIA显存GPUDirect、Kimi混合状态和GLM indexer-cache迁移均未实测。跨socket收益的根因还需要cache-miss/remote-memory与CPU profile验证。

### 待验证

- 真实1P1D固定请求尺寸分布，对比默认、绑定、local dispatch，分别测host CPU、post、poll、reclaim、TTFT/P99。
- 记录CPU/NIC型号与cpuset、payload page placement，覆蓋node不连续、绑定失败、启动期间和提交线程迁移。
- 对偏斜submitter与少数local lanes测队列堆积，必要时单独比较load-aware策略，不能假设local永远最优。
- 在今日head重测CUDA/GPUDirect与CPU路径，保持QP、batch/window、bytes统计一致，和UCCL轮转/EFA注册收益分开归因。

### 可追溯证据
- [code_verified] 严格配置、affinity交集和local子集轮转；失败不扩大taskset，fallback保留。：[证据](https://github.com/kvcache-ai/Mooncake/blob/3c20f23786768f7d44655dcf2ec6b7f0f8c32da3/mooncake-transfer-engine/tent/include/tent/transport/rdma/worker_numa.h)，锚点：parseWorkerNumaConfig / selectSubmissionWorker / bindRdmaWorkerToNode，完整105行
- [code_verified] binding release/acquire发布，每批重新采样NUMA，分链显式提交；不改原completion/retry协议。：[证据](https://github.com/kvcache-ai/Mooncake/blob/3c20f23786768f7d44655dcf2ec6b7f0f8c32da3/mooncake-transfer-engine/tent/src/transport/rdma/workers.cpp#L1336)，锚点：L273-385 start/submit；L1336-1404 local选择/worker；rdma_transport.cpp L541-649
- [author_reported] CPU-memory非连续WRITE、2submitter/worker/QP、batch64/window16/depth512；专项与156-run sweep独立，非GPU/模型实验。：[证据](https://github.com/kvcache-ai/Mooncake/pull/5355)，锚点：Performance专项表及同SHA config/figures/numa-throughput.csv

### 本地图片
![[agent/research/assets/images/9a6d064d9ca5a143/8b86f45eb5570b418127.png]]

NUMA吞吐原图：作者13尺寸×4配置×3次原始扫点图。单位Gb/s，阴影为min-max；与正文32KiB专项是独立实验系列。（[原始来源](https://github.com/kvcache-ai/Mooncake/blob/3c20f23786768f7d44655dcf2ec6b7f0f8c32da3/mooncake-transfer-engine/tent/config/figures/numa-throughput.png)）
<!-- fetch-tech:evidence-250852630c1fbe0130:end -->
