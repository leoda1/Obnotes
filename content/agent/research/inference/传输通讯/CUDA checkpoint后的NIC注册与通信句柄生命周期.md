# CUDA checkpoint后的NIC注册与通信句柄生命周期

<!-- fetch-tech:evidence-a4b90f45f4e49ba849:begin -->
## 2026-11-08 · net: release NIC registrations on ncclCommSuspend, restore them on resume (CUDA checkpoint over IB/GDR)

来源：[原文](https://github.com/NVIDIA/nccl/pull/2530) | 原始日期：2026-10-29T02:26:29Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-08|2026-11-08]]

### 问题与结论

2026-11-08 补读 NCCL #2530，原始PR日期2026-10-29，当前open。完整9文件diff及固定head `15295c7041a1279e080687a77b541de83e687d0e` 的reg、NET proxy、mem_manager与IB收发上下文已核对。

问题是 **相同虚拟地址不等于相同物理页，更不等于NIC注册仍有效**。CUDA checkpoint恢复时buffer VA保持，但物理页可能更换；原来的DMA-BUF MR继续pin旧页，GPU与NIC访问不同数据，导致错误或hang，也阻碍释放显存。只重注册connection buffer还不够，CUDA Graph关联的user buffer也要处理。

PR在suspend/resume中增加NET proxy注册管理：内部IB保留mhandle/ibv_mr对象地址，替换底层注册handle与keys；其他plugin只重建connection buffer注册；device-API连接被跳过。它是未合入方案，不是通用checkpoint支持已经完成。

### 技术实现

#### 顺序和所有权

`ncclCommMemSuspend`先`cudaDeviceSynchronize`和全rank bootstrap barrier，再`ncclTransportNetRegs(comm,false)`，然后才unmap peer imports和释放/备份本地内存。Resume完成本地内存映射/数据恢复后先重注册NET，再进入resume barrier、后续peer handle交换。

`ncclTransportNetRegs`遍历已连接channel/peer/send-recv，针对NET发送blocking proxy消息。`proxyProgressAsync`按`proxySuspendRegs/proxyResumeRegs`可选回调派发；这不是在每次data-plane send上插入重新注册。

内部IB的`netMoveRegs`同时扫描protocol buffer的mhandles和`connection->proxyMemHandleQueue`。后者覆盖通过连接注册的用户buffer，遗漏它会出现eager正确、graph replay仍错的情况。所有调用方必须遵守无在飞使用的suspend阶段边界；本次静态阅读不证明与另一个仍活动communicator并用安全。

#### Park与恢复保持对象地址

`ncclIbMrMove`在设备MR cache mutex下找到slot。slot新增原始cuda/dmabuf/dataDirect/access等信息；Host MR不动，`parked`避免同一MR被重复移动。

Suspend先创建对齐host placeholder页的临时MR，随后交换原MR与临时MR的`handle/lkey/rkey`，注销tmp所持的旧GPU注册。Resume按保存的addr/page长度/access重新申请DMA-BUF或普通注册，再交换回同一MR对象地址。维持的是应用看到的handle对象identity，不是key数值不变。

`reg.cc`的refs用于MR注册cache共享计数；**它不是按communicator的park引用计数**。第一个comm suspend就可能park一个被其他comm共享的MR，作者也将这一点列为open question。注册失败、交换后deregister失败等部分成功状态的恢复仍需故障注入审查，不能因重复调用的正常路径是no-op就称事务性恢复。

#### 为何不重新建连接

核对`net_ib/p2p.cc`：send request创建时从mrs读取lkey（L358–360），recv构造CTS FIFO时填当前rkeys（L545–561），send使用peer本次CTS里的rkey。由既有逐操作协议传播新keys，通常不需要额外连接握手；这不表示remote key永远不变。

device API已有handle副本在GPU，PR直接跳过这些连接。其他net plugin的fallback只处理protocol buffers，没有内部IB的user registration原地移动能力，因此不能声明所有plugin/CUDA graph组合都修复。

### 调用逻辑

```text
应用协调停止使用 communicator
  └─ ncclCommMemSuspend()
       ├─ cudaDeviceSynchronize -> bootstrapBarrier
       └─ ncclTransportNetRegs(false)
            └─ blocking proxy SuspendRegs -> send/recvProxySuspendRegs
                 ├─ internal IB: netMoveRegs
                 │    ├─ protocol mhandles + user proxyMemHandleQueue
                 │    └─ ncclIbMrMove -> host placeholder -> swap keys -> dereg旧页
                 ├─ other plugin: dereg protocol buffers
                 └─ device API: skip
       └─ unmap / offload / release -> CUDA checkpoint（由外部协调）

恢复物理页及本地数据
  └─ ncclCommMemResume()
       ├─ ncclTransportNetRegs(true) -> 按当前物理页重建MR并原地替换
       ├─ resume barrier -> 既有peer映射恢复
       └─ 新collective/graph replay -> 逐操作读取lkey与CTS rkey
```

### 证据与实验

固定代码：`src/mem_manager.cc` L418–443、L672–679；`src/transport/net.cc` L2104–2192；`src/transport/net_ib/reg.cc` L10–136、L171–203；`src/transport/net_ib/p2p.cc` L358–360、L545–561。PR没有新增GPU测试文件，以下均来自作者报告，Mac未执行外部代码。

| 测量 | 条件与边界 |
| --- | --- |
| NET/IB checkpoint | 2节点×4GB300，driver610.43.02，RoCE mlx5_bond_0，GDRDMA，MNNVL=0，NCCL2.30.7上运行同diff；all_gather/all_gatherv/all_reduce/reduce_scatterv，256–4M elements，eager与graph |
| 对照 | stock恢复hang/错；只重建connection MR时graph在1M/4M仍错；作者称完整方案各shape正确，checkpoint期间每GPU约3MiB |
| MNNVL | 依赖另两个PR #2533/#2534及driver workaround；这不是本PR NET路径的独立验证 |
| 模型报告 | DeepSeek-V4.1-Flash DP8/EP8、MNNVL、3 runs/7 sleep-wake cycles、gsm8k1319题并发64，作者报告accuracy0.895–0.911；该结果主要覆盖伴随MNNVL修复，不能归因本PR的IB MR改动 |
| 尚缺 | 当前master全矩阵、其他provider/plugin、共享comm生命周期、失败恢复、真实在线PD TTFT/TPOT；模型精度/长度未给出，不补猜 |

### 适用性与局限

对DeepSeek/Kimi/GLM的P或D池休眠、恢复和弹性部署都值得检查，但只有实际走NET/IB注册buffer的组合才由本路径处理；持续运行而未checkpoint的正常推理不是加速对象。NIXL/Mooncake各自的MR不由NCCL自动修复。可与 [[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|KV传输完成与释放]] 对照生命周期。

补充图来自已读NVIDIA 2025-09-05内存共享文章，仅解释VA到CPU/GPU物理内存映射。该文章是GH200/Llama容量演示，不是本PR、NIC MR或PD性能证明；C2C一致性也不自动刷新NIC注册。代码和模型权重的许可/加载条件另行核验。

### 待验证

- 多communicator共享MR时按owner引用追踪park/restore，验证一个comm睡眠不破坏另一个活动comm。
- 在支持的libibverbs/provider上验证原地交换不破坏provider私有状态及查询/注销行为。
- 注入reg/dereg/恢复barrier失败，检查已park与未park槽的可恢复性和阻止继续提交的状态。
- 分开复现NET/IB与MNNVL、device API与host proxy，保持同版driver/插件/graph注册条件，报告恢复时间而非只报睡眠显存。

### 可追溯证据
- [code_verified] park到host placeholder，恢复按当前物理页重注册，交换handle/lkey/rkey保留对象地址；parked非按comm计数。：[证据](https://github.com/NVIDIA/nccl/blob/15295c7041a1279e080687a77b541de83e687d0e/src/transport/net_ib/reg.cc#L79)，锚点：ncclIbMrMove L79–136；cache refs L171–203
- [code_verified] 内部IB处理protocol与user队列，其他plugin仅buffer注册；device API跳过，重注册在resume barrier前。：[证据](https://github.com/NVIDIA/nccl/blob/15295c7041a1279e080687a77b541de83e687d0e/src/transport/net.cc#L2104)，锚点：netMoveRegs / proxySuspendRegs / ncclTransportNetRegs L2104–2192；mem_manager L418/672
- [code_verified] 逐操作读取当前MR keys，由CTS携带远端rkey，非key永不变化。：[证据](https://github.com/NVIDIA/nccl/blob/15295c7041a1279e080687a77b541de83e687d0e/src/transport/net_ib/p2p.cc#L358)，锚点：send lkey L358–360；recv CTS rkey L545–561
- [author_reported] 2节点×4GB300 checkpoint eager/graph对照为作者实验；DeepSeek端到端主要走MNNVL伴随补丁，不归因本PR NET路径。：[证据](https://github.com/NVIDIA/nccl/pull/2530)，锚点：Testing / Driver issue / Open questions；本次保存API正文

### 本地图片
![[agent/research/assets/images/4cce62c10cef6395/7d008dd6ddf53a708121.webp]]

补充背景 Fig1（NVIDIA 2025-09-05）：NVIDIA地址映射背景图：CPU/GPU物理内存共享地址空间；不表示NIC注册随物理页迁移自动更新，也不是NCCL2530性能证据。（[原始来源](https://developer.nvidia.com/blog/accelerate-large-scale-llm-inference-and-kv-cache-offload-with-cpu-gpu-memory-sharing/)）
<!-- fetch-tech:evidence-a4b90f45f4e49ba849:end -->
