# NCCL提交阶段的Graph状态复用

<!-- fetch-tech:evidence-abde535105e90f23a8:begin -->
## 2026-11-21 · Reuse planner capture state in collective enqueue

来源：[原文](https://github.com/NVIDIA/nccl/pull/2613) | 原始日期：2026-11-16T12:45:20Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-21|2026-11-21]]

### 问题与结论

2026-11-21补读NCCL #2613，原始2026-11-16，当前open。固定head `a24c40b8170da2a2d175450d9202eeac1ed1802b`、base `557c67718198c8203774f5becd601739b5f73c6a`。完整单文件diff与enqueue/group上下文已核。

legacy kernel collective enqueue原本每次额外查询CUDA capture，而planner已在group首次见到stream时查询。补丁删除重复查询；AlltoAll/Gather/Scatter在降成P2P tasks之前，先把stream登记进planner，从其capture状态决定user-buffer registration资格。

节省的是host提交开销，不是网络带宽或GPU collective数学。作者一CPU线程驱动两张A10时grouped调用约省0.1us/rank-call，一进程一卡对照2.484→2.480us，几乎没有收益。真实DeepSeek/Kimi/GLM部署是否进入该legacy分支、是否CPU受限必须先测。

### 技术实现

#### 生命周期限定在group内

`ncclPlannerSetCapturingGraph`先看streamRecent，再查group内streams链表；新stream才调用`ncclCudaGetCapturingGraph`。若已有stream，要求capture graph相同，拒绝captured/eager混合或不同graph。命中旧stream复用已有结果，非永久缓存CUDA stream状态。

`ncclGroupCommJoin`首次task join会push memScoped并重置planner，保留peer/RMA queue长期资源；`ncclGroupCommLeave`最后task leave再pop scoped内存。补丁先join再读取planner是必要顺序，避免使用上组残留状态。错误清理也重置planner。这里登记stream不等于注册用户buffer或MR。

#### 降P2P前的capture状态

非symmetric AlltoAll/Gather/Scatter先join，再`ncclPlannerSetCapturingGraph`，然后读取captured。AlltoAll的allowUB仍为`captured || (sendLocalValid && recvLocalValid)`；Gather/Scatter在这段用captured。之后各P2P append会再次调用planner helper，但同group同stream已经命中，不需再次CUDA查询。AllReduce等普通collective继续在原collTaskAppend中登记；强制symmetric AlltoAll也走collTaskAppend。

`taskAppend`入口若`ncclCommEnqueueRearch(comm)`且非`cudaStreamPerThread`，直接走rawTaskAppend，此处legacy改动不会执行。单rank、空collective、CE和RMA路径也不能统称都省一次查询。PR正确性测试显式关闭ENQUEUE_REARCH以覆盖改动，性能表称默认选择；这需要实际部署版本/路径计数佐证，不能从环境默认值推定所有通信都受益。

#### 完成协议保持原有依赖

host省查询不省GPU等待。既有launch preparation让launchStream等待其他user streams与内部device/host工作；launch结束后finishedEvent用于其余user streams等待，并推进内部strong stream/launch order。补丁没有修改这些event或Graph依赖，不能把CPU调用返回解释为数据已经完成。

### 调用逻辑

```text
ncclEnqueueCheck(info)
  ├─ 内部group start + communicator/参数检查
  └─ taskAppend()
       ├─ rearch且非per-thread stream → rawTaskAppend（本补丁外）
       └─ legacy kernel collective
            ├─ AlltoAll/Gather/Scatter降P2P前
            │    ├─ ncclGroupCommJoin → 首次join重置planner
            │    ├─ ncclPlannerSetCapturingGraph
            │    │    ├─ 新stream → CUDA查询 + 同graph校验
            │    │    └─ 已见stream → 复用group内状态
            │    └─ captured决定allowUB → p2pTaskAppend
            └─ 普通/symmetric collective → collTaskAppend → 同planner登记
group end / 既有launch链
  ├─ launchStream等待user/device/host依赖
  ├─ kernel提交 → finishedEvent关联完成
  └─ 其他user streams等待完成；最后leave释放group scoped状态
```

此图保留改动相关调用及已读event上下文，不表示审计了NCCL所有transport/proxy。

### 证据与实验

固定[enqueue.cc](https://github.com/NVIDIA/nccl/blob/a24c40b8170da2a2d175450d9202eeac1ed1802b/src/enqueue/enqueue.cc)：L2619 planner helper、L2650 P2P、L2746 collective、L3415 taskAppend、L3493新调用。固定[group.h](https://github.com/NVIDIA/nccl/blob/a24c40b8170da2a2d175450d9202eeac1ed1802b/src/include/group.h) L82 join及L132 leave；`group.cc`错误清理与enqueue launch前后event上下文。

作者微测：两张PCIe A10、CUDA13.0、GCC11、SM86全部kernel、WERROR=1；一个绑核CPU线程控制两rank非阻塞stream。每样本每rank256次FP32 AllReduce，3 warmup、17 measured，baseline/patched/patched/baseline交错；取两个process median的median除512 rank calls。输出检查不在计时内。

| payload/rank，group调用数 | host含group end，us/rank call | wall到双stream同步 |
| --- | --- | --- |
| 1KiB，8 | 1.476→1.378 | 1.516→1.417 |
| 1KiB，32 | 0.823→0.723 | 0.925→0.856 |
| 16KiB，1 | 7.080→7.087 | 7.119→7.125 |
| 64KiB，32 | 0.848→0.753 | 2.671→2.661 |

一进程一卡grouped1KiB控制实验2.484→2.480us/rank-call。存在基本不变或略退结果，不能只摘CPU列最大改善作模型加速。

正确性作者报告320 cases（含before/after总数）：2A10 CUDA13.0为160，2RTX3080 CUDA13.1为80，跨两节点RTX3080/A10 NET/Socket为80。测试AllReduce/AlltoAll/Gather/Scatter、多eager streams、同Graph双stream三次不同输入replay、capture/eager混合拒绝、不同graph拒绝、cudaMalloc和ncclMemAlloc buffer。PR只改一个生产文件，没有随diff提交这些测试源或完整日志，所以这些结果仍为author_reported。本Mac未运行外部代码；没有关键原图。

### 适用性与局限

对目标模型的TP/EP通信，只在host提交CPU成为瓶颈且走legacy路径时有迁移价值；没有模型、prompt/batch、TP/EP规模、RDMA/NVLink集群性能验证。CUDA Graph replay一般不重新执行这里的CPU enqueue，不能把capture构建期省时当每次replay的收益。相关[[agent/research/inference/kernel计算/cuBLASLt工作区缓存的stream生命周期与设备隔离|stream生命周期与缓存]]讨论的是显存回收，本项仅capture查询缓存，边界不同。

### 待验证

- 固定部署NCCL/engine版本，测实际legacy/rearch调用分布和CUDA query次数，再评估开销占比。
- 分开测eager提交、Graph capture构建、Graph replay、网络完成，保留一进程一卡和单线程多卡对照。
- 将作者回归转为可重跑固定测试，覆盖新stream、跨group状态重置、per-thread default stream、symmetric/CE分支与注册buffer。
- 在DeepSeek/Kimi/GLM真实通信消息分布下量TTFT/TPOT/CPU使用，不把0.1us推算成未经测量的吞吐收益。

### 可追溯证据
- [code_verified] 去掉legacy重复查询，AlltoAll/Gather/Scatter降P2P前读planner状态；rearch等分支不一概适用。：[证据](https://github.com/NVIDIA/nccl/blob/a24c40b8170da2a2d175450d9202eeac1ed1802b/src/enqueue/enqueue.cc)，锚点：L2619 planner、L3415 taskAppend、L3493提前登记，完整单文件diff及launch事件上下文
- [code_verified] 首次task join重置planner并push scoped状态，最后leave回收；是group内复用而非永久stream capture缓存。：[证据](https://github.com/NVIDIA/nccl/blob/a24c40b8170da2a2d175450d9202eeac1ed1802b/src/include/group.h)，锚点：L82 join与L132 leave；同SHA group.cc错误cleanup
- [author_reported] 2A10/PCIe/CUDA13单线程多卡grouped提交约省0.1us；一进程一卡2.484→2.480us；320case为作者报告，无随diff测试源。：[证据](https://github.com/NVIDIA/nccl/pull/2613)，锚点：Performance Impact及Correctness testing，base557c677

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-abde535105e90f23a8:end -->
