# NCCL集合算法的成本校准与消息尺寸交叉点

<!-- fetch-tech:evidence-32d4e5928e3faa8f67:begin -->
## 2026-11-29 · Raise NVLS AllReduce latency on 8-GPU Hopper

来源：[原文](https://github.com/NVIDIA/nccl/pull/2665) | 原始日期：2026-11-28T03:40:50Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-29|2026-11-29]]

### 问题与结论

NCCL #2665 于 2026-11-28 创建，今天仍 open，固定 head `3349c679edee6277f125a4faa6922deadef89c89`、base `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`。已读完整单文件7行变动，以及 NVLS 资格、基础常数、通用时间模型和候选选择上下文。

单节点8张 Hopper 的 half/bf16/float AllReduce，旧模型过早选择 NVLS，而实际中等消息区间 Ring 更快。补丁给符合条件的 NVLS **预测延迟加50微秒**，使作者测试中的切换点从1.5 MiB移到20.5 MiB。它不改 NVLS kernel，不在 GPU 上 sleep，也不是硬编码“所有20 MiB以下都用Ring”的分支。

这是有明确边界的经验校准：H100/H200不少尺寸改善，但 bf16/half 的几个 Ring 台阶点仍退化1–3%左右，切换后也有 Ring 仍更快的区间。不能把几个代表尺寸的吞吐提升当成所有大模型或 PD 集群的收益。

### 技术实现

#### 先满足资格，再调整候选成本

`ncclTuningNvlsModelInit` 只启用受支持的算法/协议组合，NVLS 为 Simple；单节点 NVLS_TREE 不启用。模拟时还检查带宽项、`nvlsSupport`、rank/arity 和跨节点 CollNet 资格。

补丁位于 `ncclTuningNvlsModelSim` 返回 `timeUs` 之前，条件同时要求：`algo==NVLS`、`func==AllReduce`、`nNodes==1`、`localRanks==8`、非MNNVL、计算能力索引为Hopper、dtype为Float16/Bfloat16/Float32。计算能力索引来自 communicator 的 `minCompCap`；它不是逐台按H100/H200产品名识别，异构同组场景没有实验支持。

校准只作用于局部 `lat`，不修改 communicator 的共享常数，也不改变带宽 `bw`。因此静态 TUNING 常数表仍可能打印旧的25微秒；判断最终行为应看具体消息尺寸的算法/协议选择日志。整数、double、FP8、其他GPU数、跨节点、MNNVL、AllGather/ReduceScatter和NVLS_TREE不命中新增分支。

#### 时间模型如何让交叉点后移

`ncclTuningGetTime` 使用 `lat*latCount + nBytes/(1000*bw)`，lat单位微秒、bw单位GB/s；这三种dtype的precision_ratio为1。Ring 的 `latCount=numPipeOps`，其他算法为 `ceil(numPipeOps/NCCL_MAX_DEV_WORK_BATCH_COLLS)`。因此新成本增量是 `50*latCount`，不是所有group形状都固定加50。

单操作的简化对照：作者旧表 Ring/LL128 为40.6微秒/189.3GB/s，NVLS/Simple为25微秒/272GB/s；补丁将后者lat变为75。忽略其他选择、通道和协议台阶，两条直线相交于

`nBytes ≈ (75−40.6)*1000 / (1/189.3−1/272) ≈ 21.4 MB ≈ 20.4 MiB`。

这解释为何512 KiB扫描出现20.5 MiB切换，却不是给应用推导出的普适阈值。Ring LL→LL128、channel数、不同dtype和实际设备噪声让曲线不光滑，单个常数无法拟合所有局部台阶。

`ncclTuningComputeAllTunings` 按 mask 枚举有效候选，调用模型模拟；插件存在时可改写通用cost table；`ncclTuningSelectBestTuning` 优先使用正的 `selectionTimeUs`，否则使用 `timeUs` 选择最小成本，再决定channels。外部tuner、强制算法/协议、symmetric路径都应单独看，不能只凭这7行判断最终一定选Ring。

### 调用逻辑

```text
ncclTuningCompute(input)
  └─ ncclTuningComputeAllTunings()
       └─ 遍历 tuningMask 中的候选
            └─ ncclTuningComputeTuning()
                 └─ ncclTuningCostModelSimModel()
                      └─ NVLS/Simple → ncclTuningNvlsModelSim()
                           ├─ 检查NVLS支持与拓扑资格
                           ├─ 读取lat/bw；特定8-rank Hopper AllReduce → lat += 50
                           └─ ncclTuningGetTime() → 模拟timeUs
  ├─ 如有tuner插件，可改写cost table
  ├─ ncclTuningSelectBestTuning() → 最小selectionTimeUs/timeUs
  └─ ncclTuningGetChannels() → 把算法/协议/通道返回执行规划
实际collective提交
  └─ 继续执行所选原kernel；本补丁不新增GPU等待或网络同步
```

### 证据与实验

代码锚点：`src/tuning/nvls.cc:123–174`（资格与新增lat）、`tuning_general.cc:28–40,58–72`（minCompCap和时间模型）、`cost_model.cc:159–169,264–267,514–542`（常数与模型分发）、`tuning.cc:126–172,180–240`（枚举、插件与选优）。PR没有新增仓库内测试，数据来自作者附带 nccl-tests 记录。

主要设置：8×H200 SXM，driver580.196.07、CUDA13.0、nccl-tests2.22.0，一线程一卡，base/patch按轮换顺序各3次中位数；half/bf16/float SUM，warmup10、迭代50。粗扫1–128 MiB、因子2，有/无Graph（`-G20`）；细扫1–32 MiB、步长512 KiB，有/无Graph（`-G5`）。性能扫关闭数据检查，作者另外用 `-c1` 扫all dtype/op并报告wrong=0；不是用未检查的数据替代正确性验证。

| 条件 | 作者结果 | 解读 |
| --- | --- | --- |
| H200 float、2 MiB、Graph | main38.51→patch34.04微秒；强制Ring34.05、NVLS38.59 | 选择更合适的原算法，未提高NVLS自身带宽 |
| H200、38个选择改变的尺寸 | float总时间下降8.7–8.8%；bf16/half下降7.2–7.3% | 这是等权消息尺寸扫描汇总，不是模型流量加权吞吐 |
| H200 bf16/half局部区间 | 3、7、7.5 MiB有1.1–3.2%回退，最多约2.4微秒 | Ring自身存在不连续台阶，不能只展示2/4/8/16 MiB |
| H100同配置3轮 | float扫描总时间下降5.9–6.6%；bf16/half4.1–4.9% | 14.5–16 MiB等位置仍有1.1–3.0%回退 |
| H200切到NVLS后的20.5 MiB | 强制Ring仍快5.7–6.4% | 阈值保留了H100折中，不是逐点最优 |

在1 MiB等两端选择完全相同的控制点，作者仍报告个别不明原因波动；dev分支和部分dtype/op仅单次测试，不能与主3轮结果同权看待。测量命令的 `1M`/`512K` 为二进制尺寸，PR文字称MB，本笔记据实际字节数使用MiB。

相关 #2664 是另一项“允许浮点Avg进入NVLS”的提案。当前本基线Avg仍走Ring，#2665的选择对照没有证明两项补丁叠加后的行为。没有目标模型、请求长度/并发、跨机PD测量，也没有GPU实验本机复现。无关键原图，代码调用图和限定条件表足以表达本次机制。

### 适用性与局限

对DeepSeek/Kimi/GLM的意义是按真实AllReduce消息分布检查引擎内部TP/attention归约成本；它不影响所有MoE all-to-all，也不改变P→D KV RDMA。适用前要确认单节点8-rank Hopper、dtype、实际NCCL版本、注册/symmetric模式及是否有tuner插件。

与 [[agent/research/inference/传输通讯/NCCL任务分桶顺序与symmetric回退调优|任务分桶与symmetric回退]] 关联：输入group与候选集合影响成本选择，但这里不调整任务顺序。对多GPU服务，更应采集真实 `numPipeOps` 和尺寸直方图后评估，不能把nccl-tests的等权尺寸平均直接转成TTFT/TPOT收益。

### 待验证

- 目标模型记录P、D各自AllReduce的字节数、dtype、group大小、算法/协议/通道，再按流量加权计算收益与回退。
- 重测3/7/7.5、14.5–16、20.5–24.5 MiB附近细分区间，包含Graph、注册及插件选择；避免只测2的幂。
- 核对#2664叠加后的Avg数值和成本模型，保留未改动的FP8、double、整数与跨节点对照。
- 验证长期混合负载下的P95/P99和SM竞争，新增常数只是独占节点拟合，不是在线自适应算法。

### 可追溯证据
- [code_verified] 仅单节点8本地rank、非MNNVL、Hopper索引、half/bf16/float、NVLS AllReduce调整局部预测lat。：[证据](https://github.com/NVIDIA/nccl/blob/3349c679edee6277f125a4faa6922deadef89c89/src/tuning/nvls.cc#L123-L174)，锚点：ncclTuningNvlsModelSim
- [code_verified] 架构索引取minCompCap；预测时间包括latCount和字节/带宽项，新代价不是所有group固定50us。：[证据](https://github.com/NVIDIA/nccl/blob/3349c679edee6277f125a4faa6922deadef89c89/src/tuning/tuning_general.cc#L28-L72)，锚点：ncclTuningGetCompCapIndex, ncclTuningGetTime
- [code_verified] 按mask枚举有效候选并取最小预测成本，插件可改表，阈值是模型交叉结果而非硬编码。：[证据](https://github.com/NVIDIA/nccl/blob/3349c679edee6277f125a4faa6922deadef89c89/src/tuning/tuning.cc#L126-L240)，锚点：ComputeAllTunings, SelectBestTuning, tuner getCollInfo
- [author_reported] 作者细扫显示整体时间改善及部分bf16/half尺寸回退；非目标模型或PD端到端证据。：[证据](https://github.com/NVIDIA/nccl/pull/2665)，锚点：Performance Impact; H200/H100 3-round rotating nccl-tests sweep

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-32d4e5928e3faa8f67:end -->

<!-- fetch-tech:evidence-ab844727d178604660:begin -->
## 2026-12-06 · Cache symmetric LSA CTA selections

来源：[原文](https://github.com/NVIDIA/nccl/pull/2666) | 原始日期：2026-11-28T04:05:52Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-06|2026-12-06]]

### 问题与结论
NCCL 提议按 communicator 缓存对称 collective 的 CTA 选择；重复形状可跳过搜索，1 MiB out-of-place AllReduce 仍有回退。

### 技术实现
确定 CTA 范围后，按字节数、kernel、操作、类型、归约方式、count、nWorks、inPlace、上下界及二次幂偏好查缓存。普通命中复用 CTA 数和两个估算时间；未命中枚举合法 CTA，并在容差内选择较少的 CTA。模式 2 在命中时仍重算并比对。

### 调用逻辑
```text
ncclSymkLsaModel
  ├─ 最终 CTA 上下界 → selection cache key
  ├─ 普通命中 → 返回缓存的 nBlocks、timeUs、selectionTimeUs
  └─ 未命中或验证模式 → evaluateLsaEstimate → 选 CTA → 插入或核对
```

### 证据与实验
作者在 CPU 对照 1,234,800 个输入，每个调用两遍。完整键与原模型结果一致；刻意漏掉 inPlace 时出现 12,670 次不匹配。八张 H200 的较早版本测量中，1 MiB 非原地 AllReduce 中位从 13.04 到 13.52 µs。 [固定版本源码](https://github.com/NVIDIA/nccl/blob/3ac62db57ab88c37660b4cf8d5fce541eaab437e/src/tuning/sym_model/lsa.cc#L78-L145)

### 适用性与局限
同形状反复出现的解码 collective 可能受益。真实请求的形状分布、通信器复用率与缓存未命中成本都会改变净收益，尚无目标模型端到端数据。

### 待验证
在相同 head 对照缓存关闭、开启和校验三种模式，区分 host enqueue 与 GPU 完成时间。 本次关键证据以代码与数字呈现，未发现需要下载的原图。

### 可追溯证据
- [code_verified] 确定 CTA 范围后，按字节数、kernel、操作、类型、归约方式、count、nWorks、inPlace、上下界及二次幂偏好查缓存。普通命中复用 CTA 数和两个估算时间；未命中枚举合法 CTA，并在容差内选择较少的 CTA。模式 2 在命中时仍重算并比对。：[证据](https://github.com/NVIDIA/nccl/blob/3ac62db57ab88c37660b4cf8d5fce541eaab437e/src/tuning/sym_model/lsa.cc#L78-L145)，锚点：src/tuning/sym_model/lsa.cc L78-L145
- [author_reported] 作者在 CPU 对照 1,234,800 个输入，每个调用两遍。完整键与原模型结果一致；刻意漏掉 inPlace 时出现 12,670 次不匹配。八张 H200 的较早版本测量中，1 MiB 非原地 AllReduce 中位从 13.04 到 13.52 µs。：[证据](https://github.com/NVIDIA/nccl/pull/2666)，锚点：PR 实验说明

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-ab844727d178604660:end -->
