# MoE预填充的缓冲复用与TMA通信

<!-- fetch-tech:evidence-f5a71e2d4cfe2b8d7b:begin -->
## 2026-11-07 · SwiftEP: Accelerating MoE Inference with Buffer Fusion and TMA Offloading

来源：[原文](https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf) | 原始日期：未核实 | 状态：published_nsdi26 | 日报：[[agent/research/weekly/2026-Q4#2026-11-07|2026-11-07]]

### 问题与结论

2026-11-07 补读 SwiftEP 的 NSDI26 正式全文（会议2026-05-04至06，精确首发日未知），包括正文、实验与实现附录。腾讯、南京大学及未附属机构作者针对 MoE **prefill** 的 dispatch/combine，研究如何减少为搬运数据占用的 SM，并改善 NVLink 转发带宽。

其组合是 compute/communication buffer复用、RDMA multi-SGE、每channel独立QP、CUDA IPC peer映射，以及TMA执行NVLink push/pull。这里“zero-copy”消除的是计算buffer到通信staging的冗余搬运；TMA仍经shared memory staging，不代表数据完全不移动或不使用SM。

最有用的负面结果是：仅做RDMA buffer fusion，带宽可能下降最多85%；大注册区带来的MTT miss和碎片WQE抵消节省的拷贝。不能把单独融合当作一定更快的优化。

### 技术实现

#### 预注册buffer与最终位置

Sender预注册fused buffer，让attention直接产出待发token。token包含hidden、expert IDs、routing weights以及FP8 scales，原来需要SM gather到连续发送区。接收侧把NVLink receive buffer与MoE输入buffer合并，直接写最终布局。

这要求先知道不同source的token数。SwiftEP把notify改为在节点内广播完整token distribution，让sender计算每个receiver的最终地址。Combine沿用dispatch的fused布局；receiver已知道expert output地址，在数据ready之后pull并reduce。原文没有充分展开异常/取消时buffer回收状态机，不能把正常pipeline设计外推成失败安全契约。

#### Multi-SGE和多QP

一个WQE包含多个SGE，直接描述不连续hidden/scales等片段，RNIC DMA按列表搬运，减少逐片WQE发布成本。fused region更大，NIC MTT cache可能容纳不下；把不同communication channel绑定独立QP，以其他QP的DMA隐藏当前QP的地址翻译等待。

这是IBGDA路径和预注册内存布局的共同改动。论文讨论几百SGE以上可能出现PCIe头部开销反噬，多QP也会消耗NIC上下文；其4QP/peer、192并发QP估算依赖论文的expert规模，不能直接外推任意大集群。

#### TMA跨GPU与两种方向

用`cudaIpcGetMemHandle`分享预分配设备内存句柄，建立可访问的peer映射。Dispatch要等待跨节点RDMA到达，因此由forwarder push：global→shared TMA load完成，再shared→remote global store，经NVLink分发。Combine采用receiver pull：remote global→local shared，完成后TMA store-with-accumulate写local global，完成节点内归约再返还原sender。

动态shared memory按hidden大小对齐，避免一个token分成太多传输轮次；在multicast时先异步load大hidden，同时处理小scales/weights/indices的load/store，隐藏大load等待。TMA reduce若shared memory太小反而更慢，论文把容量与对齐作为单独消融。

与 [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|同轨KV中转]] 相比，这里是MoE token到expert的布局复用及节点内多播/归约，并非P→D KV迁移。二者都要求区分copy完成、远端可读和buffer可重用。

### 调用逻辑

论文算法图，CUDA IPC函数名来自论文，其余为操作阶段；未逐行核对tencent-zcopy分支：

```text
初始化：预注册 fused buffers + CUDA IPC peer mapping + channel/QP配置
  └─ 每个 MoE prefill microbatch
       ├─ notify广播token distribution -> 计算各receiver最终offset
       ├─ attention在fused send buffer产出hidden/scales/weights
       │    └─ multi-SGE WQE -> 多QP并行RDMA -> forwarder
       │         └─ 等RDMA数据ready -> TMA load到shared
       │              └─ 等load完成 -> TMA store至remote fused input
       ├─ experts计算，输出保留在fused布局
       └─ combine receiver pull
            ├─ 等expert outputs ready -> TMA从peer load
            ├─ 等load完成 -> store-with-accumulate节点内reduce
            └─ RDMA返回原source -> 跨节点结果归约 -> 下一层
```

TBO使另一个microbatch计算与上述通信重叠；论文没有给出全部stream/event实现，图中的wait是依赖要求，不虚构API。

### 证据与实验

§5/Fig7–12为buffer/SGE/QP；§6/Fig13–14为TMA；§8/Table1/Fig15–18为消融；§8.4为端到端；§9/Appendix B为限制。已下载Fig13–16原图。

| 层次 | 条件与结果（作者报告） |
| --- | --- |
| 通信微测 | 2/4节点，EP16/32，每节点8×H20，NVLink/NVSwitch双向900GB/s，每GPU一张双口2×200Gbps CX7、RoCEv2、TH5；OFED5.8-2.0.3.0 |
| Shape/精度 | 4096 tokens、hidden7168、top8；带宽图扫2K/4K/8K；FP8/BF16 dispatch、BF16 combine |
| SM占用 | 每GPU DeepEP24 SM，SwiftEP EP16为12、EP32为8；人工配置以饱和带宽，不是自动为所有shape最优 |
| 最高带宽增幅 | FP8 dispatch+101.8%、BF16 dispatch+107.5%、combine+119.7%；非模型端到端倍数 |
| 端到端 | DeepSeek-R1，EP16、attention DP16、SGLang+TBO、FP8 dispatch、batch32，平均input1024、output1、context64K、prefill chunk32K；每GPU ITPS+21.2% |
| 硬件/版本限制 | §8.1另称端到端用了2节点、每节点8张更高算力Hopper，但未给具体SKU；完整CUDA/框架pin未列。引用[16]指向DeepEP初始commit `ebfe47e...`，不能据此声称优于2026年最新DeepEP |

没有独立的多token decode、TTFT tail或PD整链路SLO结果；输出1只隔离prefill。论文给出的最大理论算法带宽忽略拥塞与SM限制，算法带宽也不等于一张NIC线速。

### 适用性与局限

DeepSeek-R1 prefill有直接实验；Kimi/GLM的MoE可借鉴buffer所有权和TBO资源划分，但需确认top-k、hidden、scale layout、expert放置和最终token排列。不能从R1结果推断KDA/DSA差异下的端到端收益。

推理可跨层复用同一buffer；训练需保存激活做backward，必须多buffer交替注册。当前研究不针对网络拥塞控制，也不是NCCL allreduce替代品。TMA仍需要发起线程、SMEM及同步，释放的SM是否转化为吞吐取决于TBO/compute瓶颈。

### 待验证

- 固定SwiftEP公开分支SHA及DeepEP基线，追dispatch/combine真实barrier、buffer ownership和在飞失败清理。
- 分别测RBF、NBF、SGE数、QP数、TMA与SM预算，避免将融合的退化隐藏在总收益中。
- 在真实P池用DeepSeek/Kimi/GLM记录TTFT p50/p99和SLO goodput；区分EP通信与P→D KV传输。
- 对无tokens、热点expert、动态batch和并发microbatch核对notify offsets及buffer复用，当前Mac未运行任何外部GPU代码。

### 可追溯证据
- [author_reported] 预注册fused buffer、notify全分布、multi-SGE与多QP，CUDA IPC映射后TMA push multicast/pull reduce。：[证据](https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf)，锚点：§5–7，Fig7–14，PDF7–10页；Appendix B
- [author_reported] H20通信微测EP16/32、FP8/BF16；R1端到端EP16/attentionDP16、batch32、均长1024/output1；融合/naive TMA存在退化，不能外推现代DeepEP或decode。：[证据](https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf)，锚点：§8/Table1/Fig15–18/§8.4，PDF11–12页；§9

### 本地图片
![[agent/research/assets/images/24cfd498a5fcd5a0/4fb82668baca637964e6.png]]

Fig13–14，PDF10页/正文1081页：SwiftEP原图：dispatch的TMA push、combine的pull reduce，以及大hidden load与小metadata传输重叠。（[原始来源](https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf)）

![[agent/research/assets/images/24cfd498a5fcd5a0/44bcaff07e6430ef4498.png]]

Fig15–16，PDF11页/正文1082页：SwiftEP原图：SM与带宽消融；RBF单独融合的下降说明节省copy不保证加速。（[原始来源](https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf)）
<!-- fetch-tech:evidence-f5a71e2d4cfe2b8d7b:end -->
