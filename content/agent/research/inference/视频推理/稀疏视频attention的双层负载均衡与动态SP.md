# 稀疏视频attention的双层负载均衡与动态SP

<!-- fetch-tech:evidence-e90e89587c151302fc:begin -->
## 2026-11-21 · db-SP: Accelerating Sparse Attention for Visual Generative Models with Dual-Balanced Sequence Parallelism

来源：[原文](https://proceedings.mlsys.org/paper_files/paper/2026/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf) | 原始日期：2026-05-18 | 状态：published_mlsys26 | 日报：[[agent/research/weekly/2026-Q4#2026-11-21|2026-11-21]]

### 问题与结论

2026-11-21补读清华电子系db-SP，正式发表于MLSys26，会议页标记2026-05-18；这是历史论文补读，不是今日新发表。完整15页含artifact appendix已读，图5/7、算法1和表2-6已视觉核对。

稀疏DiT使用Ulysses时各head的有效block数不同，使用Ring时每轮Q块与KV块组合的工作量也不同。db-SP先做head级再做block级均衡，结合数据原驻留位置和跨denoising step的计划复用，并按预测时延选择Ulysses/Ring组合。它保留块大小与稀疏mask，在执行分配上减少等待，不是进一步增加稀疏率或量化。

直接实验是Wan2.1-T2V-14B和CogVideoX1.5-5B，主要4/8张A800/H800，另有H100和两节点A100结果；没有MiniMax H3实验。作者称平均端到端约1.25倍，但跨节点样例仅1.10倍，不能将负载均衡比例当作服务加速比。

### 技术实现

#### 同步点决定不均衡指标

设GPU集合G，按同步点分成N个执行区间，`b[i,g]`是第i区间GPU g需计算的dense blocks数。论文定义：

```text
rho_s = sum_i max_g b[i,g] / (sum_i sum_g b[i,g] / |G|)
```

Ulysses主要在attention后all-to-all处同步；Ring每轮P2P交接同步，因此不能仅比较每张卡的总block数。rho_s是以block数估计的计算不均衡，不包括所有带宽、launch或mask生成成本；只有把每block成本近似视为相同，才可作理想均衡的速度上界。

#### head与block的两级分配

Head级按每head有效block数降序排序，再把下一个head分配给当前累计工作量最低的GPU。对动态mask先用旧计划评估当前rho_s；低于阈值P_s时复用，否则重排。论文举P_s=1.10时Wan50步仅5步需重新分配，正式实验默认则为1.05，两个数字不能混成同一配置。

Block级保持原始稀疏块粒度，例如64 token，不像把256块进一步均分成32 tile而损失kernel效率的策略。先跨head求和，按每个Q块对应的KV工作量排序并分给各GPU；类似地按KV块对应Q工作量分给Ring轮次。对原驻留GPU施加reward，减少为了均衡而产生的跨卡交换。先head后block的解耦依赖“另一级接近均衡”的经验假设，不是联合最优证明。

存在值得核实现的文档歧义：§4.2.2写原GPU累计量减去`R_b * 当前Q块的KV块数`，算法1第24行只写`sum - R_b`。本轮未审计仓库分配器，不选择其一当成确定实现。论文默认R_b=5，敏感性区间5-10；网络较慢时偏好更大reward，高稀疏不均衡时可降低reward/复用阈值。

#### 选择U×R并计入通信

对`p=U_x R_y`、`x*y=|G|`，论文模型为：

```text
Lcomp = Ldense / |G| * density + Llaunch
Lattn = (max(Lcomp, Lp2p(y))*(y-1) + Lcomp) * rho_s
Ltotal = Lall2all(x) + Lattn
```

all-to-all、P2P、dense计算及launch项由离线profiling拟合，网络/拓扑改变或拥塞后需要重新拟合。公式不是完整成本模拟器：没有显式展开所有reorder、mask计算和重分配项，应结合实测开销看预测误差。所有候选通信组预建，避免每层切换时重新建组；SP不改变权重驻留，故切换不必重新加载模型。预建的是候选布局对应组集合，不能把`log2(|G|)+1`种布局理解为只存在那么几个communicator。

实现说明使用PyTorch `index_select`和NCCL `all_to_all`完成重排和交换，集成xDiT/ParaAttention；本轮证据是论文，没有给这些抽象步骤编造实际源码函数或CUDA event名称。

### 调用逻辑

```text
初始化
  ├─ profile本机计算、all-to-all、Ring P2P与launch成本
  └─ 预建候选U_x R_y通信组
每层每denoising step的稀疏attention
  ├─ 获取既有mask → 统计head/block工作量
  ├─ 每候选布局生成计划
  │    ├─ head旧计划rho_s不超阈值 → 复用
  │    ├─ 否则head降序greedy分配
  │    └─ block带原驻留reward的greedy分配
  ├─ 预测计算/通信时延 → 选择布局与计划
  └─ head重排 → Ulysses all-to-all（若U>1）
       └─ block交换（若R>1）→ sparse attention
            ├─ Ring各轮：当前Q×KV计算与下一轮P2P重叠
            └─ 逆block交换 → 输出all-to-all → 恢复head顺序
```

此为论文算法流；通信重叠的stream和completion实现尚未逐行核验。计划复用只复用分配，不等于复用旧attention结果或跳过新mask的语义。

### 证据与实验

[正式全文](https://proceedings.mlsys.org/paper_files/paper/2026/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf)，§3指标、§4/算法1方法、§5实现、§6与表2-6实验，§7和附录A界定适用范围。全部性能为作者报告，本Mac未执行外部代码。

- 单节点：A800 80GB SXM4与H800 80GB、NVLink；CUDA12.1、PyTorch2.5.1、NCCL2.21.5。Wan生成81帧、CogVideo161帧，均50steps，论文写“1280P”，未给明确二维像素尺寸，不自行改成1280×720。latent token数分别21×3600=75600、21×4080=85680。精度、batch/concurrency、warmup/重复次数和clock设置未在主要setup完整披露。
- Mask：PAROAttention静态稀疏度0.414/0.683，以及SpargeAttn动态mask。图8原SpargeAttn backend只支持Ulysses；表4消融另修改kernel以提供log-sum-exp，才支持Ring，不能把二者当同一未经修改baseline。
- 两节点：每节点8张A100、跨节点200Gbps，PAROAttention；表2最佳固定U4R4端到端128s，db-SP116s（1.10倍），attention84.6→73.6s。NIC/具体拓扑、模型和稀疏率在该段未完整重列，复现需要补配置。U16R1受head数限制不可用。
- 表4动态消融：8×A100、Wan/SpargeAttn，固定U4R2端到端238s，均衡后214s，增加动态选择203s。相对最快未均衡U8R1的230s约1.13倍；不能只选最慢U1R8的306s宣传1.51倍。
- 表6典型8×A800/Wan/PARO：attention104.5→63.5s，但总延迟189→156s（1.21倍）。计划0.013s；head重排5.728s中2.860s重叠；block重排3.284s；跨GPU交换4.032s中2.026s重叠。开销未消失，也不能重复相减把重叠收益再加一次。

表3H800的8卡103s最佳固定布局→84s约1.23倍，而表内speedup写1.26倍（106/84）；说明表中倍数并非总是相对最快固定布局。优先保留原始延迟及明确baseline。导言把1.513不均衡例子归Wan，而表1归CogVideo；此处不沿用冲突归因。

论文侧重时延与均衡，没有完整报告视频质量/bitwise对照，不把重新排列的理论等价直接写成所有浮点归约结果不变。官方[代码仓库](https://github.com/thu-nics/db-SP)可访问；GitHub license元数据为null，根目录未见LICENSE。这里只确认公开代码入口，复用许可尚未核实。

### 适用性与局限

优先用于NVIDIA多卡、长sequence、足够多heads且有block-sparse mask的DiT。H3 VSA可作为迁移候选，但需处理多模态prefix、gate、valid mask和SP padding；该论文没有验证H3。对DeepSeek/Kimi/GLM autoregressive decode，少KV heads、短query与PD状态传输使条件不同，不直接套用1.25倍。与[[agent/research/inference/kernel计算/视频attention的稀疏与分级精度融合|单kernel稀疏分级精度]]及[[agent/research/inference/视频推理/H3投影共享量化与FA4调参缓存|H3共享量化]]是不同优化层，可组合但收益不能相乘。

### 待验证

- 固定官方repo SHA审计reward实际公式、每rank head数量约束、布局逆映射和planner数据传输成本；确认license。
- 对H3收集真实VSA mask与每轮block分布，先比较rho_s和通信占比，再决定是否接入。
- 在Blackwell/NVLink与跨机RDMA分别重拟合模型，测策略切换抖动、拥塞下选择误差及多请求吞吐。
- 固定同mask、同随机种子核图像/视频质量、输出误差、SP padding和Ring LSE合并；保留静态/动态backend差异。

### 可追溯证据
- [author_reported] 按同步区间定义不均衡，head后block贪心与预建通信组选择；reward正文和伪代码写法不同，未审实现解决歧义。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf)，锚点：§3-5、算法1、图5/7、式1-4；PDF第6-8页视觉核对
- [author_reported] Wan/CogVideo在A800/H800及补充H100/A100测试；两节点116s对最佳固定128s，H3未验证，精度/重复次数等未完整披露。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf)，锚点：§6、表2-6、§7及附录A；15页全文，关键表视觉核对
- [unverified] 官方代码可访问但license元数据null，根目录未见LICENSE；复用许可和源码实现尚未核实。：[证据](https://github.com/thu-nics/db-SP)，锚点：2026-11-21 repository metadata与根目录API

### 本地图片
![[agent/research/assets/images/8775bee107dcdc21/e52c7427457bdadea28d.png]]

Figure 5：db-SP原图5：head/block分配、时延预测选择及逆重排流程；PDF第6页裁取。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf)）

![[agent/research/assets/images/8775bee107dcdc21/cffe480953aedb1bb57e.png]]

Table 6：db-SP原表6：8A800/Wan/PARO的attention收益、重排/交换开销及总延迟；不要重复扣除overlapped时间。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf)）
<!-- fetch-tech:evidence-e90e89587c151302fc:end -->
