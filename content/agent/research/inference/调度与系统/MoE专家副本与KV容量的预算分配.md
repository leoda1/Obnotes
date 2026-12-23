# MoE专家副本与KV容量的预算分配

<!-- fetch-tech:evidence-18f660d411db1dc7f1:begin -->
## 2026-11-24 · CRAFT: Fine-Grained Cost-Aware Expert Replication For Efficient Mixture-of-Experts Serving

来源：[原文](https://proceedings.mlsys.org/paper_files/paper/2026/file/3a7f9e485845dac27423375c934cb4db-Paper-Conference.pdf) | 原始日期：2026-05-18 | 状态：published_mlsys26 | 日报：[[agent/research/weekly/2026-Q4#2026-11-24|2026-11-24]]

### 问题与结论

CRAFT 研究的是一个容易被忽视的 MoE 服务瓶颈：复制热门 expert 可以降低慢 rank 的等待，却同时挤占 KV cache，降低可同时容纳的请求数。只优化 expert load balancedness，可能得到更均衡、吞吐反而更低的系统。MLSys 2026 论文来自 Amazon（Santa Clara）和 University of Toronto，原始发表日期为 2026-05-18；本次属于未读论文补读，不是今日新论文。

论文把跨层复制改成受预算约束的分配：先估计每层增加副本的收益，再把有限副本留给收益高的层，并保持各 GPU 的总 expert 容量均衡。作者在 DeepSeek-R1 和 Kimi-K2 上报告了收益，但没有验证 PD 分离部署。更关键的是，公开 artifact 采用阈值启发式，只重放 CPU 上的路由负载；它不是论文预算 DP 或完整 SGLang serving 系统的直接开源复现。

### 技术实现

设第 l 层第 d 个 GPU 的 token 负载为 x[l,d]，该层均衡度为 B[l] = mean_d(x[l,d]) / max_d(x[l,d])，越接近 1 越均衡。它是 token 数代理，不直接包含跨节点字节数、GEMM shape、通信重叠和请求排队时间。论文使用实际 profiling 得到的逐批次、逐层、逐 expert 路由计数来重放候选布局，构造增加 c 个副本带来的收益 T[l,c]。

令 D 为 GPU 数，L 为 MoE 层数，R 为每 GPU 跨所有层的额外副本预算，总预算 r = R × D。各层从离散候选计数 C 中选一个 c[l]，满足 sum_l c[l] ≤ r，最大化 sum_l T[l,c[l]]。预算 DP 可写成 F(l,b) = max_c {F(l-1,b-c) + T[l,c]}。这里“最优”只针对离散选项和已估计的均衡度目标，不等价于全局最优 goodput，也不能把“副本数相等”无条件推广为异构精度和不同 expert 大小下的字节数相等。

确定各层的副本数量后，还要解决两个布局问题。先把每层 physical expert 的容量槽分配到 GPU，优先选择累计槽位最少的设备，平局时交错分布到不同节点；再在容量约束内将高负载 expert 放到低负载设备。这样避免某一 GPU 因权重过多而成为该 DP rank 的 KV 容量下限。论文图 7 给出了四层、四设备的说明性例子；它不是一个四 GPU 大模型实验。

公开代码固定在 `Accelsnow/CRAFT_core@968ecd9882d020e7c36471ff51368a9862aab2c0`，MIT 许可证。`craft_core.py` 有几处和论文部署必须分开理解：

- `craft_expert_replica_allocation()`（411-525 行）在 CPU 重放 `[0,4,8,16,32]` 个额外副本的候选，过滤掉总 token 负载低于平均值十分之一的批次；小批次 decode 分布可能因此被弱化。
- `compute_replicate_benefits()`（306-332 行）计算相对 placement-only 的单位副本均衡度收益；471-491 行用全局平均收益及其一半作阈值挑选各层副本，没有输入固定 r 后运行 MCKP DP。
- `round_final_alloc()`（335-369 行）向上补齐到 GPU 数的整数倍，优先给副本最少的层增加槽位。补齐后的方案不是严格固定内存上限的预算求解器。
- `run_bal_trials()`（207-303 行）调用 `eplb_craft.rebalance_experts()`，把每个 logical expert 的 token 数整除副本数后分摊。整除的余数没有在这条重放路径分配，低负载时均衡度估计可能受影响。`balancedness()` 给分子分母加 1e-5；零负载行也不能当成有实际有效工作量的高效率。
- `create_balanced_tensor_interleaved()`（121-177 行）实现容量槽分配；`eplb_craft.py` 的复制和贪心 placement 遵守容量并优先分散节点。`main()` 固定每节点 8 GPU。这里没有 GPU 通信计时、动态 KV admission 或线上权重迁移。

补充材料 Appendix E 明确说明公开 artifact 是启发式分配和 trace replay。上述差别是论文与公开产物的边界，不应把二者拼成一个已经可直接部署的系统。

### 调用逻辑

论文算法的数据流如下；DP 是论文步骤，不是公开仓库已有的函数：

```text
离线路由 profiling / 周期性路由计数
  └─ 对每层、每个候选复制数重放负载
       └─ 得到 T[l,c]：相对 placement-only 的均衡度收益
            └─ 选择额外预算 r = R × D
                 └─ MCKP 动态规划选择每层 c[l]
                      └─ 容量槽交错分配到 GPU / 节点
                           └─ 容量约束的 expert 贪心放置
                                └─ serving 框架更新权重和路由映射
                                     └─ 重新分配剩余 KV 容量并服务请求
```

公开 artifact 的实际调用链：

```text
main()：num_gpus = nodes × 8
  └─ craft_expert_replica_allocation()
       ├─ 读取路由 trace → 筛掉极低负载批次 → 放到 CPU
       ├─ 对 [0,4,8,16,32] 调 run_bal_trials()
       │    ├─ create_balanced_tensor_interleaved()
       │    ├─ eplb_craft.rebalance_experts()
       │    └─ token 计数整除分摊 → scatter 到 GPU 负载 → balancedness()
       ├─ compute_replicate_benefits() → 按阈值选各层副本数
       ├─ round_final_alloc() → 补齐总槽位
       └─ compute_craft_bal() → 输出布局和 replay 均衡度
            └─ 不包含 GPU serving、通信时序或在线迁移的执行
```

没有运行下载代码，也没有加载外部 pickle。调用图来自固定 SHA 的静态阅读。

### 证据与实验

已读官方主文 12 页、补充材料 6 页，以及上述两个实现文件。主文 §3.1、§4.2、§5.1-5.6、图 7-10 和补充 Appendix A/E 是主要证据。

| 条件 | 论文报告 |
| --- | --- |
| 模型 | BF16 DeepSeek-R1-671B：58 个 MoE 层、每层 256 experts；Kimi-K2-1000B：60 层、384 experts；top-8 routing |
| 硬件与网络 | AWS p4de.24xlarge，每节点 8×A100 80GB、节点内 NVLink，节点间 EFA |
| 软件与并行 | CUDA 12.8、NCCL 2.26.2、SGLang 0.4.8；DP、head TP attention、EP；PyTorch/NCCL P2P 实现动态 all-to-all；每节点作为 DP rank，未据此推造所有具体 TP/EP 维度 |
| 输入与负载 | 输入 chunk 4096、输出 256；混合 chunked prefill，动态 batch；每个 workload profiling 3000 batches，profiling 与评测样本分离；德文/中日文 PDF、Lambada、arXiv 数据 |
| 基线 | BASE 为只做 placement、不复制；EPLB 每 GPU 每 MoE 层一个副本，即总额外 58/60；CRA8 每 GPU 跨层共 8 个额外副本 |
| goodput 定义 | Poisson 请求到达下，TTFT 被排队主导之前的饱和拐点；不是固定 p99 TTFT/TPOT SLO 过滤后的统一指标 |

作者报告，在 8 节点/64 GPU 上，CRA8 相对 EPLB 的 goodput 平均为 R1 1.15×、Kimi-K2 1.12×，整体约 1.14×、最高 1.2×。TTFT 平均下降 29% 的比较对象是 BASE，不是 EPLB；EPLB 对 BASE 的 TTFT 改善约 30%，二者相近。对 Kimi 的 6 节点配置，EPLB 使 KV 容量减少 75%，goodput 平均比 BASE 低 46%；CRA8 只减少约 6% KV，goodput 为 BASE 的 1.14×。图 9 的两条曲线正说明均衡度继续升高时 goodput 可以回落。

初始化估计耗时约 10 秒为作者报告。负载变化实验使用约 1200 次迭代、约 20 分钟的合成混合 workload，在 600 次 warmup 后重平衡，主要观察 balancedness。论文关于在线无额外开销的表述，不能单独证明线上权重搬运、网络竞争和迁移尾延迟为零。补充伪代码还存在容量 C 的“base+replicas”标注与递推使用额外副本、层索引及 63/64 描述不完全一致的问题；实现预算 DP 前需要统一这些定义。

### 适用性与局限

已验证的模型范围来自论文 DeepSeek-R1/Kimi-K2；对 GLM 的 MoE 复制，以及 PD 分离后的独立 P/D expert 布局，只能作为迁移假设。P 侧大 token batch 更容易从负载均衡获益，D 侧 KV 容量和较小 batch 的影响不同，应该分别估计 T，而不是直接共享一套 CRA8 配置。视频 DiT 不应套用本论文的自回归 KV-budget 结论。

模型结构不改变，不需要重训；真正集成成本在 physical/logical expert 映射、按层不等容量、重平衡过程和 KV 预算联动。量化 expert 权重会改变复制成本，KV 量化也会改变“多一份 expert 换多少并发”的兑换率。可与 [[agent/research/inference/量化/Dense MLA的NVFP4 KV cache与FlashInfer Cake decode|NVFP4 KV 容量]] 和 [[agent/research/inference/调度与系统/MoE通信缓冲区的SP容量与Graph分桶|MoE 通信缓冲与 Graph 分桶]] 联合评估，不能把 token 均衡率直接当作加速比。

### 待验证

- 在 P/D 分离、真实 arrival trace 和长上下文上分别采样专家负载，保留小 decode batch；对照固定预算 DP、公开启发式、placement-only 和均匀 EPLB。
- 用字节预算替换副本计数预算，计入专家精度、每层尺寸、KV page、通信 workspace 和 CUDA Graph 保留空间。
- 补足重放的整数余数分配，量化其对小 batch balancedness 的误差；把最大 rank GEMM 时间与跨节点 token/字节数一起加入评估。
- 报告固定 p99 TTFT/TPOT SLO 下 goodput、GPU 成本、权重迁移尾延迟；分别测试 DeepSeek、Kimi、GLM，不能用论文平均值替代本机复现。

### 可追溯证据
- [author_reported] BF16 R1/Kimi-K2、AWS A100/EFA、SGLang0.4.8、4096/256负载下，CRA8减少副本占用；goodput是Poisson到达下饱和拐点，非固定p99 SLO。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/3a7f9e485845dac27423375c934cb4db-Paper-Conference.pdf)，锚点：§3.1, §4.2, §5.1-5.6; Figures 7-10
- [author_reported] 论文给出预算分配算法；公开artifact明确使用启发式而非DP，仅trace replay。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/3a7f9e485845dac27423375c934cb4db-Supplemental-Conference.pdf)，锚点：Appendix A.1-A.3 and E
- [code_verified] CPU重放、整数整除分摊、候选[0,4,8,16,32]、阈值选层及槽位向上补齐均可由固定代码核实，无固定预算DP实现。：[证据](https://github.com/Accelsnow/CRAFT_core/blob/968ecd9882d020e7c36471ff51368a9862aab2c0/craft_core.py)，锚点：run_bal_trials 207-303; compute_replicate_benefits 306-332; allocation 411-525
- [code_verified] 布局在GPU容量约束内复制、放置expert并分散节点；不包含完整GPU serving评测。：[证据](https://github.com/Accelsnow/CRAFT_core/blob/968ecd9882d020e7c36471ff51368a9862aab2c0/eplb_craft.py)，锚点：rebalance_experts and capacity-constrained placement

### 本地图片
![[agent/research/assets/images/9e0b0e8732698eb3/a1505c50bdf022ed1331.png]]

Figure 7, main paper p7：CRAFT 图7：四层四设备的算法示例，按收益分配副本再分配GPU容量；原图含完整图注，并非四GPU服务测试。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/3a7f9e485845dac27423375c934cb4db-Paper-Conference.pdf)）

![[agent/research/assets/images/9e0b0e8732698eb3/e0869e3ebdee3eb00828.png]]

Figure 9, main paper p10：CRAFT 图9：副本数提高时均衡度与goodput不单调一致；均相对BASE，红叉为EPLB，横轴对数刻度。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/3a7f9e485845dac27423375c934cb4db-Paper-Conference.pdf)）
<!-- fetch-tech:evidence-18f660d411db1dc7f1:end -->
