# 视频attention的稀疏与分级精度融合

<!-- fetch-tech:evidence-1f5c733feba484a3f1:begin -->
## 2026-10-28 · Triage: Skip, Skim, or Refine Attention Tiles in Video Diffusion Transformers

来源：[原文](https://arxiv.org/abs/2610.35706) | 原始日期：2026-10-26T16:29:36Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-10-28|2026-10-28]]

### 问题与结论

Triage 将视频 DiT 的 attention tile 分为 skip、skim、refine 三档，用同一个 FP4 fused kernel 执行。核心不是把所有保留块统一降精度，而是按“追加计算能消除多少输出误差”分配预算。该论文为 arXiv 预印本 v1（原始提交时间 2026-10-26T16:29:36Z，北京时间 10 月 27 日），本次没有核实顶会录用，不应因使用 ICML 模板就标成 ICML 论文。

已阅读方法、kernel、实验设置和关键结果；本次未确认公开实现仓库，下面的执行链是论文数据流，不伪造函数/API 名称。适用硬件证据是 RTX Blackwell `sm_120`，不是通用 CUDA 卡上即插即用。

### 技术实现

#### Tile 对齐聚类与路由

对每个 head 分别构建 query/key 的 PDDP 分裂树，沿主方向分割相似 token，切点对齐块大小。query cluster 为 128 token，key cluster 为 64；两个连续 key cluster 合成一个 128-key tile。这样统计量可近似 tile，而无需实际复制整个 token 排列；预处理通过索引访问 token。

设 tile t 的近似输出误差为 E_t(k)，档位代价为 c(k)，每行 tile 数为 N_t，计算价格为 pi。路由使用目标：

$$
\min_{k_t}\sum_t\left(E_t(k_t)+\pi\frac{c(k_t)}{N_t}\right).
$$

代价分别是 skip=0、skim=1、refine=3；该“0”是相对于 tile 乘法的建模值，不代表跳过块没有统计和 virtual tile 开销。误差估计为 `mass × (normalizer loss + value shift) × head weight`，同时考虑 softmax 分母损失与 value 分布变化，不仅按 attention mass 排序。论文固定 skim/skip 误差比 alpha=0.22、refine 代价 3，主要调节 pi；这些是假设和经验标定，不是误差上界。

#### Skip 不是直接丢弃

跳过的 64-key cluster 用 mean key/value 表示。若 cluster 大小为 n，则把均值 key 的 logit 加上 `ln(n)`，使其对 softmax 分母与加权 value 的贡献等价于 n 份相同均值。对实际保留的 tile，virtual mean 对应 logit 设为负无穷，避免重复计数。所有贡献进入同一 online softmax。

#### Refine 仍走 FP4

先把每个操作数拆成 NVFP4 主值和量化残差：`X ≈ g(X_hi + X_lo)`。refine 的 QK 乘法保留三项：

$$
QK^T\approx g_Qg_K(Q_{hi}K_{hi}^T+Q_{lo}K_{hi}^T+Q_{hi}K_{lo}^T),
$$

丢弃二阶残差 `Q_lo K_lo^T`；PV 同理。g 是共享的 2 的幂缩放，P 的残差在寄存器中生成。它不把精确 BF16 当成免费 fallback，而是用三次 FP4 product 换取精度，避免额外 BF16 kernel、输出重读写和合并 pass。

实现采用 CUTLASS CuTe DSL，128×128 tile，1 个 producer warp 通过 TMA 加载，8 个 MMA warp 执行乘法。producer 只为 refine 块加载额外残差。persistent kernel 根据保留/refine tile 数估计 query block 代价，以 largest-first snake order 分配 CTA，缓解路由产生的负载不均衡。

### 调用逻辑

```text
每次视频 self-attention（论文数据流；非已核实的源码函数）
  └─ 周期性更新 Q/K 的 tile-aligned 聚类树
       └─ 统计均值/方差/协方差 + smoothing + NVFP4 量化
            └─ router 生成每 tile 的 skip / skim / refine map
                 └─ 单一 persistent attention kernel
                      ├─ skip → mean K/V + ln(cluster_size) 的 virtual tile
                      ├─ skim → 一份 NVFP4 主值 product
                      └─ refine → 主值 + 两个单残差 product
                           └─ 同一 online softmax 累加 → 输出
```

### 证据与实验

作者评估四个视频 DiT、三个家族、五种设置：RTX 5090 32GB 上的 Wan2.2-TI2V-5B 720p 与 HunyuanVideo 540p（后者 FP8 权重）；RTX PRO 6000 96GB 上的 Wan2.2-T2V-A14B、HunyuanVideo 720p 与 LTX-2.5。软件为 SGLang Diffusion 0.5.20、PyTorch 2.13、CUDA 13.0、Ubuntu 24.04。

基线是 dense FlashAttention-2，另比较 Sol-Attn、SVG-EAR、SageAttention3、SpargeAttn。所有方法前 20% step 和第一个 transformer block 保留 dense；不是每步每层都稀疏。50 个 prompt 或 image-prompt pair、固定 seed，指标包含 PSNR/SSIM/LPIPS 对 dense 输出的保真度及五维 VBench 均值。

论文报告 attention call 加速 4.1–8.6 倍，端到端最高 2.32 倍。HunyuanVideo 540p 的表格中，pi=0.3 时端到端为 2.32 倍、PSNR 34.46dB；这些是作者报告，不是本机实测。attention kernel 加速不能当成整模型加速，PSNR 更接近 dense 输出也不等价于所有生成质量均提升。

关键证据：第 5 节公式 (3)–(6)，第 6 节公式 (7)–(10)，第 7.1 节设置、Table 1/附录 Table 4，以及 Figure 5 的系统图。

### 适用性与局限

直接实验证据覆盖 Wan/Hunyuan/LTX，不包含 H3，不能宣称已适配 H3。H3 是 packed multimodal single-stream，不能不加区分地对音频、参考内容和视觉 token 使用相同稀疏规则。迁移时必须检查 mask、RoPE、模态边界、head 维度、图捕获和 token 重排的约束。

sm_120 的 FP4/TMA kernel 不保证在 H100 或数据中心 Blackwell 上可直接复用。它优化 DiT 每步 attention，不是文本 P→D 的 KV 迁移；分布式 SP 的通信量是否下降，需要看稀疏路由是否真正作用到跨卡交换，而不只是本地 MMA。

### 待验证

- 核实论文代码是否发布、许可证与固定 commit，验证 kernel 的 tile load 和 residual 精度路径。
- 在目标硬件和模型上分别量化 clustering、routing、quantization、attention、SP collective 的时间。
- 对 H3 用模态边界和 native sparse pattern 做对照，先测输出稳定性再评估加速，不直接覆盖官方 attention。
- 检查失败案例、长视频误差积累以及 sparse step 选择，而非只保留最高 speedup。

### 研究判断

视频 attention 的“稀疏”和“低精度”不应独立地统一配置：tile 的贡献与近似误差不同，计算预算更适合按边际误差收益分配。Triage 提供三档路线：mean virtual tiles、NVFP4 主值、NVFP4 主值加单残差修正，并通过同一 online softmax 避免额外合并。

长期比较维度应包括路由成本、tile 对齐、残差精度、CTA 负载均衡、保留 dense 的步层比例，以及实际端到端而非 kernel speedup。向 H3 迁移仍是待验证方向，因为 packed 音视频 token、mask 和位置编码可能改变假设；也需要另测 SP 通信是否真的减少。

### 可追溯证据
- [author_reported] 根据 block 统计量预测误差，以边际收益分配 skip/skim/refine。：[证据](https://arxiv.org/html/2610.35706v1#S5)，锚点：Section 5, equations 3-6
- [author_reported] mean virtual tiles 和三个 FP4 product 的残差修正在一次 kernel 中执行。：[证据](https://arxiv.org/html/2610.35706v1#S6)，锚点：Section 6, equations 7-10
- [author_reported] 实验限于列出的 RTX Blackwell 视频模型设置，未验证 H3。：[证据](https://arxiv.org/html/2610.35706v1#S7)，锚点：Section 7.1; Table 1 and Appendix Table 4

### 本地图片
![[agent/research/assets/images/5d10016a668d5e3f/47d83d6c9e4d9083245f.png]]

Figure 5：Triage 的 planning 与单 kernel 三档执行总览；论文原图。（[原始来源](https://arxiv.org/html/2610.35706v1#S3.F5)）
<!-- fetch-tech:evidence-1f5c733feba484a3f1:end -->

<!-- fetch-tech:evidence-894b516cb6ea4920b1:begin -->
## 2026-11-28 · JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention

来源：[原文](https://arxiv.org/abs/2611.33268) | 原始日期：2026-11-24T18:59:48Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-28|2026-11-28]]

### 问题与结论

JetDiffusion 是 2026-11-24 首次提交的 arXiv v1 预印本，今天读完 37 页 PDF（正文、实验、附录），未核实顶会录用。它把 VSA 的 cube 级稀疏选择与低精度细粒度 attention 融合，再以分阶段训练适应稀疏、NVFP4 和三步生成。与本主题此前的 Triage 相比，它保留 coarse 全局支路、训练固定 top-k 路由下的量化细支路；不是将 Triage 的 skip/skim/refine 三档换名字。

最值得保留的结论有两点：**稀疏后 pooling、量化和 packing 的非矩阵成本决定低比特收益；273× 是多项流水线改动相对外推 BF16 基线的端到端比值，不能叫 attention 加速。** GB300 最快路径甚至使用 FP4 QK + FP8 PV，而非两次乘法都 FP4。

公开状态另行核对：论文项目仓库 `memset0/JetDiffusion` 固定 SHA `3ed73573d5a43a8f52b2e76cd7e32ba825e5ccca` 的 README 仍写“Code and models coming soon”，GitHub license 字段为 null。今天未确认发布的 JetDiffusion checkpoint 或许可证；HF 搜索无结果仅是搜索结果，不证明任何地方都无发布。基座 `Wan-AI/Wan2.1-T2V-14B` 的公开模型卡标 Apache-2.0，不能据此替 JetDiffusion 新代码/权重授权。

### 技术实现

#### 共享 cube 路由，保留 coarse 全局信息

令 N 个 token 的 Q/K/V 各为 N×d，按时空相邻位置分成 B 个 cube。均值得到 Q̄/K̄/V̄，计算 `A=Q̄K̄ᵀ/√d`、`T=softmax(A)`、`O_c=T V̄`。给定稀疏率 s，每个 query cube 选择 `k=max(1, ceil((1-s)B))` 个 key cube，同 cube 的所有 query token 共享选择，不先计算 N×N 的 dense attention。

fine 支路只遍历选中的 cube pair，QK 乘法用量化操作数，softmax 保持高精度，再以量化 P/V 计算 `O_f`。输出 `O=O_f+g⊙broadcast(O_c)`，g 是可学习逐元素门控；90% sparse 并不表示丢掉其余 90% 信息，因为 coarse 支路仍含所有 cube 的均值交互，也不表示端到端 FLOP/时间正好减至十分之一。

反向保持 forward 的 top-k 集合，使用 STE。P 量化后，常用的 FlashAttention softmax 梯度修正不能直接从真实前向 `P_hat V_hat` 推出：训练额外保存 `O_f_aux=P V_hat`，P 为未舍入概率；重算 P 仍使用同一量化 Q/K。论文的 fake/real quant 对照只是 Figure 9 的一组视频视觉比较，不能称为所有输入逐位等价。

#### 优化的是整次 operator，不只是 MMA

pooling 与 input quantization 共用一次 Q/K/V 加载，同时产出未量化 routing 输入和 packed 低精度操作数，减少重复读。90% 稀疏时主乘法已缩小，这类全 token 的固定开销占比更大。

RTX 5090 路径的 QK/PV 均用 NVFP4；GB300 最快配置是 QK NVFP4、PV FP8，原因是 FP4 P packing 和 scale 搬运可抵消低比特矩阵吞吐优势。对 FP4 PV 变体，作者利用 exp 单调性先在 score 域求 group max，把 rescale 合入 exp，softmax 分母仍累计未舍入值，避免单独的 reciprocal/rescale pass。没有公开 kernel 代码，无法确认精确寄存器布局、异步 barrier 或 launch API，下面只画论文数据流。

#### 稠密量化预热，再稀疏三步适配

直接叠加 NVFP4 与 step distillation 的质量缺口，用三阶段处理：先让 dense NVFP4 student 在相同 teacher layer 输入上做 layer reconstruction，teacher 输入 stop-gradient；再开启稀疏，以缓存 teacher PF-ODE 轨迹的三步 endpoint loss 加 reconstruction 等权正则训练；最后 DMD refine。第一阶段不是让 student 自身误差逐层累积后再追 teacher 的隐藏状态。

附录参数：teacher 48 steps、flow shift 8；两个初始化阶段各 500 updates，有效 batch 16、LR 1e-5；稀疏初始化 λ=1。DMD student timesteps 为 1000/941/800，generator/critic LR 为 2e-6/4e-7，无 EMA；1.3B 训练 1000 iterations、更新比 1:5，14B 为 200 iterations、1:1。不要把单次训练配方实验解读为 QAD 普遍劣于 reconstruction。

### 调用逻辑

```text
训练（论文算法，尚无已核实的实现 API）
  ├─ 缓存 teacher PF-ODE 轨迹及层输入
  ├─ dense NVFP4 student ← 相同 teacher 输入上的 layer reconstruction
  ├─ sparse student ← 三步 ODE endpoint + 等权 reconstruction
  └─ DMD refine → 三步视频模型
推理中的每次 VSQA
  └─ 加载 Q/K/V，融合 pooling + quantization
       ├─ cube Q̄/K̄ → coarse scores → fixed top-k key cubes
       │    └─ 全 cube softmax × V̄ → O_c
       └─ 所选 cube pair 的低精度 QK
            └─ 高精度 softmax → P packing/scaling
                 └─ PV：RTX5090 NVFP4 / GB300 最快配置 FP8
                      └─ O_f + learned gate × broadcast(O_c)
三次 DiT forward + decoder → 视频（计时主配置使用 TAEHV）
```

### 证据与实验

#### 模型与质量条件

Wan2.1-1.3B 为 61 帧 448×896，14B 为 77 帧 768×1280；cube 分别为 128（4×4×8）/256（4×8×8）token，默认稀疏率 90%。主 VBench 使用 946 prompts、16 维、版本 `45e79ec`，AVoCaDO 替代 Tag2Text scene scorer，无 prompt extension。主质量评估保留原 Wan VAE，base 50-step UniPC、CFG5、shift3/5；student 三步 DMD、CFG1、shift8，五个生成 seed 42–46。它们是生成随机种子，不是五次独立训练复现。

14B pooled Total 从 81.82 到 84.06，不代表每维都改善：background consistency 97.80→95.51，motion smoothness 98.69→97.63。附录人工偏好计平局半票，相对 Wan 为 49%、LightWan 为 48.5%、TurboDiffusion 为 67.5%，并用了中心裁剪/帧裁剪，不能概括成全面超过各基线。完整训练硬件规模和软件版本矩阵仍未明确。

#### 分清 attention、DiT 与完整流水线

| 对照 | 作者报告 | 条件及不能推出的结论 |
| --- | --- | --- |
| RTX5090 14B 单 attention | FA2 562 ms → VSQA 19.7 ms，28.5× | Table 7/Figure 6；不是整模型速度 |
| GB300 14B 单 attention | FA4 79.44 ms → 9.98 ms，约 8× | 最快 VSQA 使用 FP4 QK/FP8 PV |
| GB300 固定稀疏布局逐项比较 | sparse BF16 13.88 → 混合低精度 10.46 → 融合预处理 9.98 ms | Table 2；prep 1.20→0.73 ms 只带来全 operator 约 1.05× |
| RTX5090 14B 全流水线 | 3177 s → 11.64 s，273× | Table 20；前者 BF16 外推，后者实测，且同时换步数、CFG、精度、decoder |
| GB300 14B 全流水线 | 488.97 s → 4.11 s，119× | 两端实测，仍包含 50步CFG→三步及 decoder 更换 |
| 同三步、TAEHV、14B尺寸 | Turbo 27.33 / LightWan 12.28 / Jet 11.60 s | Table 22；约 2.36× / 1.06×，不能写成对同类系统 273× |

RTX5090 的 BF16 14B 超过 32GB：Table 7 多方法 DiT 对比采用 CPU offload；Table 8/16/20 的 BF16 pipeline 则由较少层 DiT 外推再加非 DiT 实测，不能混为同一个基线。Table 20 的逐步链为估算 3177→1591（去 CFG）→100（三 forward）→34.68（VSQA）→15.29（NVFP4 linear 估算；实测 15.64）→11.64（TAEHV 实测）。保留相同 Wan decoder 的 203× 仍依赖外推 BF16 分母。

Table 22 在 RTX5090 上 warmup 一次后取三次中位数，固定 77 帧 768×1280、三步；LightWan 来自 Wan2.2 且采用人工选定三步 schedule，并非完全相同模型。Table 23 同设定仅 seed42，Total Jet83.78/LightWan83.63/Turbo80.16；前两者差距不支持统计显著优势。

还有明确负例：Table 17 的短序列中 VSQA 比 dense BF16 慢；1.3B 的 3136 token 以下、14B 的 3840 token 以下在该组设置中未获益，例如 14B 960 token 为 0.110→0.257 ms。这些是特定 cube/head/layout 的观测边界，不能当通用阈值。Figure 6 和 Table 20 已裁剪保存本地；后者保留了 estimated/measured 说明，防止脱离条件引用。

### 适用性与局限

直接支持 Wan2.1 视频 DiT 的训练与 NVIDIA Blackwell 计时；不支持把结论转成 DeepSeek/Kimi/GLM PD 的 KV 量化收益。对 H3 的 packed 音视频、模态 mask、长时序、SP 通信尚无实测，必须先验证 cube 划分和 coarse 全局支路是否跨越不应混合的模态边界。

与 Triage 共同指向“稀疏与精度联合设计”，但 JetDiffusion 需要训练适配、少步生成及新 checkpoint，不能当无训练 attention 替换插件。90% local 稀疏也不自动减少 Ulysses/Ring 的交换量；SP 节点仍可能先交换完整 K/V。精度、packing、低精度 Tensor Core 与 CUDA Graph 的集成要等实际代码发布再核验。

### 待验证

- 追踪官方代码、权重与各自许可证，固定 release SHA；基座开放不代表新 checkpoint 已开放。
- 代码发布后核对 sparse index、pool/quant 共享加载、FP4 scale layout、FP8 PV 分支，以及 auxiliary output 的反向实现。
- 在同 GPU、同 decoder、同采样步数和质量阈值下重测；同时报告 full operator、DiT、端到端，保留 BF16 外推和 CPU offload 标记。
- 测目标 H3 的模态边界、长视频累积误差和 SP 通信成本；为短序列设置实际测出的 dense fallback，而非照搬本论文阈值。

### 可追溯证据
- [author_reported] 固定cube top-k与coarse gate结合低精度fine attention，辅助未舍入P输出用于训练，分阶段reconstruction/ODE/DMD。：[证据](https://arxiv.org/html/2611.33268v1#S3)，锚点：Section 3 equations 1–3; Section 4; Appendix A.1
- [author_reported] 273×包含外推RTX5090 BF16基线、步数/CFG/精度/decoder变动；GB300 119×为实测流水线但同样非单attention收益。：[证据](https://arxiv.org/html/2611.33268v1#A1.T20)，锚点：Tables 7,8,16,20,21; Figure 6
- [author_reported] 三步77帧768×1280、TAEHV下RTX5090 Jet11.60s与LightWan12.28s/Turbo27.33s；模型、schedule和质量比较仍有边界。：[证据](https://arxiv.org/html/2611.33268v1#A1.T22)，锚点：Tables 22–23; Appendix A.15
- [author_reported] GB300最快PV用FP8；短序列VSQA可能更慢，融合预处理只带来约1.05×全operator收益。：[证据](https://arxiv.org/html/2611.33268v1#A1.T17)，锚点：Table 2; Tables 17,19; Appendix A.10–A.12
- [author_reported] 质量主表保留WanVAE，五seed不是独立训练复现；总分上升不代表所有维度上升，fake/real图示不等于逐位保证。：[证据](https://arxiv.org/html/2611.33268v1#S5.T1)，锚点：Tables 1,6,10,23; Figure 9; evaluation protocol
- [code_verified] 所查官方项目快照尚未发布代码和模型；基座Wan的Apache-2.0不替代新产物授权。：[证据](https://github.com/memset0/JetDiffusion/blob/3ed73573d5a43a8f52b2e76cd7e32ba825e5ccca/README.md)，锚点：README Code and models coming soon

### 本地图片
![[agent/research/assets/images/0263e5390022d24c/421ad68b6165235fbac8.png]]

Figure 6：Attention与DiT计时分别展示；DiT各方法采用各自默认步数。RTX5090 14B此图的多方法DiT基线含CPU offload，不同于Table20的外推全流水线。（[原始来源](https://arxiv.org/html/2611.33268v1#S5.F6)）

![[agent/research/assets/images/0263e5390022d24c/870c0098b16c14d874c4.png]]

Table 20：RTX5090 14B逐步消融：中间BF16配置为estimated，最终11.64秒为measured；273×同时包含减少步数、量化和更换TAEHV decoder。（[原始来源](https://arxiv.org/html/2611.33268v1#A1.T20)）
<!-- fetch-tech:evidence-894b516cb6ea4920b1:end -->
