# 视频混合分辨率的双路attention与latent解码

<!-- fetch-tech:evidence-f118440087f841cd77:begin -->
## 2026-11-12 · MPEG-Diffusion: Mixed-Resolution Video Generation

来源：[原文](https://arxiv.org/abs/2611.12069) | 原始日期：2026-11-09T08:43:56Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-12|2026-11-12]]

### 问题与结论

补读2026-11-09首次提交的MPEG-Diffusion（`2611.12069v1`），UT Austin与Roblox。全文、附录A-I已读，PDF表格与原始方法图已核对；当前是预印本，未找到正式录用信息。

它在Wan2.1上把重要区域留HR、背景用LR，联合改attention、latent decoder和区域选择。**需要训练新的模型组件与微调DiT，不是现有H3/Wan的免训练开关。** 4.8x是单B200的Wan2.1-14B去噪时间，人工偏好研究用k=25的3.3x配置；与full-resolution基线仍有质量差距。

官方Wan2.1 README给出T2V-14B公开权重入口和Apache2.0模型声明，LICENSE API也确认源码许可；HF model card本轮直连和默认网络均超时。本文未取得MPEG改造后权重/代码及其许可，不能声称该优化已可直接下载部署。与 [[agent/research/inference/kernel计算/视频attention的稀疏与分级精度融合|视频tile稀疏/精度]] 同属减少计算，但改变分辨率与降低attention tile精度不是同一机制。

### 技术实现

#### 为什么一组mixed K/V有问题

论文命题1讨论把n个HR keys/values替成一个LR token，并要求对开放集合中的任意query和其他tokens都保持attention输出。由分母匹配得到`q·k_c+beta = log sum_i exp(q·k_i)`，右侧Hessian是softmax加权key协方差；要在开放集合恒为零，所有key必须相同，此时`beta=log(n)`、`v_c=mean(v_i)`。

严格结论是“任意query下的精确普适等价只在上述条件成立”。values只需平均，不要求全部v_i相同；也没有由此证明任何近似策略必定超过某误差，不能把正文宽泛表述当近似下界。

#### Dual-resolution attention

每层HR query只读完整HR K/V，LR query只读完整LR K/V。缺少的区域通过线性`f_up`（1个LR→n个HR）和`f_down`（n个HR→1个LR）补齐；默认n=4，对应空间2×2。keys在RoPE之前映射，再按各自grid编码位置。投影/FFN只处理保留token，但K/V会补全两种分辨率，所以30% token-use不等于K/V显存或网络字节只有30%。

映射以paired K/V ridge regression初始化，再与DiT、两种零初始化resolution embeddings联合微调。大模型用`W=A+UV^T`：A为精确平均/复制，UV为低rank修正；本次文本没有给可据以复现的具体rank、alpha阈值等全部参数，保留缺口。

#### 区域选择与decoder

前k个总计T步全LR。在k步从middle-block feature经LN和linear head得到分数，时空平滑后以视频内median m、99th percentile p设阈值`m+alpha(p-m)`；无明显主体且p低于floor则全LR。选中区域的clean LR预测由learned upscaler提高分辨率并re-noise，余下步骤混合HR/LR。区域有时间维、可沿视频跟随主体，不是每个denoising step重新跑外部segmenter。

decoder先用downscaled HR填LR latent缺口，再upscale到完整HR grid。小3D卷积mixer G依据HR/LR/mask预测残差，只修改LR侧，HR侧直接保留，最后一次VAE decode。这样邻域在latent阶段协调，而非分别解码后拼图。

区域head训练有LPIPS-label与object-label两条路线；实际推理选后者，用Qwen2.5从prompt标主体、Grounded SAM构造标签，再训练冻结DiT上的linear head。这只是训练标签依赖，不是小Qwen推理研究，也不能说完全无外部监督。

### 调用逻辑

```text
论文算法/数据流（未核实作者源码API）
  └─ 前k/T步：整个视频LR denoise
       └─ middle DiT features -> LN/linear -> 时空平滑 -> 阈值mask M
            ├─ 选中LR clean latent -> learned upscale -> re-noise为HR
            └─ 剩余T-k步 mixed denoise
                 ├─ 每层f_up/f_down补齐两分辨率K/V（RoPE之前）
                 ├─ HR query读HR K/V；LR query读LR K/V
                 └─ 最终HR/LR latent
                      └─ HR下采样补LR缺口 -> U上采样
                           └─ G预测LR侧残差、保留HR -> 完整grid VAE decode
```

图2/5是作者原图，火焰表示训练部分。没有虚构CUDA stream/event或distributed kernel调用。

### 证据与实验

§5：Wan2.1 1.3B/480p、14B/720p（实际704×1280），81frames、50steps。DiT+maps在64×B200全量微调1250steps；mixer/upscaler在3万真实clip训练4000iterations、batch64；region head约2500标注clip。主推理速度单B200，软件版本/主表dtype/batch/重复次数未全列；§5.3单独overhead实验明确batch1、1warmup+9次测量，不能外推该统计协议给全表。

| Wan2.1-14B条件 | 去噪加速 | MANIQA / DOVER / VBench Q |
| --- | ---: | --- |
| HR baseline | 1.0x | 0.445 / 0.819 / 85.3 |
| 全LR，25%token | 7.2x | 0.318 / 0.768 / 84.4 |
| MPEG，k40，30%token | 4.8x | 0.397 / 0.794 / 83.9 |
| MPEG，k25，约37%token | 3.3x | 0.402 / 0.803 / 84.1 |

同30%预算的Phase-Aligned/Foveated为5.2x，MPEG反而较慢，换来更好的MANIQA/DOVER；VBench Q与Foveated同为83.9，不是每个指标严格更好，且HR均优于MPEG。k25主表统一标38%，正文注明1.3B约38%、14B约37%。这些token比例按全部denoising steps平均，不是混合阶段仅剩30%HR。

质量集：1003 MovieGen prompts、944 VBench prompts，每prompt固定seed一sample。人工研究为14B k25、约37%token、400 pairs（100 prompts×4 baselines）、15人各评200pairs；每baseline约750票，Foveated749。对HR：23.2%明确偏好MPEG、44.0%draw、32.8%偏好HR；45.2%是draw半票后的win rate，不是45.2%受试者认为无损。对Foveated90.1%也使用相同规则。

单1.3B额外组件约3%成本，K/V maps2.4%、mixer0.6%、head0.04%；这是该shape相对其生成过程的分解，不能证明14B或H3无额外代价。附录F独立5k-step消融：temporal LPIPS4.59→4.14（×1e-2）、warp error2.61→1.96（×1e-3）；decoder用100真实clips排除denoising误差，边缘LPIPS0.19→0.12。论文的二维图只说明样例，不替代视频时序评估。Mac未训练或运行模型。

### 适用性与局限

直接实证为Wan2.1；没有H3音视频packed序列、Wan2.2双expert或Hunyuan/SP多卡验证。H3若迁移需重新处理模态边界、RoPE、K/V映射训练和VAE，不能沿用Wan region selector。它不改变文本PD、RDMA或NCCL协议。

主要风险是主体识别之外的重要背景变模糊、分辨率边界仍可见、完整K/V物化成本以及训练数据/组件未开放造成的复现障碍。NVIDIA训练/推理硬件已说明，最终模型精度、完整runtime和可用代码/权重尚缺。

### 待验证

- 取得作者固定源码与trained artifacts及许可，核实rank、mask threshold/floor、noise schedule、precision与训练数据来源。
- 分开测去噪、K/V completion、mixer、VAE和端到端，记录显存/临时tensor；勿用token-count直接预测SP通信。
- 对小主体、多个主体、文字、细背景、长视频和极快运动测perceptual与temporal退化，不只参考精选帧。
- 先复现Wan2.1-14B k25/k40两组，再讨论Wan2.2/H3迁移与multi-GPU扩展；保留full-HR质量基线。

### 可追溯证据
- [author_reported] 精确等价命题的key相同/value平均条件；双分辨率补全K/V和latent mixer需训练，不是免训练部署开关。：[证据](https://arxiv.org/pdf/2611.12069v1)，锚点：§3命题1/附录C；§4.1式3-4；§4.2式5-6；图2/5
- [author_reported] Wan14B k40为4.8x去噪；人工37%token/k25为3.3x，45.2% win rate含平票；64B200微调和mixer训练成本另列。：[证据](https://arxiv.org/pdf/2611.12069v1)，锚点：§5、表1/4、§5.3、附录E/H
- [unverified] 官方README列14B开放权重与Apache2.0声明，HF本轮访问失败；MPEG衍生权重/代码许可未核实。：[证据](https://github.com/Wan-Video/Wan2.1)，锚点：README Download Links / License Agreement；API响应保存于本轮

### 本地图片
![[agent/research/assets/images/9b7226d4d6414a32/83220765d468efebbdef.png]]

图2 方法：先LR、后mixed；两分辨率各自完整K/V，火焰为需训练组件。原图，不代表已核验实现API。（[原始来源](https://arxiv.org/html/2611.12069v1)）

![[agent/research/assets/images/9b7226d4d6414a32/19f554d21dcf4692e9b8.png]]

图5 解码器：HR填补LR latent缺口后上采样，mixer预测LR侧残差，再一次VAE decode。（[原始来源](https://arxiv.org/html/2611.12069v1)）

![[agent/research/assets/images/9b7226d4d6414a32/6f0fc9914e49829848ed.png]]

表1 PDF第7页裁切：作者表1。单B200去噪speedup，k40/k25不同配置；full-HR质量指标仍更高，14B同预算MPEG并非最快。（[原始来源](https://arxiv.org/pdf/2611.12069v1)）
<!-- fetch-tech:evidence-f118440087f841cd77:end -->
