# 视频续生成KV缓存的时序旋转与INT2量化

<!-- fetch-tech:evidence-6a6b3ad7393c1e979d:begin -->
## 2026-11-23 · Online Temporal Rotations for 2 Bit KV-Cache Quantization in Video Diffusion Transformers

来源：[原文](https://arxiv.org/abs/2611.26334v1) | 原始日期：2026-11-19T16:14:13Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-23|2026-11-23]]

### 问题与结论

2026-11-23全文补读MIT Operations Research Center的TRQ，arXiv `2611.26334v1`，首次提交2026-11-19 16:14:13Z；是预印本，未核实会议接收。完整13页含两项证明与附录实验已读，图3、表1及附录表2-4已核。

TRQ压缩按chunk续生成视频时反复使用的历史conditioning KV。它在同一空间patch的相邻latent frames内估计channel均值，用每块独立的离散旋转树加Hadamard，让均值接近跨channel常数，再用带offset的INT2量化。均值可由offset表示，有限量化等级更多用于帧间变化。

它改善的是低位缓存的质量/容量取舍，不是直接加速attention：表1相对BF16的运行时间为LongCat约1.05倍、HY-WorldPlay1.08倍、Self-Forcing-Wan1.10倍。直接证据没有MiniMax H3，也没有DeepSeek/Kimi/GLM。不要把2-bit codes解释为全缓存8倍压缩或无额外解码成本。

### 技术实现

#### 时间分块，channel旋转

固定layer/head/空间patch，取n_B个连续latent frames的cache vectors组成`X_B`，拆成共同均值和偏差：`X_B = 1*mu_B + E_B`。实际旋转作用于channel，不混合时间位置；K/V分别拟合独立旋转，块内各帧共用它。默认n_B=8、head dim例子d=128；末尾短块仍用d×d旋转，元数据摊销则不同。

每个2×2节点从`{0, pi/4, pi/2, 3pi/4}`选角度，最大化传向父节点的坐标平方。平衡二叉树有d-1节点、每节点2bit，d=128时254bit/块，摊到8×128个标量约0.248bit/标量，尚未加INT2本体、min/scale和其他存储。所有残差坐标保留，旋转本身不丢元素。树先集中均值能量，再由固定归一化Hadamard展开根坐标：

```text
R_B = G_B H
mu_B G_B = (z, rho)
mu_B R_B = (z/sqrt(d))*1 + (0,rho)H
J_B = ||mu_B R_B - best_constant||^2 = ||mu_B||^2 - z^2
```

贪心最优的原因是每个父节点可达到的幅度为`max(A,B,(A+B)/sqrt(2))`，对两个子树幅度均单调，故固定树内局部最大幅度可组合成全局最大根幅度。定理只针对固定配对和四角度集合的均值目标；不证明离线树搜索、实际量化误差或视频指标全局最优。

#### 仍有离线校准及低精度metadata

树的channel排列并非全程无需校准：每layer/head、K/V分别用8段与评估不重合的视频，尝试32次子树交换并按重建误差接受，得到固定排列P；在线只拟合每个新视频块的角度。论文实验采用INT2 codes与64-channel组的FP4 E2M1 min/scale。

式3和推论的误差界建立在理想asymmetric RTN的min/scale与正交变换上。实际实验还量化min/scale，不能把该界直接宣称为完整FP4 metadata实现的数值保证；需要补量化metadata本身的误差项。

#### 读取前恢复原坐标

写cache时先排列、估计块均值、拟合G、应用G/H、量化并保存角度。读取时反量化后执行`R_B^T = H G_B^T`、逆排列，再进入原attention。由于旋转随块变化且K/V独立，不能折成一个全局权重旋转，也不是把query旋转一次后直接对所有INT2 cache做attention。

历史clean chunk的KV可跨当前chunk多个denoising steps复用；新chunk完成后再生成新KV并追加。它不是任意bidirectional DiT中每步都变化的QKV缓存方案，也不是H3单次生成自动可用的drop-in格式。

Triton实现描述把整树角度拟合融合为一个kernel；forward/inverse traversal每tile加载后处理全部层再写回，减少中间张量和launch。论文未给本轮可核的专属实现URL/SHA，不能把这些阶段名画成已核源码API。

### 调用逻辑

```text
离线：8段校准视频 → 每layer/head的K/V树排列P
每次生成一个新clean chunk
  └─ 构造conditioning K/V并追加历史
       └─ 每空间patch、每n_B相邻latent frames
            ├─ channel排列P → 时间均值mu_B
            ├─ 自底向上选2-bit角度 → G_B
            └─ X_B G_B H → INT2量化 + min/scale + 角度metadata
后续chunk的每个denoising step
  └─ 读取历史cache块
       ├─ 反量化 → H → 逆序转置平面旋转 → 逆排列
       └─ 原坐标K/V → 既有attention → 当前chunk更新
```

这是论文数据流，未审计多GPUSP、CUDA stream/event、跨节点传输或取消协议。压缩一次并不等于只解码一次。

### 证据与实验

来源：[TRQ v1全文](https://arxiv.org/pdf/2611.26334v1)。§3-4与图2/3给表示，附录7.1/7.2证明，§5/表1给生成质量，附录7.3给消融与rotation计时。所有数据为作者报告，本Mac未运行外部代码。

评估使用QVG代码框架，480p每方法100个匹配prompt视频，LongCat720p另25个；8个校准视频与评估分离。PSNR/SSIM/LPIPS只量首次受压缩影响的20帧，HY为29-48、Self-Forcing为93-112；VBench则用LongCat180帧续片、HY完整285帧、Self-Forcing700帧。不能把短窗像素指标当作全程像素保真。VBench报告跨视频标准误，并非每项配对显著性检验。

| 480p结果 | QVG → TRQ | 保留的限制 |
| --- | --- | --- |
| LongCat-Video-13B | encoded cache压缩6.88→6.89倍；subject consistency90.38→92.02；SSIM0.83→0.87 | BF16 subject为93.02；TRQ runtime/dense=1.05 |
| HY-WorldPlay-8B | 压缩3.15→3.19倍；subject86.33→87.61；SSIM0.71→0.90 | image quality64.16→63.44变差；TRQ runtime1.08高于QVG1.06 |
| Self-Forcing-Wan-1.3B | 压缩4.98→5.01倍；subject87.14→88.11 | 属视频模型补充验证，不是大文本模型；TRQ runtime1.10 |

LongCat720p下QVG/TRQ压缩7.12/6.90倍，并非严格等字节预算；不要把摘要的matched compression解释成每行完全相同存储。表1是encoded cache比率，不是进程峰值HBM；各模型保留高精度区域/临时解码存储如何贡献比率，正文没有完整字节分解。

附录H100 80GB rotation表：原PyTorch K/V pair6.638ms、完整cache10.196s；eager CUDA Graph3.174ms/4.876s；compact Triton Graph1.785ms/2.743s。是rotation实现比较，不是完整视频加速；精确输入形状、计时重复、CUDA/Triton版本和表1生成使用GPU/并行布局未完整披露。快速运动/场景切换可能削弱局部时间相关性，作者也列为限制。

已核LongCat官方代码仓库可访问，GitHub报告MIT代码许可；权重使用条款、HY/Self-Forcing及TRQ专属实现许可本轮未逐项核实。引用公开模型评测不意味着任意权重/代码可不经检查复用。

### 适用性与局限

优先研究具有可追加conditioning KV的视频续生成。对H3要先确认哪类输入条件跨denoising steps稳定、缓存是否按时间/patch组织，不能直接外推。与[[agent/research/inference/视频推理/H3条件编码缓存与失效契约|H3条件缓存]]及[[agent/research/inference/视频推理/稀疏视频attention的双层负载均衡与动态SP|稀疏视频SP]]分别对应缓存身份、压缩表示和多卡分配三个层次。对文本PD，必须连同角度/排列/min-scale/块边界传递，当前论文未验证该场景。

### 待验证

- 获取TRQ公开实现固定SHA及模型权重许可，核INT2 packing、FP4 metadata、短尾块和offset零范围处理。
- 分解encoded cache与实际峰值HBM，计入解码workspace、旋转metadata、未压缩块和allocator。
- 对快速运动、场景切换和更长rollout做同预算质量对照，区分短窗像素指标与全程VBench。
- 核多GPU分块身份与stream完成顺序，测编码/反量化/逆旋转占比，再决定是否对H3续生成有价值。

### 可追溯证据
- [author_reported] 按时间选块但沿channel旋转，K/V独立；离线树排列+在线角度，固定树均值目标最优不覆盖全部量化/视频质量。：[证据](https://arxiv.org/pdf/2611.26334v1)，锚点：§3-4、图2/3、定理1与附录7.1/7.2，完整13页
- [author_reported] LongCat/HY/Self-Forcing INT2缓存质量改善且有约5%-10%运行开销；像素指标仅20帧、VBench覆盖更长rollout，非H3实测。：[证据](https://arxiv.org/pdf/2611.26334v1)，锚点：§5、表1及附录表2-4；原表视觉核验
- [unverified] 官方代码MIT身份核实；权重及TRQ专属代码、HY/Self-Forcing许可未逐项核验。：[证据](https://github.com/meituan-longcat/LongCat-Video)，锚点：2026-11-23官方GitHub元数据

### 本地图片
![[agent/research/assets/images/d43d470e9d542a53/1ef7496ed311628a892e.png]]

Figure 3：TRQ图3：离散平面旋转树集中均值，再由Hadamard展开；原PDF第6页，非对时间轴直接旋转。（[原始来源](https://arxiv.org/pdf/2611.26334v1)）

![[agent/research/assets/images/d43d470e9d542a53/26cb915fce86811e15ce.png]]

Table 1：TRQ表1：压缩、运行时间和质量同时报告；runtime/dense越低越好，720p压缩预算并非严格相同。（[原始来源](https://arxiv.org/pdf/2611.26334v1)）
<!-- fetch-tech:evidence-6a6b3ad7393c1e979d:end -->
