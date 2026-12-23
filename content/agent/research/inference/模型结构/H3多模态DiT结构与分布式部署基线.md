# H3多模态DiT结构与分布式部署基线

<!-- fetch-tech:evidence-90d65dda5a3de0786e:begin -->
## 2026-10-28 · MiniMax H3 开源结构与部署边界：官方固定版本基线

来源：[原文](https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/d21241f0a4b3acbb34c97dae47fa417b7065e438/README.md) | 原始日期：2026-08-15T08:31:16Z | 状态：official_snapshot_backlog; date_is_snapshot_commit_not_release | 日报：[[agent/research/weekly/2026-Q4#2026-10-28|2026-10-28]]

### 问题与结论

这是 **首日补建的 H3 官方结构基线**，不是今日新发布。固定仓库 revision 为 `d21241f0a4b3acbb34c97dae47fa417b7065e438`，该 commit 时间为 2026-08-15；不能将它冒充模型首次发布日期。已读取该 revision 的 README、FL2VA transformer/VAE 配置与 VAE 加载入口，未下载权重或执行模型代码。

优化研究首先要分清 H3-Base 与完整商业系统：官方文档明确 Context-IR 的多服务工作流、Regenerate-2K 和原生 sparse-attention 实现不在初始开放范围。开源 H3-Base 可以研究，不代表完整 2K 服务全链路都能本地复现。

### 技术实现

#### 模态打包与 DiT

文本由 H3-Encoder 编码，视觉同时使用 H3-Encoder 与 VisualVAE，音频使用 AudioVAE；各模态组织成 packed 序列并施加三维 MM-RoPE。单流 Omni-Transformer 联合预测视频与音频 latent，随后分别解码。

官方描述为 33B dense single-stream transformer，其中约 13B 在 AdaLN 相关支路。文档称推理可预计算并缓存 AdaLN modulation，从而无需加载这些参数；这是明确值得跟踪的结构性优化，但仍需在实际框架里核实缓存键、时间步/模态依赖和权重加载逻辑，不能只根据 README 把实际显存直接算成 20B 参数。

FL2VA transformer 配置给出 50 层、56 个 attention head、head_dim 128、hidden_size 5376、FFN hidden_size 14336、visual latent 24 channel、audio latent 32 channel。**56×128=7168，不等于 5376**，说明不能按一个隐藏维度假定所有 QKV/projection 张量形状，读 kernel 接口前必须核对真实投影和布局。

#### Token 规模与 VAE

VisualVAE 为 f16t4d24：空间 16 倍压缩、时间 4 倍压缩、24 latent channel，再按 `(1,2,2)` patchify，使 transformer visual token 的有效空间下采样约 32 倍。忽略 padding/因果边界时，可用分析式估算：

$$N_{video}\approx (T/4)(H/32)(W/32).$$

T 为帧数，H/W 为像素分辨率。实际 token 数要按实现的 padding、参考帧及模态 packing 计算。该估算说明提高分辨率和时长会迅速抬高 attention 与 SP 数据交换成本，但不是实测内存公式。AudioVAE 将每声道 32kHz 音频压缩到 40Hz latent，左右声道独立处理后重组。

VAE 配置中存在 encoder/decoder tiling、parallel tiling、tile_size=256、overlap_min=64，以及 clip_length=17、token_drop=3。`MiniMaxH3VideoVAE.from_pretrained` 读取 config、选择已登记 source class、加载显式 safetensors、严格匹配 state dict，并在 parallel tiling 下初始化并行状态。此处是已检查源码的加载链，不是完整推理循环。

#### 分布式部署切入点

README 的 SGLang 示例为 `--num-gpus 4 --ulysses-degree 4 --performance-mode speed`，两种 task variant 为 FL2VA 与 Ref2VA。它说明官方示例采用四卡 sequence parallel 路线，不代表四卡是最低显存需求，也不是性能基准。

后续优化应分别记录 encoder、DiT denoising、VAE decode 的开销，区分 SP all-to-all、局部 attention、VAE tiling 和权重驻留。H3-Encoder 继承 Qwen3-VL-32B 的权重是官方模型依赖事实；虽然研究排除 Qwen 专属主题，也不能把 H3 的必要 encoder 事实删去。

### 调用逻辑

```text
H3 完整产品工作流（官方描述，开放边界不同）
  └─ Context-IR：多模态理解与结构化指令（托管，未开放完整实现）
       └─ H3-Base（可研究的公开 checkpoint）
            ├─ Encoder / VisualVAE / AudioVAE → packed multimodal tokens
            ├─ MM-RoPE → Omni-Transformer 迭代去噪
            └─ visual/audio latent → 两路 VAE decode → 768p 音视频
                 └─ Regenerate-2K（托管，未开放完整实现）

已检查的 VisualVAE 加载链
  └─ MiniMaxH3VideoVAE.from_pretrained()
       ├─ 读取 config.json → 选择 AutoencoderKLLegacy
       ├─ parallel_tiling → _ensure_vae_parallel_state()
       ├─ source_cls.load_config() → source_cls.from_config()
       └─ safetensors.load_file() → load_state_dict(strict=True) → eval()
```

### 证据与实验

证据为固定 revision 的官方 README 和配置/加载源码，不包含本机实验。README 所述输出上限、商业 API 效果和官方样片不是本地 BF16 checkpoint 的通用性能保证；本条不提供未经测试的吞吐、时延或量化 speedup。

模型权重使用 MiniMax H3 Community License，不应因部分 Python 文件标为 Apache-2.0 就断言全部模型资产都为 Apache。部署和传播前需单独核对权重条款。

### 适用性与局限

优先跟进的工程问题是 AdaLN 预计算缓存、四卡 Ulysses 通信/计算重叠、full attention 到 sparse 的公开实现进展、VAE 并行 tiling 的边界与接缝，以及 encoder/DiT 分开量化的质量损失。上述是研究路线，不是已经证实可叠加的优化。

本条只核对 FL2VA 配置；Ref2VA checkpoint 的输入、mask 和缓存语义需要独立检查。音视频同步、参考条件保真和长视频时间一致性都应成为量化/稀疏评测项。

### 待验证

- 在固定 SGLang/vLLM/diffusers commit 下追踪实际 H3 transformer forward 和 SP collective，建立真正的运行时调用图。
- 检查 AdaLN 缓存是否已生效，缓存是否与 scheduler timestep、modality、dtype、device 绑定。
- 读 Ulysses all-to-all 的 tensor shape、重排与同步，测 attention 以外占比。
- 官方 sparse-attention 实现公开后，核对 mask 和数据布局再与 Triage 等外部方案比较。
- 在 NVIDIA 服务器上做峰值显存与时延 profiling；本 Mac 只负责研究、归档与自动化。

### 研究判断

H3 的研究对象应按开放边界拆开：公开 Base 的 encoder、packed multimodal DiT、两路 VAE，与未开放完整实现的 Context-IR/2K regenerate 分开。首先记录真实模型 shape 与模块驻留，再研究 AdaLN 缓存、Ulysses 通信、attention 和 VAE tiling；不能把完整产品工作流误当成文本 PD。

VisualVAE 的空间/时间压缩和 patchify 决定视觉 token 规模，音频与参考 token 又改变 packed 序列及 mask。任何 sparse/低精度 attention 迁移都应先验证模态和布局兼容。首日已核实配置中 hidden_size 与 head projection 维度不相等，提醒后续 kernel 适配不要默认 QKV 都是 hidden_size。

### 可追溯证据
- [author_reported] 官方区分 Base 与未开放完整实现的 Context-IR/Regenerate-2K，并描述 AdaLN 缓存。：[证据](https://github.com/MiniMax-AI/MiniMax-H3/blob/d21241f0a4b3acbb34c97dae47fa417b7065e438/README.md#model-architecture)，锚点：Model Architecture; Local Deployment of H3-Base
- [code_verified] 核对 50 层、56 heads、head_dim128、hidden_size5376 和 (1,2,2) patch。：[证据](https://github.com/MiniMax-AI/MiniMax-H3/blob/d21241f0a4b3acbb34c97dae47fa417b7065e438/FL2VA/transformer/config.json)，锚点：num_layers, num_attention_heads, attention_head_dim, hidden_size, patch_size
- [code_verified] VAE 加载由配置驱动，使用 safetensors、严格 state_dict 与并行 tiling 状态初始化。：[证据](https://github.com/MiniMax-AI/MiniMax-H3/blob/d21241f0a4b3acbb34c97dae47fa417b7065e438/FL2VA/video_vae/minimax_h3_video_vae.py)，锚点：MiniMaxH3VideoVAE.from_pretrained and _ensure_vae_parallel_state

### 本地图片
![[agent/research/assets/images/7b07a4422a159b67/5bd8e4077a11a400ab32.png]]

H3 Base architecture：H3-Base 编码、统一序列和音视频生成架构；官方原图。（[原始来源](https://github.com/MiniMax-AI/MiniMax-H3/blob/d21241f0a4b3acbb34c97dae47fa417b7065e438/README.md)）
<!-- fetch-tech:evidence-90d65dda5a3de0786e:end -->
