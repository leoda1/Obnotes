# MiniMax H3 的 FP4 attention、VAE 输出与音视频重叠

<!-- fetch-tech:evidence-46ac9c488dde671951:begin -->
## 2026-11-02 · [perf] MiniMax H3: faster FP4 attention padding, VAE pixel/audio path and cuDNN FP4 GEMMs

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2046) | 原始日期：2026-10-31T20:38:14Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-02|2026-11-02]]

### 问题与结论

FastVideo PR #2046 的固定 head `1ee3aff3b6a1eaa2c24ebaf364a1d683ce8c6b83` 把 MiniMax H3 的多项推理优化合在一起：FA4 NVFP4 Q/K padding、GPU uint8 VAE 像素输出、音频/视频 VAE decode overlap、NVFP4 `mm_fp4` cuDNN backend、VAE tile batching、decoder block compile，以及可选 cuDNN dense SDPA。

核心判断不是“所有改动都默认更快”：bitwise-identical 的路径可默认开启；改变 reduction order 的 compiled decoder 与 cuDNN SDPA 保持 opt-in。它同时覆盖 kernel、量化、VAE 内存搬运和音视频调度，但证据仅在 GB200/SM100 和 FastVideo H3/Pika H3 Flex 条件下成立，不能外推到 H3 的任意 SP、分布式 VAE 或其他视频模型。

### 技术实现

FA4 NVFP4 Q/K 需要 sequence length 对齐到 128。旧 `F.pad` 先填充整个大 tensor；新路径分配未初始化的 padded buffer，只复制原始 rows，再对 tail rows 做 zero，避免在长序列上对完整 Q/K 做大规模 memset。随后把 `[B,S,H,D]` reshape 为 2D，调用 `nvfp4_quantize(... layout_128x4)`，再把 scale-factor buffer 转为 FA4 MMA layout。

cuDNN dense SDPA 只在 H3 dense、no-mask、inference-only、CUDA、FP16/BF16、head dim <=128 且 contiguous BSHD 时可用。由于 ATen entry point 按 BHSD 解读，helper 只传 `transpose(1,2)` 的 strided view，不能把 contiguous BSHD 直接交给 cuDNN；输出再 transpose 回 BSHD。该路径有不同 reduction order，因此是质量/速度选择，不是 bitwise parity。

VAE decoder 允许 output buffer 为 CPU FP32 或 uint8。uint8 路径在 GPU chunk 上执行 `mul(255).clamp(0,255).to(uint8)`，再流入 host buffer；single-GPU 下减少 host buffer 和 CPU quantize，unified-memory 复用 buffer 时返回前复制，避免下游修改缓存。等形状 spatial tiles 可按 `FASTVIDEO_H3_VAE_ENCODE_TILE_BATCH` 批量 encode，代价是 reduction order 改变。`FASTVIDEO_H3_VAE_COMPILE_BLOCKS` 则把每个 decoder block 作为参数传给一个 `torch.compile(dynamic=False)` graph，使同一 graph 服务 36 个 block。

pipeline 在 video stage 开始时创建 CUDA side stream 和 daemon thread，audio stage 在后、且 overlap 开关打开时，audio VAE 在 side stream 与 video VAE decode 并行；thread join 后把 audio tensor/sample rate 合回主 batch。CPU 或 audio stage 排在 video stage 之前时保持串行；side thread 的异常在 join 后主线程重新抛出。

### 调用逻辑

```text
MiniMaxH3Pipeline._run_stage_sequence()
  ├─ latent preparation → denoising
  └─ video_decoding_stage 到达
       ├─ FASTVIDEO_H3_OVERLAP_AUDIO_DECODE=1 且 CUDA
       │    ├─ Thread start: audio_stage.forward(side CUDA stream)
       │    └─ main thread: video_stage.forward()
       │         └─ MiniMaxH3VideoVAE.decode_to_pixels()
       │              ├─ output dtype uint8/FP32
       │              └─ chunk copy → host buffer
       ├─ video stage 返回
       ├─ audio thread stream.synchronize() → join()
       ├─ error → main thread re-raise
       └─ audio tensor/sample rate → batch.extra

FlashAttentionImpl._forward_impl()
  ├─ nvfp4_fa4 → custom_op nvfp4_quantize → FA4 FP4 Q/K
  ├─ cudnn_sdpa → BSHD transpose view → cuDNN SDPA → transpose back
  └─ otherwise → existing FlashAttention path
```

上图的 pipeline stage、线程、CUDA stream、join 和 exception merge 来自固定 diff；FA4/cuDNN 分支来自固定 `flash_attn.py` 与 `cudnn_sdpa.py`。图中没有把 audio/video 的并行当作已经测得的端到端加速。

### 证据与实验

固定代码证据：`fastvideo/attention/backends/flash_attn.py` 约 90-140、490-564 行；`fastvideo/attention/utils/cudnn_sdpa.py` 约 2-82 行；`fastvideo/models/vaes/minimax_h3_video.py` 的 `_run_decoder_block`、tile batching、`_copy_chunk_pixels`、`decode_to_pixels`；`fastvideo/pipelines/basic/minimax_h3/minimax_h3_pipeline.py` 的 `_run_stage_sequence`；以及 `fastvideo/tests` 中 uint8 parity、audio overlap、compiled block tests。

作者报告的主 A/B 是一张 GB200：MiniMax-H3 T2V，768x1344、124 frames、6 steps、FA4 FP4 Q/K + FP8 PV、NVFP4 36-layer decoder，1 warmup + 3 timed generations；main wall/DiT 为 12.881/10.839 秒，branch 为 12.803/10.783 秒，8 个视频 md5 相同。另一个 FastH3 8-step V2 NVFP4、`h3_dit_vsa`、VSA 0.8、768x1344x124 的 CUTLASS vs auto→cuDNN DiT median 为 55.474 vs 55.093 秒，视频 md5 相同。其余作者数字包括 Pika H3 Flex Ref2VA padding -19ms、uint8 -74ms、encoder batching -0.72s、decoder compile decode -46%/-4.9GiB、cuDNN dense attention DiT -2.2%。

测试报告写明 GB200 上 stage/VAE/audio/pad/compile/cuDNN 相关文件 54 passed，backend resolution 7 passed；pre-commit 通过。数字都是作者报告，Mac 没有 NVIDIA GPU，不能复现。编译 decoder 和 cuDNN SDPA 明确存在 reduction-order 差异；前者报告 <=2/255 pixel difference、72dB，后者报告相对 FA4 rel-L2 3e-3。

### 适用性与局限

对 MiniMax H3，FP4 padding、GPU uint8 output 和 audio/video overlap 是最直接的目标路径；对其他开源视频模型，只有通用的 memory/output 或 attention helper 可能复用，环境开关、VAE shape、音频 stage 和 H3-specific tensor layout 不能直接复制。

它不是文本 P/D 优化，也不证明 H3 的 SP all-to-all 或多节点 VAE 可以重叠。`FASTVIDEO_H3_OVERLAP_AUDIO_DECODE` 需要音频 stage 位于 video stage 之后，且 side stream/thread 的 module lifetime、offload release、CUDA context 都要在真实 pipeline 中检查。uint8 只在 single-GPU decode 说明中默认，parallel path 回到 FP32；decoder compile 与 cuDNN 选择都应单独做质量门禁。

### 待验证

- 在 GB200/B200 上以真实 H3 checkpoint 重测 T2V、T2VA、Ref2VA，记录分辨率、帧数、steps、batch、VSA 和 output mode。
- 分别测 padding、uint8、audio overlap、tile batching、compiled blocks、cuDNN SDPA，避免把多项叠加收益归因给单一改动。
- 追踪 SP/多卡 decode 中 output buffer ownership、audio stage release 和 stream/event 依赖，验证 overlap 不引入 use-after-free。
- 对 H3 与 Wan/Hunyuan 的 VAE dtype、head dim、mask 和 quality metric 做适配矩阵；保留 PSNR/SSIM/视频字节差异，而不只看 wall time。

### 可追溯证据
- [code_verified] FP4 Q/K padding only zeros tail rows and the H3 backend selects NVFP4 or cuDNN paths with explicit runtime guards.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/1ee3aff3b6a1eaa2c24ebaf364a1d683ce8c6b83/fastvideo/attention/backends/flash_attn.py)，锚点：_nvfp4_quantize_for_fa4_impl and FlashAttentionImpl._forward_impl, lines 90-140 and 490-564
- [code_verified] cuDNN SDPA receives BHSD strided views, is limited to inference CUDA FP16/BF16 shapes, and returns a BSHD tensor.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/1ee3aff3b6a1eaa2c24ebaf364a1d683ce8c6b83/fastvideo/attention/utils/cudnn_sdpa.py)，锚点：cudnn_sdpa_supported and cudnn_sdpa_bshd, lines 32-82
- [code_verified] Audio VAE can run on a side CUDA stream/thread while video decode runs, then join and propagate errors/results on the main thread.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/1ee3aff3b6a1eaa2c24ebaf364a1d683ce8c6b83/fastvideo/pipelines/basic/minimax_h3/minimax_h3_pipeline.py)，锚点：_run_stage_sequence
- [code_verified] The VAE supports GPU uint8 output, equal-shape tile batching and a shared compiled decoder-block region.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/1ee3aff3b6a1eaa2c24ebaf364a1d683ce8c6b83/fastvideo/models/vaes/minimax_h3_video.py)，锚点：MiniMaxH3VideoViTDecoder3d and decode_to_pixels

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-46ac9c488dde671951:end -->

<!-- fetch-tech:evidence-ad800e600633f81373:begin -->
## 2026-11-04 · [perf] Fused Q/K preconditioning + NVFP4 quantize for FA4 NVFP4 attention (bit-identical)

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2052) | 原始日期：2026-11-02T15:57:10Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-04|2026-11-04]]

### 问题与结论

2026-11-04 深读 FastVideo #2052，原始创建时间2026-11-02。今日核实已merged，固定head `35d79a92b7d259277d16c3ff28b8e31fa9485861`，base `7066408fb31e7171abab94a0e1f26aea8cfc7af2`。已读完整6文件diff、新增407行kernel、完整reference helper、FA4调用上下文与新增212行测试。

这次把Pika H3 Flex QAD路径的Q/K预处理和NVFP4量化融合，补上本主题上次只优化padding的边界。有效结论是：**在受支持的TF32/shape/recipe条件下减少中间张量和scale重排，保持相对原FP4 reference的字节契约；不是相对BF16模型无损，也不是任意H3checkpoint可开FP4。** 当前代码的Hadamard+TF32关闭会回退reference，不能沿用PR正文“任一TF32设置都bit-identical”的宽泛说法。

### 技术实现

#### 量化前变换为何成立

对每个batch/head，令K的token均值为μ，Q/K最后一维为D。对同一query，`q·(k_j-μ) = q·k_j-q·μ`，后项对所有key相同，因此精确实数下softmax不变。正交Hadamard矩阵R满足`RRᵀ=I`，故`(QR)((K-μ)R)ᵀ=Q(K-μ)ᵀ`，把离群通道分散到16元素量化组。这是数学等价；TF32舍入、BF16回写、FP4编码之后只谈与选定reference的parity，不能说误差为零。

`precondition_qk()`先转FP32，K减均值，再Q/K同乘R，最后回输入dtype。该变换必须匹配QAD训练checkpoint的`qk_transform`。本PR叠在#2051之上，训练/校准本身不属于#2052的性能补丁；不要给未做相同QAD的原版MiniMax H3直接套用。

#### 融合范围与数据布局

`_precondition_quantize()`为Q、K各launch一个persistent Triton kernel；K均值仍由独立PyTorch reduction计算，长序列可能多个sum加合并。因此不是“整个QK预处理仅一个launch”。每个program循环处理token×head tile，rotation只加载一次；当前配置`BLOCK_M=64`，输出sequence按128对齐。保留原stride读取BF16输入，执行减均值/旋转，显式BF16 round，再做每16通道NVFP4量化。

每组计算`amax`，`sf=E4M3(amax×rcp.approx(6))`，再用近似倒数和`cvt.rn.satfinite.e2m1x2`生成两个4bit code/byte，global scale为1。直接写`[B,S_pad,H,D/2]`的FP4，以及canonical `[B,H,S_pad/128,D/64,32,4,4]` scale buffer，返回`permute(4,5,2,6,3,1,0)` view，避免reference里为scale `.contiguous()` 的重排。padding rows写零，但进FA4前还要按原始Q/K长度切片，避免多出的key影响softmax。

`torch.library.custom_op`将量化包成graph中的opaque节点；fake implementation不只匹配shape/dtype，还复现scale view的stride。这是`torch.compile(fullgraph=True)`契约，不等于kernel可以处理任意动态shape。

#### 三层guard与长序列reduction

构造时需显式启用NVFP4 attention、非none变换、fusion开关与Triton。非默认FlashInfer fast-math/4over6 recipe会关掉fusion。attention后端硬件限定Blackwell SM100/SM103；tensor guard要求CUDA BF16四维BSHD，D=64/128，最后一维连续；Hadamard且`allow_tf32=false`直接fallback。

TF32路径模仿cuBLAS operand舍入和TF32 MMA；源码也有FP32分支，但其求和次序不能保证逐位相同，生产选择不走该Hadamard分支。新增测试对直接调用helper只要求≥99.99% code/scale一致，同时另测guard返回false，二者不能混淆。

`reference_token_mean()`避免物化整个FP32 K；对FP32 copy需要64bit索引的情况，模仿PyTorch把token维二分、按顺序加partial sums和最终scale的行为。H=56、D=128、B=1时边界是**74898/74899 tokens**；113k只是768p/15s的示例长度，并非阈值。B>1且需要split的布局未复现，guard回退；此guard即使smooth_k未开也保守检查K。

### 调用逻辑

```text
FlashAttentionImpl._forward_impl()
  ├─ packed-varlen / mask路径优先处理（NVFP4 packed-varlen不支持）
  └─ nvfp4_fa4 → _forward_nvfp4(Q,K,V)
       ├─ fused开关 && fused_qk_quant_supported()
       │    ├─ Hadamard但TF32关 / shape或recipe不合 → reference
       │    └─ nvfp4_fused_qk_quantize_fa4 custom_op
       │         ├─ Q: _precondition_quantize(subtract_mean=False)
       │         │    └─ persistent kernel：旋转→BF16 round→FP4+swizzled scale
       │         └─ K: _precondition_quantize(subtract_mean=smooth_k)
       │              ├─ reference_token_mean() ← 独立reduction，必要时分块合并
       │              └─ persistent kernel：减均值→旋转→BF16 round→FP4+scale
       ├─ reference分支：precondition_qk → 两次 _nvfp4_quantize_for_fa4
       ├─ 可选V→FP8，Q/K切回原始length，SF保留padded布局
       └─ flash_attn_fp4_func(Q4,K4,V,QSF,KSF) → BF16 attention output
```

本PR没有新增跨GPU通信、stream/event overlap或PD传输协议；图中的CUDA依赖沿现有调用顺序，不虚构独立stream同步。

### 证据与实验

固定kernel L55-75为guard，L125-230为变换/量化/直接scale写入，L271-320为reduction，L323-401为launch/custom op/fake；`flash_attn.py` L289-317与L550-588为接线和原长切片。完整新增tests检查TF32下FP4 codes、scale bytes、stride、padding、attention输出；也检查74898/74899、batched fallback和fullgraph。

以下是**PR作者报告**，本Mac未运行GPU测试：单张GB200，H=56、D=128，Q+K transform+quantize reference/fused，16k为1585/312μs，40k为3854/695μs，58k为5456/985μs。该数据不是attention总耗时，更不是整段视频5倍加速；mean、FA4计算和其他pipeline阶段不能混入同一分母。

端到端作者报告使用Pika H3 Flex、FL2VA、NVFP4 DiT+NVFP4 decoder、warm：

| 输出配置 | BF16 attention | FP4 reference变换 | FP4融合变换 |
| --- | ---: | ---: | ---: |
| 768p、15s | 101.8s | 87.6s | 85.3s |
| 480p、5s | 5.79s | 6.18s | 5.74s |

因此短视频FP4 reference会慢于BF16，不能只选长视频收益。作者称90 tests通过、所测480p/768p视频与reference byte-identical；代码已核对测试契约，未独立运行，未取得覆盖所有seed/prompt/批大小/采样steps的结果。报告没有单独列SP/TP/网络和每组性能测试重复次数，保留未知。合入状态也不等于已进入某个正式release wheel。

### 适用性与局限

直接目标是MiniMax-H3家族的Pika H3 Flex NVFP4 FP4-attention QAD checkpoint；guard通过后才是本融合路径。原H3、FastH3各recipe、VSA sparse attention、不同head dim或其他视频模型需分别确认真实调用，并核对license/checkpoint来源；本次没有重新审计权重license，不能因代码merge宣称权重使用无限制。

对DeepSeek/Kimi/GLM文本模型，这是“量化应直接产出下游kernel所需layout”的通用启发，不是可直接替换MLA/DSA/KDA decode的实现。它既没有压缩网络中的KV，也没有实现视频SP low-precision A2A。可与 [[agent/research/inference/模型结构/H3多模态DiT结构与分布式部署基线|H3结构/分布式基线]] 对照真实dense/sparse分支，避免将DiT局部融合归为文本PD优化。

### 待验证

- 在B200/GB200固定torch/cuBLAS/FlashInfer版本复测真实Q/K，记录TF32、recipe、length、stride、D、batch与最终selected path。
- 覆盖token阈值两侧、长batch、mask/packed-varlen、none transform；查fallback是否意外吞掉预期收益。
- 分开测K mean、Q/K fusion、FA4和完整DiT；固定prompt/seed/steps，对480p/768p和长短视频报告中位数/波动、质量与字节parity。
- 核对QAD transform与权重元数据、正式发布依赖、其他H3 recipe；不能把reference parity替代BF16质量评估。

PR无关键技术原图，本条以固定源码和调用图为证据。

### 可追溯证据
- [code_verified] TF32-off Hadamard回退、recipe守卫；BF16 round和每16通道FP4/scale直写，非任意设置逐位一致。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/35d79a92b7d259277d16c3ff28b8e31fa9485861/fastvideo/attention/utils/nvfp4_fused_qk_quant.py#L55-L230)，锚点：available/supported guards L55-75；persistent quant kernel L125-230
- [code_verified] K mean为独立reduction，需保留PyTorch split次序；batch split有fallback，fake匹配scale view stride。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/35d79a92b7d259277d16c3ff28b8e31fa9485861/fastvideo/attention/utils/nvfp4_fused_qk_quant.py#L271-L401)，锚点：token mean split/reproduce、launch、custom op与fake strides
- [code_verified] 受支持时fusion否则reference，Q/K用原length切片进FA4；tests区分TF32 exact与FP32 helper近似和fallback。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/35d79a92b7d259277d16c3ff28b8e31fa9485861/fastvideo/attention/backends/flash_attn.py#L550-L588)，锚点：_forward_nvfp4及完整新增test_nvfp4_fused_qk_quant.py
- [author_reported] 单GB200、Pika H3 Flex、warm、NVFP4 DiT/decoder：768p15s reference87.6→85.3s，480p5s reference6.18→5.74s；均未本机复现。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2052)，锚点：Kernel time, End to end, Test Results；2026-11-04保存description

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-ad800e600633f81373:end -->

<!-- fetch-tech:evidence-68f5b92dcb52589ec6:begin -->
## 2026-11-07 · MiniMax-H3: fix FP4 torch.compile, extend FP4 precision overrides, support model CPU offload (#940)

来源：[原文](https://github.com/xdit-project/xDiT/commit/dab0d1f2a280a153b4e749a4bc45865fa96b17fa) | 原始日期：2026-11-03T11:30:20Z | 状态：default_branch_commit | 日报：[[agent/research/weekly/2026-Q4#2026-11-07|2026-11-07]]

### 问题与结论

补读 xDiT #940 的合入commit `dab0d1f2a280a153b4e749a4bc45865fa96b17fa`（2026-11-03）；已读7文件完整diff和固定SHA的runner/base/placement上下文。11月5日只做过diff核对且未发布，本次补齐成完整主题更新。

有三个相互关联的修正：把动态timestep padding到4以修复FP4+compile；扩大FP8保留层；仅卸载文本encoder，让DiT/VAE在量化前驻留GPU。**作者端到端验证只有MI350X，NVIDIA没有测试。**因此下文代码行为可核实，NVFP4质量/加速仍待NVIDIA验证。

本条延续本主题已有FastVideo kernel证据，但xDiT的override/compile/offload路线与FastVideo配置不同，不把两边收益相加。模型结构对照 [[agent/research/inference/模型结构/H3多模态DiT结构与分布式部署基线|H3结构基线]]；encoder缓存相关问题见 [[agent/research/inference/视频推理/H3条件编码缓存与失效契约|H3条件缓存]]。

### 技术实现

#### 为什么复制timestep比unbacked shape合适

H3把生成视频、生成音频、条件视频、参考音频最多4类noise level打包，只传不同timestep。原wrapper将长度标unbacked，torchao FP8 AdaLN量化需要判断activation dimension是否等于1，引起`Ne(u0,1)`无法guard。

`_pad_timestep`（L302–319）在graph外重复最后一行到长度4；`timestep_indices`不引用新行，重复已有row不改变per-tensor amax，因此不会因填充改变真实rows的量化scale。标量绕过；长度>4直接交给默认动态shape处理。这不是任意空tensor或任意更长shape都受“只编译一次”保证。

`_wrap_compiled_forward`（L322–360）按original signature绑定args/kwargs，修改bound timestep；VSA-H3 metadata priming也放graph外，因为从position_ids数值恢复geometry会device sync。最后必须用修改后的`bound.args/bound.kwargs`调用compiled forward。

#### 混合精度不是整网FP4

`_FP4_FP8_BLOCKS`保留50层中的0、1、25–49整层FP8；另外保留`attn.to_out.0`、`ff.net.2`、`adaln_proj.linear`叶子。Ref2VA继承同规则。作者按base checkpoint逐层误差调出来，不是全模型通用质量阈值；FastH3/Turbo/Ref2VA继承配置却未经同样端到端验证。CUDA使用NVFP4，ROCm为MXFP4，block大小与scale格式不同，FP8保留范围在NVIDIA上可能过于保守。

#### Offload的驻留与顺序

`place_pipeline_components`先fill weights，再将`_offload_resident_components()`指名的transformer/video VAE/audio VAE搬到local CUDA device，之后才调用CUDA的`setup_nvfp4_gemms`或ROCm的`setup_mxfp4_gemms`。它不会把整pipeline挪回GPU，也避免FP4在host上执行。

H3的`_enable_cpu_offload`只对text_encoder调用Diffusers `apply_group_offloading(...leaf_level)`；base参数为`use_stream=True`、`record_stream=True`、`non_blocking=True`，onload device来自当前rank。stream等待与allocator生命周期委托给Diffusers；本次没读其版本锁定实现，不编造event名称，也不声称三参数足以证明所有异步路径安全。

`_validate_config`拒绝group/sequential offload；model offload与Ulysses>1或fully_shard>1不兼容，提示改用text encoder TP。text TP必须1或等于Ulysses；这表示多GPU单独的并行策略，不能同时叠加单卡offload。Qwen3-VL在此只是H3的必要encoder依赖，不作为小Qwen独立研究。

### 调用逻辑

```text
xFuserMiniMaxH3Model 初始化/准备
  ├─ _validate_config -> 检查Ulysses、text TP与offload组合
  ├─ place_pipeline_components
  │    ├─ fill weights -> _offload_resident_components -> DiT/VAE到local GPU
  │    └─ CUDA setup_nvfp4_gemms / ROCm setup_mxfp4_gemms
  ├─ _enable_options -> H3._enable_cpu_offload
  │    └─ encoder leaf-level hook（stream/record_stream/non_blocking）
  └─ _compile_model（非FSDP分支）
       ├─ torch.compile(original_forward)
       └─ _wrap_compiled_forward
            ├─ signature.bind -> _pad_timestep -> 长度4
            ├─ VSA-H3 metadata priming（graph外，可能sync）
            └─ compiled_forward(bound args) -> warmup -> 后续denoise复用
```

### 证据与实验

代码锚点：`minimax_h3.py` L87附近override、L302/322 wrapper、L593–605配置、L622–641offload、L791–817compile；`base_model.py` L592–627；`loading/placement.py` L47–89。测试完整diff包括FP8 AdaLN、真实wrapper输入变化、驻留组件及不支持组合拒绝。

新accelerator test用width1024 FP8 AdaLN、timestep数量1/2/4、`fullgraph=True/error_on_recompile=True`；padding对eager真实rows用`torch.equal`，compiled-vs-eager用`atol=3e-2/rtol=1.6e-2`。所以“padding不改scale”和“整个compiled模型逐位相同”不是一个断言。

作者在PR head `579b838...`报告：MI350X gfx950、镜像v26.10.1；base MiniMax-H3 t2va，768×1344、124frames、50steps、BF16 attention、compile；单卡offload或Ulysses4+textTP4，在每rank allocator130GiB cap内完成。质量为四类prompt人工比较，未给PSNR/SSIM或统计CI；速度仅说仍快于FP8，未公布可核对的秒数，不引用数值speedup。

作者CPU单测1817 passed、CPU集成60 passed；单卡accelerator205 passed并有4个与main相同失败，多卡101 passed。以上是作者报告，当前Mac只静态阅读，未执行测试。检查原图/附件链接未发现可用的性能或质量对照图，因此本项不配装饰图。

### 适用性与局限

这条改动面向视频DiT，不是文本PD。通用经验是固定graph边界形状、量化前放置正确device、按组件确定offload；DeepSeek/Kimi/GLM不因此直接适用H3的timestep/FP8层规则。

模型权重条款与xDiT源码license分别核对：已有官方固定版本基线记载H3 Community License；今日HF model card刷新超时，未重新确认条款变化。不把代码Apache许可外推到权重。NVIDIA性能/质量、多卡offload、其他task/衍生checkpoint都保留验证缺口。

### 待验证

- NVIDIA Blackwell上分别比较NVFP4、FP8、BF16，固定seed/视频长度/steps与encoder策略，记录质量、首次编译和warm latency。
- 锁定Diffusers版本追leaf offload的stream等待、record_stream和异常退出，核对pinned host峰值与encoder每请求传输量。
- 让FP8保留层分别适配base、FastH3、Turbo和Ref2VA，不把继承默认值当验证结果。
- 验证FSDP走super compile分支时是否有等价的timestep保护，并独立测文本TP/SP交接。

### 可追溯证据
- [code_verified] graph外复制已有timestep到长度4、保留indices/scale，VSA geometry priming在graph外；FSDP另走super路径。：[证据](https://github.com/xdit-project/xDiT/blob/dab0d1f2a280a153b4e749a4bc45865fa96b17fa/xfuser/model_executor/models/runner_models/minimax_h3.py#L302)，锚点：_pad_timestep L302–319；_wrap_compiled_forward L322–360；_compile_model L791–817
- [code_verified] resident DiT/VAE先到local GPU再FP4量化；只有encoder用leaf-level stream offload，拒绝Ulysses/FSDP与model offload组合。：[证据](https://github.com/xdit-project/xDiT/blob/dab0d1f2a280a153b4e749a4bc45865fa96b17fa/xfuser/model_executor/models/runner_models/loading/placement.py#L47)，锚点：place_pipeline_components L47–89；H3 L593–641；base_model L592–627
- [author_reported] MI350X base t2va、768x1344x124、50steps/BF16 attention；130GiB cap和人工质量评价。NVIDIA明确未测试，其他task/衍生checkpoint未验证。：[证据](https://github.com/xdit-project/xDiT/pull/940)，锚点：Validation / End-to-end / Notes；2026-11-07保存API正文

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-68f5b92dcb52589ec6:end -->

<!-- fetch-tech:evidence-190cd82714d6840e30:begin -->
## 2026-11-08 · [perf] MiniMax H3: fuse VAE decoder QK RMSNorm and partial RoPE

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2041) | 原始日期：2026-10-30T20:05:53Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-08|2026-11-08]]

### 问题与结论

2026-11-08 补读 FastVideo #2041（2026-10-30创建、11月2日合入），固定head `783ff8187d6a88d0ba0650979b5a7583ad780560`。已读6文件完整diff、118行Triton kernel、测试和VAE attention上下文。

这次优化针对**视频VAE decoder**，将Q/K FP32 RMSNorm和partial rotate-half RoPE合为一次in-place kernel。默认关闭，开关`FASTVIDEO_H3_VAE_FUSED_QK_NORM_ROPE=1`。它不改变DiT选择器，也不启用VAE FP4 attention；源码明确`nvfp4_fa4=False`。相对本主题已有tile batching/FP4/compile路径，本条是独立的launch与数据搬运融合，不能直接相加收益。

### 技术实现

#### 张量和映射

Q/K是连续`[B,S,H,D]`，cos/sin为packed `[B,S,1,R]`；每program覆盖一个(batch,token)的HB个head，HB取不超过8且整除H的最大2次幂。生产测试D=64、H=32、R=48，不是所有维度都2次幂。kernel注释称RD也须2次幂，与测试R48不符；实际gate只要求D是2次幂，R正偶数且R<=D，记录以可见实现/测试为准。

program ID拆成head group与batch-token。一次加载Q，FP32平方求和/rsqrt；随后同一program处理K，最终写回原Q/K。旋转区前半读后半并取负，后半读前半；R以外cos=1、sin=0，保持norm后的passthrough。

#### 数值边界

设activation dtype为d，kernel执行：`u = round_d(x * rsqrt(sum(x*x)/D + eps))`，cos/sin也先round到d；两个RoPE乘积分别round_d，再相加并round_d。显式cast保留eager中间舍入，避免把整个表达式任意提升到FP32当作等价。但`tl.sum`与ATen归约树不同，最终不保证bitwise。

本次不执行Triton编译，不能仅凭源码cast证明所有compiler/FMA配置完全等价；以作者GB200 parity和实际测试边界为证。Q/K共用`norm_q.eps`，在本类constructor里norm_q/norm_k确实用同eps且无affine；外部改norm参数后需重新判断。

#### Gate与后续attention

`_can_fuse_qk_norm_rope`检查query CUDA/浮点/连续、key同shape/dtype/连续、有rotary、没有需追踪的Q/K梯度；`_rotary_tables_fit`检查cos/sin形状、同query device、连续和R范围。广播表、expand stride或其他未满足组合走eager。gate没有独立检查key.device，但正常forward中Q/K来自同一hidden_states投影；不能把helper当全面验证任意外部tensor的公开安全API。

`MiniMaxH3VideoAttention.forward`投影Q/K/V、unflatten后选择fused/eager，再调用dense backend的`forward(...,None)`；CPU使用SDPA。Triton写回与后续同CUDA stream消费按stream顺序衔接，本改动没有新增side stream或跨GPU通信。

### 调用逻辑

```text
MiniMaxH3VideoAttention.forward(hidden_states, rotary_emb)
  ├─ to_q / to_k / to_v -> unflatten [B,S,H,D]
  └─ env opt-in AND _can_fuse_qk_norm_rope
       ├─ true -> qk_norm_rope_()
       │    ├─ _heads_per_program -> Triton一维grid
       │    └─ _qk_norm_rope_kernel（Q、K各处理一次）
       │         ├─ FP32 RMSNorm -> round activation dtype
       │         ├─ rotate-half索引 -> 两乘积各自舍入
       │         └─ in-place store Q/K
       └─ false -> 两个eager RMSNorm -> _apply_rotary
  └─ dense attention消费Q/K/V -> flatten -> to_out
```

### 证据与实验

源码锚点：`minimax_h3_qk_norm_rope.py`完整kernel/launch；`minimax_h3_video.py` L282–343 rotary/gate、L346–423 constructor/forward；新增两份测试完整diff。

作者decode-only报告：单GB200、768×1344、FP16 autocast、tile batch8、一个loaded VAE、warm且交错比较；107frames 3.647→2.374秒、362frames 12.741→8.081秒，peak alloc分别约16.13/16.16GiB不变。107frames两次数据的所谓median更像上中位次序统计，不能当充分样本置信区间。

真实decode parity：约0.28%–0.29%的uint8值差一个code，PSNR约73.6dB。随机Q/K `[8,337,32,64]`、R48测试覆盖FP16/BF16、cls/register后缀；bit_equal门槛>0.9995，relative L2和最大误差另有界限。in-model测试名虽写one ULP，实际assert是`2*eps*max_abs(eager)`，不等于逐元素严格一ULP。

PR称GB200相关102 tests passed；独立GB200作者复核base H3 124frames整链路wall减1.70秒。没有完整软件版本、seed、端到端步数全矩阵或长视频质量指标，不把该秒数当通用保证。Mac未执行GPU/外部代码；PR没有可下载的原始性能/画质图，保留表格证据。

### 适用性与局限

适用于实际走这套H3 Video VAE attention的配置；不是DeepSeek/Kimi/GLM文本PD优化。对Wan/Hunyuan须重新核对norm、RoPE布局、head dim、table stride和encoder/decoder差别。NVFP4动态activation scale的decoder可能强制逐tile处理，不能把tile batch8的BF16/FP16条件套过去。

NVIDIA上有作者验证，仍须保留非bitwise输出。源码Apache-2.0与模型H3 Community License是不同范围；沿用 [[agent/research/inference/模型结构/H3多模态DiT结构与分布式部署基线|官方模型基线]] 的区分，今天不声称重新核实权重条款。

### 待验证

- 固定GB200软件栈，在107/124/362frames、tile batch1/8及NVFP4 decoder下分开测微kernel、VAE和端到端。
- 核对Triton生成指令的cast/FMA及R48非2次幂实际支持，修正文档假设后再扩shape。
- 量化误差报告视频时序/音视频同步/参考保真，不只用像素PSNR。
- 检查调用方Q/K alias、梯度、跨device和自定义norm修改；没有训练支持证据。

### 可追溯证据
- [code_verified] 按head group处理packed Q/K与rotary，FP32 RMSNorm后activation rounding，两个RoPE乘积分别舍入并in-place写回。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/783ff8187d6a88d0ba0650979b5a7583ad780560/fastvideo/models/vaes/minimax_h3_qk_norm_rope.py)，锚点：_qk_norm_rope_kernel / _heads_per_program / qk_norm_rope_，完整118行
- [code_verified] opt-in+shape/stride/grad守卫，不满足走eager；VAE强制nvfp4_fa4=False；测试R48与注释RD幂次要求不同。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/783ff8187d6a88d0ba0650979b5a7583ad780560/fastvideo/models/vaes/minimax_h3_video.py#L316)，锚点：rotary/gate L316–343；attention L346–423；新增两份测试完整diff
- [author_reported] 单GB200、tile batch8、FP16 autocast：107/362frames约35%–36.6% VAE耗时减少，约0.28%–0.29%像素code差1；非bitwise、非通用端到端保证。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2041)，锚点：Evidence / Parity / Independent GB200 verification

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-190cd82714d6840e30:end -->

<!-- fetch-tech:evidence-11cc30f0d4e7a8f3d9:begin -->
## 2026-11-09 · [perf] MiniMax H3: faster FP4 attention padding, uint8 VAE pixel path and cuDNN FP4 GEMMs

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2046) | 原始日期：2026-10-31T20:38:14Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-09|2026-11-09]]

### 问题与结论

FastVideo #2046（已合入，原始创建时间 2026-10-31，固定 head `2c0851fb240448a587a8b22741f54f9872cb2a23`）把 MiniMax H3 的几条推理路径放在同一个变更中：FA4 NVFP4 Q/K padding、GPU 端 uint8 VAE 输出、H3 NVFP4 `mm_fp4` 的 cuDNN backend、VAE tile batching、decoder block compile，以及可选的 cuDNN dense SDPA。

最确定的结论是：只改变内存填充、host buffer dtype 或 backend 选择而保持结果逐位一致的路径可以默认使用；改变 reduction order 的 VAE tile batching、decoder compile 和 cuDNN SDPA 仍然是质量/性能开关。这个 PR 的端到端证据来自单张 GB200、MiniMax-H3/Pika H3 Flex 的特定尺寸和配置，不证明任意 NVIDIA GPU、任意 H3 任务或多卡 VAE 都有同样收益。

### 技术实现

#### FA4 NVFP4 padding

FA4 的 `layout_128x4` 要求 sequence rows 对齐到 128。旧实现用 `F.pad` 填满完整的 padded Q/K；固定源码在 `_nvfp4_quantize_for_fa4_impl` 中改为分配未初始化 buffer，复制真实 rows，再只对 tail rows 做 `zero_()`。随后把 `[B,S,H,D]` reshape 成 `[B*S,H*D]` 调用 `nvfp4_quantize`，再将 scale-factor buffer 重排成 FA4 MMA 所需的 view。最后仍按原始 sequence length 切回，避免 padding rows 参与 attention。

#### H3 VAE 输出与编译

`decode_to_pixels` 接受 CPU `float32` 或 `uint8` output。uint8 路径在每个 decoded chunk 上执行 `(pixels * 255).clamp(0, 255).to(torch.uint8)`，然后按 batch/channel plane 拷入 host buffer；CUDA pinned buffer 可以使用 non-blocking copy，并在返回前只同步一次。unified-memory 的复用 buffer 在返回前会复制，避免调用方拿到下次 decode 会被覆盖的 storage。

等形状 spatial tiles 可以按 `FASTVIDEO_H3_VAE_ENCODE_TILE_BATCH` 合批；这改变 reduction order，只能说数值接近。`FASTVIDEO_H3_VAE_COMPILE_BLOCKS=1` 则把 `_run_decoder_block` 传给一个 `torch.compile(dynamic=False)` graph，让所有 36 个 decoder blocks 走同一个 compiled region；测试报告最多 2/255 像素差异、72 dB，而不是 bitwise parity。

#### cuDNN 路径的 layout guard

H3 dense attention 的 cuDNN SDPA 只对 CUDA、inference、FP16/BF16、无 mask、head dim 不超过 128 等条件开放。ATen cuDNN entry point 不携带 BSHD 的 shape metadata，直接传 contiguous BSHD 会静默按 BHSD 误读；helper 因此把 BSHD 变成 `transpose(1, 2)` 的 BHSD-strided view，调用 cuDNN，再转回 BSHD。该路径与 FA4 有不同 reduction order，不能当成逐位等价替换。

### 调用逻辑

```text
MiniMaxH3VideoDecodingStage.forward()
  └─ MiniMaxH3VideoVAE._decode_to_pixels(z, output)
       ├─ _decode_chunks(z)
       │    └─ decoder.forward(tile)
       │         └─ FASTVIDEO_H3_VAE_COMPILE_BLOCKS=1
       │              └─ compiled _run_decoder_block(block, hidden, rotary)
       ├─ denormalize_pixels(chunk).clamp_(0, 1)
       └─ _copy_chunk_pixels()
            ├─ uint8: GPU mul/clamp/cast
            ├─ per-plane copy_ into CPU output
            └─ decode_to_pixels return前同步当前 CUDA stream

FlashAttentionImpl._forward_impl()
  ├─ nvfp4_fa4
  │    ├─ _nvfp4_quantize_for_fa4(Q/K)
  │    │    └─ custom_op → pad tail rows → NVFP4 + FA4 scale layout
  │    └─ flash_attn_fp4_func(Q4, K4, V, QSF, KSF)
  ├─ cudnn_sdpa
  │    └─ BSHD → BHSD strided view → cuDNN SDPA → BSHD
  └─ existing FlashAttention path
```

上述 VAE 与 attention 分支来自固定源码；没有把未包含在 #2046 的音视频并行误写进本条。PR 描述明确说明 audio/video decode overlap 被另行拆出，等待独立 stream dependency、异常 join 和 runtime cleanup。

### 证据与实验

固定代码证据：FastVideo `2c0851fb240448a587a8b22741f54f9872cb2a23` 的 `fastvideo/attention/backends/flash_attn.py` 约 90-140、490-564 行；`fastvideo/models/vaes/minimax_h3_video.py` 的 `_copy_chunk_pixels`、`_decode_to_pixels`、`decode_to_pixels`；以及 PR 新增的 uint8 parity、tile batching、compile 和 cuDNN tests。

作者报告的主 A/B 是一张 GB200：base MiniMax-H3 T2V，768x1344、124 frames、6 steps、FA4 FP4 Q/K + FP8 PV、NVFP4 36-layer decoder，1 warmup + 3 timed generations。main 的 wall/DiT median 为 12.881/10.839 s，PR 为 12.803/10.783 s，8 个视频 md5 相同。FastH3 8-step V2 NVFP4、`h3_dit_vsa`、VSA 0.8、768x1344x124 的 CUTLASS vs auto→cuDNN DiT median 为 55.474 vs 55.093 s，md5 相同。逐项报告包括 padding -19 ms、uint8 -74 ms、encoder batching -0.72 s、decoder compile decode -46% 和 -4.9 GiB、cuDNN dense attention -2.2%。这些都是作者报告，本 Mac 没有 NVIDIA GPU，未复现。

新增测试由作者报告在 GB200 上共 867 项通过；本次只读固定 diff 和测试，没有执行外部仓库代码。

### 适用性与局限

对 MiniMax H3，FA4 padding 与 uint8 VAE path 是最直接、且有逐位测试的改动；cuDNN SDPA、tile batching 和 decoder compile 必须独立设置质量门禁。对 Wan/Hunyuan 等其他开源视频模型，GPU uint8 输出或 generic SDPA 的思想可能复用，但 H3 的 VAE shape、环境变量、FP4 layer profile 和 tile ownership 不能直接复制。

这不是文本 P/D 优化，也没有实现跨节点 KV 传输或视频 SP all-to-all。作者只给出 GB200 条件，不能外推到 B200、SM120、AMD 或多卡 VAE。尤其是 decoder compile 的像素差异与 cuDNN 的 rel-L2 差异不能被“8 个 md5 相同”的另一组默认配置覆盖。

### 待验证

- 在 B200/GB200 分别对 padding、uint8、tile batching、compile、cuDNN SDPA 做单变量 A/B，固定 seed、分辨率、帧数、steps、batch 和 output mode。
- 追多卡/SP decode 的 output buffer ownership、stream/event 依赖和 offload release；不能用单卡测试替代。
- 对 base H3、FastH3、Turbo、Ref2VA 分别记录 PSNR/SSIM 或视频质量指标，和 wall/DiT 时间一起报告。
- 核对 #2046 后续 PR 是否补上被拆出的音视频 overlap，并确认真实 error path 会 join 所有 CUDA work。

### 可追溯证据
- [code_verified] FA4 padding only zeros tail rows; H3 attention chooses NVFP4, cuDNN or existing FlashAttention through explicit runtime guards.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/2c0851fb240448a587a8b22741f54f9872cb2a23/fastvideo/attention/backends/flash_attn.py)，锚点：_nvfp4_quantize_for_fa4_impl and FlashAttentionImpl._forward_impl, fixed SHA 2c0851fb
- [code_verified] GPU uint8 conversion, CPU buffer streaming, tile batching and decoder block compile are present in the fixed H3 VAE implementation.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/2c0851fb240448a587a8b22741f54f9872cb2a23/fastvideo/models/vaes/minimax_h3_video.py)，锚点：_copy_chunk_pixels, _decode_to_pixels, decode_to_pixels, fixed SHA 2c0851fb
- [author_reported] GB200 H3/Pika measurements and 867 test result are author reported; no local NVIDIA reproduction.：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2046)，锚点：Summary, Evidence (one GB200), Tests

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-11cc30f0d4e7a8f3d9:end -->

<!-- fetch-tech:evidence-ef2746018c9990d678:begin -->
## 2026-11-10 · [perf] Add opt-in SM120 sparse attention forward kernel for MiniMax-H3

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2048) | 原始日期：2026-11-01T14:06:29Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-10|2026-11-10]]

### 问题与结论

FastVideo #2048 当前为 open，固定 head `442d75b3a2d2afa438991dc7d7ae2047f748fd3d`，base `ce970eb715215c79a169658d7aa6c8a96e64891e`。它为 MiniMax H3 的 VSA tile-64 forward 增加一个默认关闭的 Triton Gluon BF16 kernel，目标硬件是 RTX PRO 6000 Blackwell `sm_120`。

作者报告在单张 96 GB RTX PRO 6000、PyTorch 2.12.0+cu130、Triton 3.7.0、FastH3-8-Step-V2、BF16、1344x768、362 frames、24 FPS、8 次 DiT forward 上，相对 native Triton：sparse forward `346.87 -> 247.04 ms`（-28.78%），DiT `282.72 -> 244.05 s`（-13.68%），E2E `314.45 -> 276.73 s`（-12.00%）。这是作者报告，未在本机复现；路径明确不是 bit-exact，且只支持 eager、tile64、head dim 128。

### 技术实现

Gluon kernel 的每个 program 处理一个 query tile/head，使用四个 warps、`mma_v2` 做 QK/PV。Q/K/V 是 contiguous BF16 BHSD，Q/K/V 的长度都是 64-token tile 的倍数；VSA 原有的 mask 先由 `map_to_index` 转成每个 query tile 的 indices/counts，`variable_block_sizes` 保留每个 KV tile 的有效行数。

核心是两套 K/V shared buffers。先用 `cp.async_copy_global_to_shared` 提交当前 K 的两个 64-channel halves；K 完成后，提交当前 V，同时计算当前 QK。读完 K 后 barrier，提交下一 tile 的 K；V 的 copy group 根据是否有下一 tile 用 `wait_group(1)` 或 `wait_group(0)`，再 barrier 后执行 PV。这样下一 K 的 global-to-shared copy 与当前 softmax/PV 尽量重叠，而不会在复用 shared buffer 时覆盖仍被读取的 K/V。

softmax 使用 FP32 maximum/denominator，概率转 BF16 后做 MMA；输出转回 BF16，LSE 保存为 log2。空 selection 使用 normalizer=0 防止 `-inf - -inf` 产生 NaN，最终空行输出为零、LSE 为 `-inf`。

H3 backend 保留原有 tile selection/compression，只替换 fine attention：构造时拒绝 head dim !=128、causal、其他 fine override、FP4 或 PTX Blackwell override；compile path 直接拒绝，forward 也要求 tile64。调用前把 BSHD Q/K/V 转成 contiguous BHSD，kernel 输出再转回 BSHD。

### 调用逻辑

```text
MiniMaxH3VSAImpl.forward()
  ├─ pooled Q/K → H3 block mask → map_to_index(mask)
  ├─ BSHD logical Q/K/V → contiguous BHSD copies
  └─ block_sparse_attn_gluon_fwd()
       └─ _sm120_sparse_async_overlap2_fwd[Q_tiles, B*H]
            ├─ async K tile 0 → wait_group(0) → barrier
            ├─ async V tile 0 + async K tile 1
            │    ├─ mma_v2(Q,K) → FP32 online softmax
            │    ├─ barrier before K shared-buffer reuse
            │    └─ wait_group(1/0) → mma_v2(P,V)
            ├─ repeat selected tiles
            └─ BF16 output + FP32 log2-LSE
                 └─ transpose BHSD → BSHD; H3 untile/compression merge
```

上图中的 async copy、wait group、barrier、MMA 和 layout 转换均来自固定源码；没有把此单 GPU kernel 画成跨节点通信或 PD pipeline。

### 证据与实验

固定代码证据：`fastvideo-kernel/python/fastvideo_kernel/triton_kernels/block_sparse_attn_gluon.py`、`fastvideo/attention/backends/video_sparse_attn_h3.py`、`fastvideo-kernel/tests/test_vsa_gluon_forward.py`，固定 head `442d75b3a2d2afa438991dc7d7ae2047f748fd3d`。

kernel synthetic benchmark 使用 BHSD `[1,56,115328,128]`、sparsity 0.8、warmup 后 20 次；不含 mask/index creation 或 layout conversion。模型 benchmark 使用一个固定 prompt、seed 42、3 次 measured generation、同 AdaLN cache 与 CPU-offload，E2E 含 transfer、decode、save，不含 generator construction/warmup，二者 peak allocation 约 65.98 GiB。

数值测试对 native Triton 的 attention output 最大绝对误差 `0.000244140625`、RMSE `1.3047e-7`，log2-LSE 最大误差 `1.9073e-6`、RMSE `2.3576e-7`；模型层五个 prompt 的 mean MS-SSIM 平均 `0.638419`。注意这不是 native 与 Gluon 的逐帧等价证明，PR 自己也标明非 bit-exact。作者附带的原始 2 秒帧已归档到本条本地图片。

### 适用性与局限

对 MiniMax H3/ FastH3 在 RTX PRO 6000 SM120 上，代码路径和测量条件直接对应；对 H3 的 SM100/SM103、其他 head dim、tile128、训练、torch.compile、FP4 VSA 或多卡 SP 不适用。对 Wan/Hunyuan 等视频模型，只有 block-sparse forward 的接口思想可参考，mask geometry、tile size、质量门限都需重新核验。

它保留 H3 的 selection/compression，但需要额外 BSHD layout copies；作者 benchmark 的 sparse-forward数不等同于端到端省下的时间。Gluon 不是 CUDA 13.2/SM100 的替代路径，也没有 PD、KV 迁移或跨卡通信验证。

### 待验证

- 在同一 RTX PRO 6000 固定 commit 上重跑 kernel 20 repeats 与 H3 3-generation paired benchmark，保存每轮 CUDA event 样本、峰值显存和 seed。
- 对 tile64 的 partial/empty tiles、poisoned V padding、gated compression、不同 sparsity 和头数做质量矩阵；代码已有基础 contract tests，但未在本机运行。
- 对 H3 base/FastH3/Preview checkpoint 分别测视频质量与时间，不把一个 prompt 的 MS-SSIM 平均数当作全面质量结论。
- 测 layout copy、mask/index、kernel、DiT、VAE、save 的独立耗时，确认 -12% E2E 的瓶颈分解。

### 可追溯证据
- [code_verified] SM120 path uses BF16 mma_v2, two K/V shared-buffer pairs, cp.async wait groups and barriers around K/V buffer reuse, with empty-row handling.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/442d75b3a2d2afa438991dc7d7ae2047f748fd3d/fastvideo-kernel/python/fastvideo_kernel/triton_kernels/block_sparse_attn_gluon.py)，锚点：_sm120_sparse_async_overlap2_fwd and gluon_block_sparse_attn_forward
- [code_verified] H3 preserves VSA selection but requires eager tile64 head128 non-causal inference and rejects compile/conflicting overrides.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/442d75b3a2d2afa438991dc7d7ae2047f748fd3d/fastvideo/attention/backends/video_sparse_attn_h3.py)，锚点：FASTVIDEO_H3_VSA_GLUON guards and forward dispatch
- [code_verified] Tests compare native Triton and dense reference within tolerance and cover empty/invalid contracts; they do not establish bitwise video equivalence.：[证据](https://github.com/hao-ai-lab/FastVideo/blob/442d75b3a2d2afa438991dc7d7ae2047f748fd3d/fastvideo-kernel/tests/test_vsa_gluon_forward.py)，锚点：native/reference parity, empty tiles, poisoned padding and contract tests
- [author_reported] RTX PRO 6000 SM120 kernel/DiT/E2E measurements and five-prompt SSIM are author reported; no local NVIDIA reproduction.：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2048)，锚点：Test Results, benchmark table and SSIM test

### 本地图片
![[agent/research/assets/images/eb6ed0b3d4d17741/e1fc9d2865f1d5ec0214.png]]

图1：FastVideo #2048 作者对比帧：native Triton，固定prompt/seed的约2秒画面。（[原始来源](https://github.com/user-attachments/assets/aae03d14-282a-4713-a3e0-beae129bae81)）

![[agent/research/assets/images/eb6ed0b3d4d17741/0ae6b3e6a714540b6e59.png]]

图2：FastVideo #2048 作者对比帧：Gluon SM120路径，固定prompt/seed的约2秒画面。（[原始来源](https://github.com/user-attachments/assets/ce8b89b8-a744-4842-be06-dfdeb4a8e8cd)）
<!-- fetch-tech:evidence-ef2746018c9990d678:end -->

<!-- fetch-tech:evidence-d29f1435bb7d5a4187:begin -->
## 2026-11-11 · [None][feat] Load pre-quantized ModelOpt NVFP4 and FP8 MiniMax-H3 checkpoints

来源：[原文](https://github.com/NVIDIA/TensorRT-LLM/pull/21089) | 原始日期：2026-10-27T07:35:11Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-11|2026-11-11]]

### 问题与结论

补读 TensorRT-LLM #21089，2026-10-27创建、当前open；固定head `b165cf931825a163851ad79c8cd43d3ea1deaf88`，base `7d8d94684c4b3b03c835c82c75be290f051a29f6`。4文件完整diff/新增测试及同SHA model、config、quantization loader已读。

本主题已有FastVideo attention/VAE与xDiT混合精度记录；本次补的是**TRT-LLM H3 ModelOpt预量化checkpoint的加载契约**。旧代码不仅拒绝静态NVFP4/FP8，还会错误切分标量scale、对ignore列表保留的FP32媒体投影喂BF16。修复让权重、scale和排除列表按导出方式接入。它不是新FP4 GEMM，也不是模型无损量化证明。

结构和开放边界沿用 [[agent/research/inference/模型结构/H3多模态DiT结构与分布式部署基线|H3基线]]；本次只读源码/元数据，没有下载或运行模型权重。代码Apache-2.0不能替代模型权重自身条款。

### 技术实现

#### 配置优先级决定用哪个recipe

固定`DiffusionPipelineConfig._resolve_quant_config`优先显式user算法，否则读取checkpoint的`quantization_config`。`load_diffusion_quant_config`从首个config_group解析weight/activation dynamic标记、group_size和`ignore`；完整混合per-layer解析还是TODO。简单字典`{quant_algo: NVFP4}`没有config_groups时默认dynamic weights/activations，且没有继承checkpoint ignore。

`dynamic_weight_quant`表示加载时是否把高精度weights量化，不等同于每次forward的activation动态量化。已packed的NVFP4 weights会由loader识别并保留，显式override仍可能改变activation scales和量化模块覆盖面。用户要按原导出recipe加载时，不能额外套同名算法就认为等价。

H3 constructor新增静态NVFP4和per-tensor FP8资格；FP8_BLOCK_SCALES静态仍不在支持集。动态NVFP4继续要求`force_dynamic_quantization`，因为动态weight loader不校准`input_scale`。

#### SwiGLU切分按语义，不按所有tensor的第0维

Diffusers fused输入按`[up,gate]`排列，TRT GatedMLP按`[gate,up]`收取。`_remap_feed_forward_weights`只对suffix为weight/bias/weight_scale且dim>0、shape[0]>1的tensor沿输出行切分；实际NVFP4 weight为uint8 `[N,K/2]`，block scale为E4M3 `[N,K/16]`。

`weight_scale_2`、`input_scale`等per-tensor标量以及输入侧`pre_quant_scale`直接共享给两半；per-tensor FP8的scalar `weight_scale`也共享。随后loader用`params_map`将gate/up和Q/K/V重组为目的module。共享标量是同一fused矩阵recipe的要求，不是把任意不同scale的QKV强行拼在一起。

已读loader静态guard：它主要拒绝“目的quantized buffer遇到高精度weight且缺相应scale”的情况；不能推断它完整验证任意损坏packed checkpoint。新增synthetic NVFP4测试用随机packed bytes及单独构造scale，只检查load/forward有限、幅度合理，**不是原BF16权重round-trip等价测试**。

#### 媒体投影逐模块决定dtype

`_projection_input(projection, hidden_states)`检查`has_any_quant`：量化projection用model dtype，未量化用FP32。`post_load_weights`保持未量化`proj_in/audio_proj_in/proj_out/audio_proj_out`与time_embedder的FP32。不能用全局“NVFP4”标签推断所有Linear的dtype，ModelOpt ignore会使它们不同。

### 调用逻辑

```text
DiffusionPipelineConfig.from_pretrained(checkpoint, user config)
  └─ _resolve_quant_config -> checkpoint recipe 或 explicit override
       └─ MiniMaxH3Transformer3DModel constructor
            ├─ static/dynamic资格与input_scale guard
            └─ load_weights
                 ├─ _remap_feed_forward_weights
                 │    ├─ 输出行weight/block scale -> split up/gate
                 │    └─ 标量/input-side scale -> 两支共享
                 └─ DynamicLinearWeightLoader.get_linear_weights
                      └─ load_linear_weights -> static guard / 必要时dynamic quant
                           └─ Linear.load_weights -> post_load_weights
                                └─ forward: _projection_input逐模块cast -> DiT -> 媒体输出
```

这是固定Python加载/forward链；此PR没有新增独立CUDA stream、event同步或跨节点通讯，不把load-time量化误画成异步PD搬运。

### 证据与实验

源码锚点：model L669-698资格、L1062-1091 remap、L1093-1179加载/dtype；config L297-390优先级和parser；loader L156/226/306/359对应static检查、动态资格、fused NVFP4同scale和最后load。新增测试包括scalar共享、真实constructor资格、ignore投影dtype、synthetic checkpoint load+一次forward；不是所有checkpoint和并行组合都通过的证明。

作者报告 NSC B200，544×960、124frames、27steps、seed42、VANILLA attention、torch.compile开启但CUDA Graph关闭；ModelOpt导出各300个quantized linears。未给完整CUDA/Torch版本、batch/TP/SP和重复次数，不补猜：

| 路径 | 稳态Transformer step | 相对BF16视频 LPIPS / PSNR / SSIM |
| --- | ---: | --- |
| BF16 | 1.046s | baseline |
| checkpoint静态NVFP4 | 0.672s（1.56x） | 0.393 / 17.7dB / 0.688 |
| checkpoint per-tensor FP8 | 0.791s（1.32x） | 0.286 / 20.1dB / 0.755 |
| explicit dynamic NVFP4 override | 0.730s（1.43x） | 0.477 / 17.0dB / 0.634 |

这是Transformer单步，不是整段视频生成加速；FP8在shared node、其他臂exclusive，跨臂可比性有局限。静态NVFP4比override更快与无每call amax相符，但exclude/activation recipe也改变了，不能把差异全部归因于一个kernel。SSIM/LPIPS只描述样本与BF16的差异，不能替代大样本画质、时序稳定性和prompt遵循评价。

作者称CPU remap checks及B200 constructor/projection checks通过，新load-forward测试注明B200 CI/R200 local；本轮未刷新实际CI日志，不引用自动review评论为已证实pipeline结果。Mac未执行任何外部仓库代码/GPU测试。PR没有可归档的关键图片，使用真实表格和源码图。

### 适用性与局限

直接目标为TRT-LLM MiniMax-H3的ModelOpt NVFP4/per-tensor FP8 checkpoint，SVDQuant仍为后续事项。FastVideo/xDiT的layout和recipe不同，不能直接复用配置或相加speedup。也没有DeepSeek/Kimi/GLM文本模型、P/D或多GPU视频通信收益实证。

同日额外核读FastVideo #1780完整4文件diff（`e1cf5abe7afa129e99772c332f752589c850bfaa`）：H3 `.ff.fc_in/fc_out`用true suffix接线，报告requested-but-unmatched参数，并拒绝FP8 converter把多shard FSDP参数变成纯local buffer。它说明“实际量化覆盖率”同样是recipe的一部分；此项仅代码核读，未另计完整深读。

### 待验证

- 固定真实checkpoint的config/hash，核对weight/block/global/input scales和ignore集合，明确static与override的差别。
- 覆盖缺失packed scale、不同QKV全局scale、1D/one-row scale、不同TP布局；新增synthetic有限值测试不充分。
- 用一致exclusive节点和重复测量分别比较加载时间、compile、warm DiT、VAE和完整视频，配多prompt/seed质量统计。
- 将实际量化模块/参数覆盖记录与FSDP/SP布局一起保存，避免“开启量化但FFN未转换”或移除受管参数后丢失all-gather。

### 可追溯证据
- [code_verified] H3允许static NVFP4/FP8；按suffix/shape分行，scalar/input-side共享，ignore projection继续FP32。：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/b165cf931825a163851ad79c8cd43d3ea1deaf88/tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py#L1062)，锚点：constructor L669-698；remap/load/projection/post_load L1062-1179
- [code_verified] user显式算法优先于checkpoint recipe，dynamic weights和activations分开；packed weights可保留但override仍改变recipe。：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/b165cf931825a163851ad79c8cd43d3ea1deaf88/tensorrt_llm/_torch/visual_gen/config.py#L297)，锚点：_resolve_quant_config/load_diffusion_quant_config L297-390；loader.py L156/226/306/359
- [code_verified] synthetic NVFP4用随机packed bytes测试有限值/幅度和接线，不是BF16 round-trip质量证明。：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/b165cf931825a163851ad79c8cd43d3ea1deaf88/tests/unittest/_torch/visual_gen/test_minimax_h3_transformer.py)，锚点：新增static config/remap/projection/load-forward tests完整diff
- [author_reported] 1.046→0.672秒为Transformer step，FP8共享node且软件/重复次数未全报；视频质量指标不可当无损。：[证据](https://github.com/NVIDIA/TensorRT-LLM/pull/21089)，锚点：Validation：B200、544x960/124frames/27steps、seed42、VANILLA、compile on/graph off
- [code_verified] true suffix补H3 FFN覆盖，未匹配参数可见，多shard FSDP转换受拒；仅额外代码核读。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/e1cf5abe7afa129e99772c332f752589c850bfaa/fastvideo/layers/quantization/fp8_config.py)，锚点：额外#1780完整4文件diff，fp8_config/fsdp_load与两份测试

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-d29f1435bb7d5a4187:end -->

<!-- fetch-tech:evidence-468537a9c875bdf483:begin -->
## 2026-11-14 · [perf] MiniMax H3: decode eight VAE spatial tiles per call by default

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2040) | 原始日期：2026-10-30T20:05:48Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-14|2026-11-14]]

### 问题与结论

2026-11-14在本主题追加FastVideo #2040历史补读，原始2026-10-30、11月2日更新，当前merged。固定head `faf4581d9685ef2e84296021ea3ac264a9915ec2`、base `d9e6c3eb82a16250fe17747d6dc797243bd8012f`。完整7文件diff及新增测试、VAE decode/chunk、parallel gate、NVFP4 linear上下文已读。

已有空间tile batching代码，这次把默认每call tile数从1改为8，并增加动态NVFP4 activation scale强制逐tile保护。关键点是：**空间tile数学上独立，不代表动态量化后跨tile仍独立**。单call全局amax会随参与的tile改变，不能用BF16的batch不变性论证动态NVFP4也bitwise一致。

本条补充原主题的tile batching、Q/K融合和量化加载分析；它是视频VAE decoder路径，不是文本模型PD，也不直接优化DiT。

### 技术实现

#### 默认批量与实际可用批量

`FASTVIDEO_H3_VAE_TILE_BATCH`默认8，`_tile_batch_size(decoder)`先遍历`nvfp4_linears`，任一层`act_scale=="dynamic"`即返回1，否则返回`max(1,env)`。它会覆盖用户设8的意图，以保持动态scale边界。static/unit或普通Linear通过此gate，但这不是对任意校准状态、backend和shape逐位等价的证明。

`NVFP4DecoderLinear._activation_global_sf`在dynamic时返回None；`nvfp4_linear_inference`把x展成二维后对**整个call**调用`_global_sf(x2d)`。合并8个tile会改变统计集合，影响scale、FP4舍入和输出。static使用持久input_amax，unit用1，因而不以本次batch内容确定全局scale。校准会更新input_amax，今天的测试不覆盖任意训练/校准组合。

#### 等尺寸tiles、拆分与输出所有权

`_decode_clip`只在所有y tile长度相同且所有x tile长度相同时批量化。按空间位置构造latent views，将最多per_call个tile沿batch维cat，做投影和decoder，马上clone，再按原z的batch数split，恢复行列次序并stitch。边缘tile大小不一则保留逐tile路径。

clone不是多余拷贝：reduce-overhead compile的输出可能驻留CUDA Graph pool，下次replay会覆盖；必须在保留多个批次结果前取得独立storage。compiled stitch输出同样要clone才可跨时间chunk保存。批量化减少decoder调用数，代价包括较大的中间activation和这些已有所有权拷贝。

时间chunk仍由`_decode_chunks`按原padding、temporal overlap和blend规则产生。`decode_to_pixels`逐chunk拷到调用者CPU FP32 buffer；pinned输出允许nonblocking copy，finally在返回或异常处理前同步当前CUDA stream。该旧head的输出校验仍是CPU FP32，不要把本主题后续uint8实现倒灌进它。

#### 与多卡tile split的互斥条件

`_tile_split_applies`要求env打开、use_tiling、tile helper未compile、B=1、无grad且**有效tile batch为1**。文档建议显式设`TILE_BATCH=1`；实际代码改为`_tile_batch_size(vae.decoder)`，所以动态NVFP4会自然满足这一项，但其余gate仍须通过。默认8的普通decoder不会使用这个per-tile replay分发分支。

### 调用逻辑

```text
decode_to_pixels(latents, CPU FP32 output)
  └─ _decode_to_pixels → _decode_chunks
       ├─ temporal padding / overlap规划
       └─ _decode_clip(one temporal chunk)
            ├─ _tile_batch_size(decoder)
            │    ├─ 发现dynamic NVFP4 activation scale → 1
            │    └─ 否则max(1, env默认8)
            ├─ 等尺寸且per_call>1
            │    └─ cat空间tiles → project → decoder → clone
            │         └─ 按原B split → 按网格恢复 → stitch
            └─ 其余: 每tile decoder → stitch
       temporal blend / 截断 → yield chunk
       denormalize/clamp → _copy_chunk_pixels
  finally: 若异步拷贝 → current_stream.synchronize() → 返回

多卡tile-split资格
  └─ TILE_PARALLEL && tiling && !compiled && B1 && no_grad
       └─ effective tile batch==1才重放逐tile并行分发
```

### 证据与实验

代码锚点：`minimax_h3_video.py` L539-549、823-895、968-1001、1046-1065、1154-1176；`minimax_h3_nvfp4_decoder.py` L70-100、281-305；`minimax_h3_parallel.py` L251-256；`test_minimax_h3_video_vae_streaming.py`新增测试。全部为作者报告或静态核读，未本机运行。

| 作者实验 | 条件和限制 |
| --- | --- |
| Decode-only | 单GB200，768×1344，FP16 autocast，真实视频经随附VAE编码的latent，loaded VAE/warm，交错臂；不是整片DiT速度 |
| 107frames/32latent | batch1为5.419/5.380/5.435s；batch8为3.658/3.685/3.649s；中位5.419→3.658s，约-32.5% |
| 362frames/107latent | batch1为18.203/18.294s；batch8为12.765/12.763s；作者列18.294/12.765为median，实为两点中的较大值，不能当标准偶数样本中位数 |
| 显存 | FA2/FA4峰值约+0.70GiB；SDPA首次差值107frames+1.31GiB、362frames+2.09GiB，后端不能混用 |
| 一致性 | 生产shape的uint8 frames逐位一致，另有FP32 torch.equal/max_abs0；其他geometry可能改kernel选择，不是数学上的bitwise保证 |
| 独立GB200/SDPA | 3 warm交错runs：107frames6.25→3.73s，362frames18.35→13.02s；base H3 768×1344×124、6 forwards E2E36.51→33.91s（约-7.1%） |
| 单元测试 | 作者称97 passed；tiny CPU VAE以atol1e-6比较batch1/8。dynamic_probe只是附加NVFP4模块以触发gate，并未把它接进真正decoder计算 |

PR标题/开头提到Pika约16%整片收益，不能替代完整base H3复核的约7.1%或decode-only约30%口径。完整CUDA/PyTorch/driver、各arm的所有attention配置、prompt/seed与checkpoint revision未全部给出。无相关原图可下载；不把表格重绘为作者图。

### 适用性与局限

适用于FastVideo这套MiniMax-H3 Video VAE的等尺寸空间tile场景。对动态NVFP4，它保留逐tile行为，因此不应期待batch8加速；对不同H3 checkpoint、尺寸、attention backend、compiled helper及多卡SP需要独立测量。代码开源与H3权重使用范围是不同事项，本轮不重新断言权重许可。

此前 [[agent/research/inference/量化/视频NVFP4量化的有效mask与零scale契约|mask与零scale]] 管理无效lane统计；本条即使全部lane有效，合并tiles仍改变动态global scale域。两者不能互相替代。

### 待验证

- 在真实dynamic/static/unit NVFP4 decoder上分别比较逐tile与batch，并检查跨tileamax耦合，不能只用probe gate测试代替量化数值测试。
- 覆盖边缘不等尺寸、B>1、编译输出pool复用、异常时pinned buffer释放和多卡tile-split，确认所有权与完成条件。
- 独立报告DiT、VAE、CPU输出拷贝与E2E；记录warmup、逐次时长、标准中位数、峰值/保留显存及质量指标。
- 与本主题Q/K融合、uint8输出、NVFP4加载逐项做消融，不能把不同日期/配置的速度收益相加。

### 可追溯证据
- [code_verified] dynamic量化强制batch1，等尺寸才batch；graph pool输出clone及pinned copy返回前同步。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/faf4581d9685ef2e84296021ea3ac264a9915ec2/fastvideo/models/vaes/minimax_h3_video.py#L539)，锚点：L539-549 gate；L823-895 batching/clone；L968-1001 chunk；L1154-1176 finally sync
- [code_verified] dynamic scale跨整个call统计，tile合批会改变语义；probe测试仅触发gate，不验证真实NVFP4输出。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/faf4581d9685ef2e84296021ea3ac264a9915ec2/fastvideo/models/vaes/minimax_h3_nvfp4_decoder.py#L70)，锚点：L70-100/281-305；parallel.py L251-256；新增streaming测试全文
- [author_reported] GB200 768x1344 warm decode节约约30%但增显存；独立base H3 6forwards E2E36.51→33.91s；两样本median标注非标准偶数中位数。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2040)，锚点：Evidence表、Caveat、Independent GB200 verification

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-468537a9c875bdf483:end -->

<!-- fetch-tech:evidence-9f6a6c07bb6acb368d:begin -->
## 2026-11-16 · [perf]: FastH3 Spark follow-ups: AdaLN cache in recipes, opt-in dense NVFP4 Omni prefix

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2107) | 原始日期：2026-11-14T02:29:49Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-16|2026-11-16]]

### 问题与结论

2026-11-16追加FastVideo #2107（11月14日merged）到本H3技术主题。head `97ed424b3f9b24ae257320fb2aca75eb5735a34f`，base `e57464a063de617027a846df9f686225b1b6cdb5`。完整12文件diff与新增测试、同SHA VSA调用、decoder API和transformer cache/fused-driver上下文已读。

本条有两层不同性质的变化：Spark recipes启用已有AdaLN cache是作者报告的精确优化；默认关闭的`FASTVIDEO_H3_VSA_PREFIX_DENSE_FP4`把Omni dense prefix Q/K/V改为NVFP4，是近似路径。随后producer直接产生同样的FP4 codes/scales，才相对原FP4路径逐位一致。**“producer融合exact”不代表“FP4相对BF16无损”。**

#2101虽显示merged，却合到退役stack分支；#2107才将后续改动带到main。当前merged不等同所有发布包都已包含。

### 技术实现

#### AdaLN cache与cross-block资格

recipes加`FASTVIDEO_H3_ADALN_CACHE=1`，复用resident per-timestep modulation。固定transformer以timestep values、temb shape/dtype为key，并把cache搬到当前device。只有cache打开、BF16、fusion资格满足、blocks没被compile/wrap或挂hook、且没有token reduction时才进cross-block driver。

因此“打开AdaLN就一定融合全部blocks”不成立，昨天的token reduction路径会保留per-block执行。这是DiT调制cache，不是 [[agent/research/inference/视频推理/H3条件编码缓存与失效契约|文本conditioning缓存]]；其长期权重reload失效协议本次未完整审计。

#### Prefix FP4的数值链不能跳过中间舍入

prefix是非生成video query区域，本来对所有有效K/V做dense attention。新`dense_fp4_prefix_attention`支持CUDA BF16、head_dim128、SM major12、no_grad且不在compile中；内核API完整才使用直达路径。producer绕过BF16存储的更窄优化主要限定GB10 (12,1)、tile128、FP8 prefix、smooth_k、active compression gate和对齐shape。

Q producer先保留norm/RoPE后的BF16舍入，再模拟原per-token FP8 roundtrip，再一次BF16 round，才转每16值E2M1与E4M3 scale。K producer对原本应写出的smoothed/FP8-roundtrip BF16值做同样NVFP4编码；并非直接从高精度Q/K重算量化，舍入顺序是bit-parity契约的一部分。

K code按32行permutation，scale按128x4 swizzle；V按destination→source映射gather，可再经value_index跳转，并沿16token方向量化成transposed codes/scales。Q/K按channel分组、V按token分组，不能交换布局。

#### Padding不是有效key

K/V长度pad到128倍数，kernel的KL仍传真实valid keys。零K/V若被softmax当有效行，即使V为零也会进入分母、改变输出。K的swizzled尾部槽位可能落在逻辑n_valid之前，因此从首个可能含tail的32-row code块及64-row scale块整块清零，再填有效数据，不是简单清logical suffix。

直达路径接受prequant Q/K/V，避免通用wrapper里的F.pad、Q copy及三次re-quantize，输出裁回原query长度。P量化选择从resolved two-level配置转为single-level参数，不能只读全局env覆盖调用方选择。

如果Q producer已跳过BF16 prefix store，dense kernel却decline，调用链显式报错，避免fallback读取未写tensor；若Q仍保留而K/V省略，才可回raw unsmoothed K/V路径。prepared Q存在但没有配套prepared K/V也拒绝。当前没有新增跨stream协议，依赖原有PyTorch/Triton执行流顺序，不声称异步发送或通信融合。

### 调用逻辑

```text
Spark recipe启AdaLN cache
  └─ transformer.forward → key(timestep,shape,dtype)
       └─ 满足无compile/hook/token-reduction等条件 → cross-block driver

vsa_fp4_attention
  ├─ resolved prefix/smooth/gate/SM检查
  ├─ prepare_pooled_queries
  │    └─ norm/RoPE → BF16 → FP8 roundtrip → BF16 → prefix FP4 codes/scales
  │         └─ 路由确定时跳过BF16 prefix写回
  ├─ pool_quantize_prefix_kv
  │    ├─ smoothed K → permutation/swizzle → 直接FP4
  │    └─ valid-index gather V → transposed FP4，pad尾部
  └─ _fp4_fine_attention → _prefix_dense_attention
       └─ dense_fp4_prefix_attention(prequant, KL=n_valid)
            ├─ 合格 → blockscaled_fp4_attn → 裁回QL
            └─ decline且BF16 Q已省略 → 抛错；不能读未初始化fallback
```

### 证据与实验

新增`prefix_attention.py`完整70行，`kv_pool.py`/`query_pool.py`全部diff，`minimax_h3_vsa_fp4.py` L362-415与L589-752；`fastvideo-kernel/attn_qat_infer/api.py` L139-179、367-411核KL传递；transformer L1436-1456、1605-1684核cache/driver资格。

| 作者实验 | 条件与边界 |
| --- | --- |
| 平台 | 单GB10/DGX Spark，832×480、124frames、24fps、8DiT forwards、视频+音频、fast8L decoder，seeds0/1/2 warm，synced timers |
| 精确cache | T2AV35.1→33.84s；Omni132.5→131.04s，对比#2015路径，作者称latents/audio逐字节相同 |
| 近似prefix | Omni131.04→102.98s；producer直出进一步94.81s；总1.38x是相对exact cache路径，非单纯融合倍率 |
| 质量 | frames相对exact为20.5/21.0/23.7dB；未给大样本人评/音画同步，不能仅凭PSNR保证可接受 |
| Prefix微测 | q14848/kv29184：BF16 SDPA138.1ms，dense FP455.3ms；不等于整片2.5x |
| KL实验 | q1024/k1000及q14848/k29076，KL=n_valid时padded/unpadded逐位相等；误传padded时max差3.9e-3/2.4e-4 |
| 测试 | 作者GB10 147pass；新增codes/scales与CUDA quantizers parity、tail/gather/P参数和padded attention测试；本机未运行 |

完整driver/PyTorch/CUDA版本和每seed重复次数未完整给出；只有单Spark配置，没有多卡SP或其他consumer卡验证。源材料没有可核实原图，不用生成图补足。

### 适用性与局限

直接适用是对应FastH3 Omni Spark recipe与in-tree SM12x接口；通用helper接受major12不等于所有SM12x都跑过测试。用户目标H3下的Ref2VA、音频prefix、不同KL、FP8/NVFP4 checkpoint或混合attention schedule必须分别确认。

与 [[agent/research/inference/量化/视频NVFP4量化的有效mask与零scale契约|有效mask与零scale]] 关联：mask在quant统计和softmax两个阶段均须正确。与本主题VAE批处理不同，此处是DiT prefix attention，不会直接加速VAE。论文式“近无损”与此PR的bitwise标签都必须注明各自baseline。

### 待验证

- 对Q/K/V prequant布局、partial tail、value_index、两级P、fallback与省略store组合做固定SHA测试，主动poison未写区域。
- 在GB10以外SM12x核kernel与producer资格，分开测conversion、attention、DiT和E2E，不叠加不同profile倍率。
- 同seed比较参考身份、字幕、音频和时序稳定性，明确FP4质量代价；不以与FP4 reference相同代替BF16保真。
- 核对AdaLN cache的权重变化/LoRA/设备切换失效条件；与token reduction、compile及多卡SP分别测试兼容性。

### 可追溯证据
- [code_verified] SM12x/BF16/head128/eager资格，prequant直达及有效KL/P模式，未证明相对BF16无损。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/97ed424b3f9b24ae257320fb2aca75eb5735a34f/fastvideo/models/dits/minimax_h3_fusions/prefix_attention.py)，锚点：完整70行；attn_qat_infer/api.py L139-179与367-411
- [code_verified] producer保留舍入链、K swizzle尾部零化、V gather布局；已省略BF16 Q时不能回退读未写tensor。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/97ed424b3f9b24ae257320fb2aca75eb5735a34f/fastvideo/models/dits/minimax_h3_vsa_fp4.py#L658)，锚点：L362-415、L589-752；query_pool/kv_pool全部diff及新增测试
- [code_verified] AdaLN cache是cross-block必要但非充分条件，token reduction/compile/hooks等继续限制。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/97ed424b3f9b24ae257320fb2aca75eb5735a34f/fastvideo/models/dits/minimax_h3.py#L1605)，锚点：L1436-1456和L1605-1684 cache/cross-block guards
- [author_reported] GB10 832x480x124，8forwards，3seeds warm；Omni131.04→94.81s包含近似FP4及producer，frames20.5-23.7dB；硬件未本机复现。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2107)，锚点：Results / Test evidence

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-9f6a6c07bb6acb368d:end -->

<!-- fetch-tech:evidence-876ce1ade644a1163e:begin -->
## 2026-12-02 · perf(gfx942): default FLUX.1, FLUX.1-Kontext, FLUX.2, FLUX.3-klein-base, MiniMax-H3 and Qwen-Image to AITER MHA v4 BF16 with split-KV

来源：[原文](https://github.com/xdit-project/xDiT/pull/1052) | 原始日期：2026-12-01T13:18:15Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-12-02|2026-12-02]]

### 问题与结论
xDiT 已合入 H3 基础模型的 gfx942 默认后端选择；八张 MI325X 的单次生成从 41.815 秒降至 39.689 秒。

### 技术实现
minimax_h3.py 的 _customize_settings 仅在基础模型且未开 hybrid attention schedule 时调用 prefer_mha_v4。后者检查架构、注册后端可用性及 AITER 的 kv_splits 参数，再写入 AITER_BF16 和 auto 默认值。显式指定 attention_backend 优先。

### 调用逻辑
```text
H3 基础 runner._customize_settings
  └─ 非 hybrid → prefer_mha_v4(settings, auto, gfx942=True)
       ├─ 检查 gfx942/gfx950、AITER 和 kv_splits
       └─ 写入默认 BF16 后端及自动 split-KV 策略
```

### 证据与实验
作者在八张 MI325X、AITER b2bca5da1、编译模式、未显式选后端的 release 配置下，依次测 main、补丁、main。H3 每侧一次，为 41.815、39.689、41.819 秒。表中未给 H3 的 PSNR、视频长度、分辨率或并行度分解。 [固定源码](https://github.com/xdit-project/xDiT/blob/58e4307b0213e554e70c918fe0d3126ac4c9bf27/xfuser/model_executor/models/runner_models/base_model.py#L331-L346)

### 适用性与局限
该开关位于视频扩散 attention 路径。结果仅适用于测试的 AMD 配置，不能换算为 NVIDIA 性能；自动策略也不能证明每次算子都进行了切分。

### 待验证
固定分辨率、帧数、seed 和并行度多次交错运行，记录实际 splits、画质与耗时分布。 作者的关键数据见 PR 表格，无关键原图。

### 可追溯证据
- [code_verified] minimax_h3.py 的 _customize_settings 仅在基础模型且未开 hybrid attention schedule 时调用 prefer_mha_v4。后者检查架构、注册后端可用性及 AITER 的 kv_splits 参数，再写入 AITER_BF16 和 auto 默认值。显式指定 attention_backend 优先。：[证据](https://github.com/xdit-project/xDiT/blob/58e4307b0213e554e70c918fe0d3126ac4c9bf27/xfuser/model_executor/models/runner_models/base_model.py#L331-L346)，锚点：xfuser/model_executor/models/runner_models/base_model.py L331-L346
- [author_reported] 作者在八张 MI325X、AITER b2bca5da1、编译模式、未显式选后端的 release 配置下，依次测 main、补丁、main。H3 每侧一次，为 41.815、39.689、41.819 秒。表中未给 H3 的 PSNR、视频长度、分辨率或并行度分解。：[证据](https://github.com/xdit-project/xDiT/pull/1052)，锚点：PR 正文实验与测量条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-876ce1ade644a1163e:end -->

<!-- fetch-tech:evidence-ed5ebd55f831973abd:begin -->
## 2026-12-09 · [bugfix]: apply FP8 to MiniMax H3's feed-forward

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/1780) | 原始日期：2026-08-28T09:33:15Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-09|2026-12-09]]

### 问题与结论
8 月 28 日 FastVideo 提案补上 H3 前馈层的 FP8 匹配，作者在单 GB10 的 FastH3 派生权重上少用 11.24 GiB 常驻权重显存。

### 技术实现
H3 的前馈层使用 .ff.fc_in/.ff.fc_out。get_quant_method 对 LinearBase 按这两个完整后缀匹配，避免根前缀中同名片段误选其他投影。加载后 convert_model_to_fp8 分开统计已转换、给了配置但未匹配，以及未给配置的层。

### 调用逻辑
```text
LinearBase 构建 → FP8Config.get_quant_method
  ├─ 匹配全名后缀 → FP8QuantizeMethod
  └─ 权重加载 → convert_model_to_fp8 → 按层记录实际量化覆盖
```

### 证据与实验
作者在 121 GiB 统一内存 GB10 上使用 22.09B 的 FastH3-4-step-Preview-v1-r16。补上 104 个 FFN 线性层后，量化参数从 8.01B 到 20.04B，常驻权重从 44.23 到 32.99 GiB。512×896、124 帧的两次耗时约 1.6 千秒，未建立提速；三帧亮度统计不足以证明整体画质等价。 [固定版本源码](https://github.com/hao-ai-lab/FastVideo/blob/e1cf5abe7afa129e99772c332f752589c850bfaa/fastvideo/layers/quantization/fp8_config.py#L221-L278)

### 适用性与局限
实验限定在降秩 AdaLN 的派生 checkpoint。量化命名覆盖与视频注意力 kernel 的 FP4 格式是不同机制。 此次复核使用 2026-11-10 UTC 保存的 diff；PR 状态以该快照为准。

### 待验证
在实际 H3 版本上核对模块清单、常驻显存和多提示词质量。 归档证据没有可下载的关键图，实验条件见原 PR 表格或正文。

### 可追溯证据
- [code_verified] H3 的前馈层使用 .ff.fc_in/.ff.fc_out。get_quant_method 对 LinearBase 按这两个完整后缀匹配，避免根前缀中同名片段误选其他投影。加载后 convert_model_to_fp8 分开统计已转换、给了配置但未匹配，以及未给配置的层。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/e1cf5abe7afa129e99772c332f752589c850bfaa/fastvideo/layers/quantization/fp8_config.py#L221-L278)，锚点：fastvideo/layers/quantization/fp8_config.py L221-L278
- [author_reported] 作者在 121 GiB 统一内存 GB10 上使用 22.09B 的 FastH3-4-step-Preview-v1-r16。补上 104 个 FFN 线性层后，量化参数从 8.01B 到 20.04B，常驻权重从 44.23 到 32.99 GiB。512×896、124 帧的两次耗时约 1.6 千秒，未建立提速；三帧亮度统计不足以证明整体画质等价。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/1780)，锚点：归档 PR 说明和实验条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-ed5ebd55f831973abd:end -->
