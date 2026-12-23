# H3中间层token合并与残差恢复

<!-- fetch-tech:evidence-28eacec8dd1b07fc01:begin -->
## 2026-11-15 · [perf]: training-free token reduction for MiniMax H3

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2004) | 原始日期：2026-10-22T11:37:47Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-15|2026-11-15]]

### 问题与结论

2026-11-15补读FastVideo #2004，原始2026-10-22、11月8日更新，当前merged。head `abd7a9767f0f6e94b0ac99a9ce4905e2c6acf814`，base `a01c50a8063386895c6d8895a1e2509d11d55284`。完整14文件diff及344行核心新增测试已读，同SHA transformer与SP gather/shard上下文已核对。

默认关闭的token reduction只在部分中间DiT blocks将生成视频的水平相邻两token合并，退出时保留各token原值并加共享更新。**它是有损计算近似，不是仅重排等价计算。** BF16 GB200实测去噪耗时约降30.6%、整请求约降17%；人物、细节和场景可能变化，音频未听测，FP8/NVFP4 profile未验证。

与 [[agent/research/inference/视频推理/视频混合分辨率的双路attention与latent解码|MPEG混合分辨率]] 不同：本条对已有checkpoint免训练，在中间层共享pair更新；MPEG需训练K/V映射与decoder，不能套其质量/速度数据。与 [[agent/research/inference/视频推理/MiniMax H3 的 FP4 attention、VAE 输出与音视频重叠|H3 VAE和FP4路径]] 也属不同阶段。

### 技术实现

#### Pair映射和残差恢复

生成视频必须位于packed序列末尾、按(t,h,w)排列，text/audio/reference/conditioning prefix不配对。每行水平(0,1)、(2,3)成pair；奇数宽末列保持单行。`first/second`指出各reduced row来源，`parents`将全长row映回reduced row。

入口对pair以FP32求均值再转原dtype：`p=(x_a+x_b)/2`；中间blocks输出r。出口对pair恢复 `y_a=x_a+α(r-p)`、`y_b=x_b+α(r-p)`，α默认1，配置限定[0,2]；未配对row直接取reduced输出，不乘α。由此保留原pair内差分，但无法恢复两token分别经过非线性attention/MLP应得到的独立更新。

因此α=0也不等于关闭整个优化：pair回原值，但prefix/未配对row已经在改变后的attention序列里计算过。prefix“不配对”不表示其输出或音频保持原样；全局attention仍可受视频token变化影响。代码测试只要求实际pair时shape/finite并明确视频不相等。

#### 位置、调制和执行区间

pair RoPE位置取两source坐标均值，AdaLN采用first source的索引，依赖生成video rows共享调制语义。原/短序列RoPE分别缓存，避免每step互相驱逐。默认blocks为[4,30)，前4个forward扩大为[4,40)；early按forward序号，不按连续噪声时间自动缩放，换steps数必须重新评估。

loader在读权重前按真实checkpoint深度验证区间；forward要求no_grad、plan长度一致、边界有效。capacity padding rows明确拒绝；这不妨碍SP为了均分新增的末尾padding，因为helper会在gather后按原长度unpad。

#### SP边界与metadata

SP>1时进入区域先all-gather完整hidden并unpad，保存original与pooled，pool后重新shard；离开时再次gather短序列、恢复全长再shard。减少中间blocks行数仍要支付两次边界gather和全长保存的显存，不是通信字节处处减半。

denoising stage每请求建立pair maps，每step建立独立half-width VSA metadata；transformer在进入reduced区间时切换forward context，离开时恢复，若区间结束在最后block则循环后恢复hidden；finally无论成功或异常恢复full metadata。SP通信helper通过group all_gather/shard，内部collective的stream完成细节本次未继续审计，不能编造独立event协议。

### 调用逻辑

```text
FastVideoArgs/loader验证options与DiT深度
  └─ DenoisingStage.forward
       ├─ 生成视频末尾布局 → build_token_reduction（每请求）
       └─ 每step: end_for_step + reduced VSA metadata
            └─ MiniMaxH3Transformer3DModel.forward(no_grad)
                 ├─ full/reduced RoPE与AdaLN索引
                 ├─ block==begin → _enter_token_reduction
                 │    ├─ SP>1: group.all_gather → unpad
                 │    ├─ pool pairs，保存original/pooled
                 │    └─ re-shard → 切换短序列metadata
                 ├─ reduced blocks执行
                 └─ block==end或循环结束 → _leave_token_reduction
                      ├─ SP>1: gather短序列/unpad
                      ├─ original + α×pair更新；unpaired直取
                      └─ re-shard → full metadata → 后续blocks/output
                 finally: 恢复full attention metadata
```

### 证据与实验

代码锚点：新增`models/dits/minimax_h3_token_reduction.py`完整159行；config完整88行；`minimax_h3.py` L1235-1288、1379-1533；denoising stage新增plan/每step metadata；`distributed/communication_op.py` L40-90。测试覆盖odd width、映射、α、identity/no-pair、layout和异常恢复，未在本机运行。

| 作者实验 | 条件与结论 |
| --- | --- |
| 硬件/形状 | 一个GB200 tray、4GPU，1344×768、124frames、BF16，8forwards；SP代码已核，但未给完整互连和软件版本 |
| FastH3 8-Step V2 | regional compile，每prompt预热一次，4prompts×2seeds；去噪5.08→3.53s（-30.6%），whole request9.13→7.58s（-17.0%） |
| Compile off对照 | 仅一个prompt，去噪6.10→4.26s；不同样本集，不据此严密证明所有优化可相加 |
| Omni PDD eager | 3图像reference prompts×2seeds：去噪12.07→9.33s（-22.7%），whole24.67→21.62s（-12.3%）；reference多，短序列仍约原0.64 |
| 内容变化 | V2与原片SSIM约0.48-0.69；seed基线0.43-0.52；Omni0.64-0.84。比跨seed相似不等于保真或人评无退化 |
| 一致性 | 作者称Omni同模式1GPU/4GPU帧相同；width1无pair时tiny真实transformer逐位一致，不可外推有pair无损 |
| 测试缺口 | 指定命令195pass/1fail、较早完整H3组497pass/4fail，作者称与main同失败；SSIM勾选未完成，音频未听测，consumer FP4/FP8未测 |

两张作者原图已下载，展示上排unreduced、下排reduced的首/中/末帧。V2例中人物发生变化，Omni例构图/姿态也不同。静帧无法评价时序、音质与音视频同步；不把图像看起来清晰等同于语义不变。

### 适用性与局限

直接验证是FastH3 8-Step V2和Omni PDD的GB200 BF16。代码沿用H3模型资产，具体权重许可仍沿各checkpoint，不因Python文件Apache头宣称权重无条件开放。不能套到任意H3、LoT权重、Wan/Hunyuan或FP4 profile。

如果任务要求固定参考人物、镜头连续性或音画同步，内容变化可能比省时更重要；原文也把带teacher的后续微调列为保持原镜头的方向。此方案是DiT token近似，与文本P/D KV传输无直接收益关系。

### 待验证

- 对reference身份、动作、字幕、细物体、多主体、长视频与音画同步做同seed盲评，不只比较跨seed SSIM。
- 测SP边界all-gather与original/pooled驻留峰值，分开报告DiT、VAE、通信和whole request。
- 对变化steps/early区间、odd width、α=0/0.5/1/2、capacity padding拒绝及metadata异常恢复做完整矩阵。
- FP8/NVFP4下量化统计域、RoPE均值与调制共享重新验证；没有证据前不将BF16比例推广。

### 可追溯证据
- [code_verified] 只pair末尾生成视频，FP32 mean及original+alpha*(reduced-pooled)，unpaired直取；schedule按forward序号。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/abd7a9767f0f6e94b0ac99a9ce4905e2c6acf814/fastvideo/models/dits/minimax_h3_token_reduction.py)，锚点：完整159行；config完整88行
- [code_verified] SP入/出gather再shard，保留full/short metadata并finally恢复；capacity padding拒绝，不能推断通信减半。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/abd7a9767f0f6e94b0ac99a9ce4905e2c6acf814/fastvideo/models/dits/minimax_h3.py#L1235)，锚点：L1235-1288，L1379-1533；communication_op.py L40-90；denoising stage新增metadata
- [code_verified] no-pair identity、odd width、alpha、metadata恢复等；有pair时测试明确预期视频不同，不证明无损。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/abd7a9767f0f6e94b0ac99a9ce4905e2c6acf814/fastvideo/tests/transformers/test_minimax_h3_token_reduction.py)，锚点：完整344行新增测试
- [author_reported] 4GB200/BF16/124frames8forwards，V2去噪-30.6% whole-17%，Omni whole-12.3%；有内容变化、未听音频、未验证FP8/FP4。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2004)，锚点：Results / Example frames / Test Results / Open points

### 本地图片
![[agent/research/assets/images/5bf860381fe93667/20d92e34a93d695fa1e0.jpg]]

FastH3 V2 beach原图：作者V2 seed0首/中/末帧，上排unreduced、下排reduced；人物变化可见，不能称无损。（[原始来源](https://github.com/hao-ai-lab/FastVideo/pull/2004)）

![[agent/research/assets/images/5bf860381fe93667/8f50f5cb2afe6bf8155b.jpg]]

FastH3 Omni原图：作者Omni reference例，上排unreduced、下排reduced；构图/姿态变化，静帧不能证明时序或音频质量。（[原始来源](https://github.com/hao-ai-lab/FastVideo/pull/2004)）
<!-- fetch-tech:evidence-28eacec8dd1b07fc01:end -->
