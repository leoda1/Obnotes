# 视频DiT的CUDA Graph步边界与权重驻留

<!-- fetch-tech:evidence-fe2961c22045303866:begin -->
## 2026-11-25 · [bugfix] Make torch.compile reduce-overhead work in the shared denoising loop (Wan T2V)

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2047) | 原始日期：2026-11-01T04:57:46Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-25|2026-11-25]]

### 问题与结论

FastVideo #2047（2026-11-01 创建，已合并）修复共享 Wan denoising 循环在 `torch.compile(mode="reduce-overhead")` 下读到已被 CUDA Graph 重放覆盖的中间 tensor。真正的边界是完整 denoising timestep：其中的多个 block、attention前后编译分区，以及 CFG cond/uncond 应属于同一个 Graph Trees step，不能每次 compiled call 都错误地开启新代际。

本次固定 head `fd918dc5437fe4fbc860204830e916da5a0a79e1` 的代码已经比 PR 正文描述更新：它不再仅从请求参数推断是否需要 mark，而是在实际附加 compile 的模块上记录标记；循环在选择当前模型后检查该标记。regional compile 通过 `options["triton.cudagraphs"]` 也会记录标记，不能沿用正文“regional不覆盖”的旧概括。

速度收益限于作者小尺寸、launch-bound 的 Wan2.1 测试；较大视频shape约无收益，Graph pool占用还会增加。H3专用循环是这项修复的先例，不代表本PR重新优化了所有H3视频路径。

### 技术实现

`fastvideo_args.py` 新增模块属性 `_fastvideo_compile_records_cudagraphs`。`compile_kwargs_record_cudagraphs()` 在 `disable=True` 时返回False，否则识别 `reduce-overhead`、`max-autotune` 或显式 `triton.cudagraphs` option。`dit_compile_uses_cudagraphs(module)` 直接读取模块属性；缺属性返回False。它是本项目对附加编译方式的记录，不是查询CUDA实际捕获次数的性能探针。

`ComposedPipelineBase._compile_pipeline_module_instance()` 对真正 `isinstance(module,FSDPModule)` 的模块跳过pipeline级compile；仅设置 `use_fsdp_inference=True` 而实际未wrap的模块仍会编译，例如 loaded_modules 或无shard conditions的模型。编译前stamp标记；有 `_compile_conditions` 时逐匹配子模块编译，否则整模块编译。Lazy module使用materialize transform，重新加载时仍经过同一路径。顶层选择优先使用DiT专用kwargs，否则使用全局kwargs。

`_compile_model_regions()` 拒绝 `mode`，但合并 caller options与 `emulate_precision_casts=True`，因此显式 `triton.cudagraphs=True` 可以进入regional路径；完成匹配模块compile后也stamp。正文的“只看args就跳过FSDP/regional”与当前固定代码不一致，研究结论以代码为准。

`DenoisingStage.forward()` 每次先 `select_model()`，再检查当前模型stamp，必要时调用一次 `torch.compiler.cudagraph_mark_step_begin()`，之后才准备输入并执行模型。Wan2.2可在途中切换高低噪声DiT，因此不能只在循环外检查最初的transformer。mark在cond/uncond之前，二者之间不再mark，保护当前step尚要读取的输出；它不是CUDA event或全设备synchronize，也不会替代多stream生命周期约束。

layerwise offload会把权重搬到新的GPU地址，可能导致每步重录Graph而不是replay。补丁发出警告，并不自动关闭offload。警告条件由已选择的pipeline kwargs、模块存在性和once标记决定，不是逐模块确认真实Graph捕获成功；不要把日志当作已测到重录的证明。没有Graph的普通路径不应调用mark，避免无意改变进程其他Graph Trees用户的自动step边界。

### 调用逻辑

```text
加载/重新materialize DiT
  ├─ pipeline compile
  │    └─ _compile_pipeline_module_instance()
  │         ├─ 真正FSDPModule → 跳过本层compile
  │         └─ 记录cudagraphs stamp → 按conditions编译blocks或整个module
  └─ regional compile
       └─ _compile_model_regions()
            └─ 合并options → compile匹配blocks → 记录同一stamp

DenoisingStage.forward()
  └─ 每个未中断timestep
       ├─ select_model()：可切换Wan2.2 DiT
       ├─ dit_compile_uses_cudagraphs(current_model)
       │    └─ True → cudagraph_mark_step_begin()，每step一次
       ├─ prepare_model_input / timestep / attention metadata
       ├─ current_model(cond)
       ├─ CFG需要时current_model(uncond)，两次之间不mark
       └─ 合并预测 → scheduler step → 下一timestep
```

当前源码还具有CFG delta缓存分支；默认CFG完整路径的“两次调用”不能说成所有配置都必定两次。这个PR没有新增网络collective或独立通信stream。

### 证据与实验

已读六文件完整diff及固定head上下文：`fastvideo_args.py` 1253起的helpers，`composed_pipeline_base.py` 188-343，`fsdp_load.py` 818-878，`denoising.py` 304-318和395起的实际模型调用；新增250行测试完整检查。

CPU测试通过真实pipeline编译入口但mock `torch.compile`，核每step mark位置、actual FSDP wrapper与仅flag的差别、regional options stamp，以及offload警告once。CUDA测试使用tiny逐block编译DiT，连续3请求、每请求6 steps，比较reduce-overhead与default的输出完全相等；不是全Wan/H3权重测试，也没有模拟所有真实attention graph breaks。作者日志的GPU验证发生于先前修订，后续新增guard/stamp等代码不能自动视为在最终SHA全部复测。

作者性能环境为1×H200 141GB、driver580.173.02、Torch2.12.0+cu130/CUDA13.0，Wan-AI/Wan2.1-T2V-1.3B-Diffusers，Torch SDPA、seed1024、默认CFG、`dit_layerwise_offload=False`。每arm单独进程，2次warmup+2次测量，ABBA顺序，CUDA events测step。比较对象是main可运行的default compile，而非main本来就报错的reduce-overhead。

| 视频shape、步数 | default→reduce-overhead ms/step | 端到端秒 | 结论 |
| --- | --- | --- | --- |
| 256×256×17、10步 | 70.6→36.7 | 1.79→1.47 | launch-bound，step约1.92×，e2e约18%下降 |
| 320×512×33、10步 | 138.4→138.7 | 2.74→2.75 | 约持平 |
| 480×832×33、10步 | 423.0→424.6 | 6.07→6.08 | 约持平 |
| 480×832×81、20步 | 1633.1→1638.4 | 35.74→35.83 | 约持平 |

作者报告default/reduce-overhead间最终latents与video逐位一致，但二者对eager的video PSNR仅17.8–31.2dB，属于原有Inductor差异，不能说compile与eager无损等价。peak allocated为10.5GiB不变，reserved因Graph pool在不同shape增加0.1/0.3/3.9/4.7GiB。正文中offload早期实验和最终日志耗时不同，但都指向重录与减速；不混成同一精确基准。

本次下载并检查作者原始性能图，图中shape/单位/基线与表一致。公开Wan模型API可访问、无gate，revision `0fad780a534b6463e45facd96134c9f345acfa5b` 的model card声明Apache-2.0；代码文件有Apache-2.0 SPDX。这里只核这一Wan checkpoint，不把许可结论扩展到所有H3衍生模型。Mac未执行下载代码或GPU测试。

### 适用性与局限

直接覆盖共享DenoisingStage及其实际compile路径；自定义forward、causal Wan、H3专用循环须分别核查。当前代码确实给regional编译写stamp，但不等于regional+所有分布式attention/量化配置均通过质量和性能门槛。H3的encoder、DiT和VAE应分别考虑，可与 [[agent/research/inference/视频推理/MiniMax H3 的 FP4 attention、VAE 输出与音视频重叠|H3各阶段与VAE输出生命周期]] 对照。

和 [[agent/research/inference/kernel计算/MegaMoE的Graph重放代际与combine完成语义|通信kernel的Graph代际]] 相似，优化首先依赖正确的状态寿命；但Graph Trees mark不会自动修复设备级counter、event或跨rank完成协议。生产分辨率已被GPU计算占满时，减少host launch未必产生端到端收益，增加reserved memory还可能限制并发。

### 待验证

- 在最终SHA真实Wan2.1/2.2权重上覆盖模型切换、regional options、实际FSDP wrapper、loaded_modules、lazy reload和CFG开关，核mark次数与输出寿命。
- H3专用循环单独检查，不能把共享stage修复自动算入H3实测；在多rank SP和量化路径上测质量、deadlock与Graph重录。
- 同时记录compile/capture首请求成本、steady-state、reserved/allocated、VAE和端到端时间，覆盖生产分辨率。
- 固定Torch/Inductor版本核stamp判断与实际Graph捕获选项是否一致，检查多pipeline同进程对手工step边界的影响。

### 可追溯证据
- [code_verified] 先select_model再读compile stamp并mark，每step一次且cond/uncond之间不mark。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/fd918dc5437fe4fbc860204830e916da5a0a79e1/fastvideo/pipelines/stages/denoising.py)，锚点：forward 304-318, cond/uncond 395-453
- [code_verified] 实际FSDP instance才跳过pipeline compile；模块被stamp，lazy重新materialize保持路径，offload只警告不自动禁用。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/fd918dc5437fe4fbc860204830e916da5a0a79e1/fastvideo/pipelines/composed_pipeline_base.py)，锚点：_compile_pipeline_module_instance 207-243; lazy transform 245-275; _apply_inference_compile 277-343
- [code_verified] regional拒绝mode但合并options且写stamp，当前代码覆盖正文未更新的regional cudagraph选项路径。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/fd918dc5437fe4fbc860204830e916da5a0a79e1/fastvideo/models/loader/fsdp_load.py)，锚点：_compile_model_regions lines 818-878
- [code_verified] 测试包含actual vs flag FSDP、regional stamp和3请求tiny逐block DiT输出对照，不能替代全模型最终head GPU复测。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/fd918dc5437fe4fbc860204830e916da5a0a79e1/fastvideo/tests/stages/test_denoising_cudagraph_step.py)，锚点：entire 250-line file; stamp/mark cases and tiny CUDA test
- [author_reported] H200/Wan1.3B/SDPA/CFG/offload false/ABBA：小shape70.6→36.7ms step，大shape约持平；GPU日志对应历史修订。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2047)，锚点：Test Plan, Test Results, revision caveat in log

### 本地图片
![[agent/research/assets/images/f9ef5582e0a125b8/dd4ab9a40d9f49f2d009.png]]

PR2047 step_time_by_shape, source asset commit ed672b9c3fa92cc97ea78c5cf0abb966b9d08b27：作者原图：1×H200、Wan2.1 T2V 1.3B、CFG开启且layerwise offload关闭，四种shape的ABBA中位step时间；小shape受launch限制，大shape约持平，非H3或最终head全面验证。（[原始来源](https://raw.githubusercontent.com/arun-elr/FastVideo/ed672b9c3fa92cc97ea78c5cf0abb966b9d08b27/fastvideo-wan-cudagraph/step_time_by_shape.png)）
<!-- fetch-tech:evidence-fe2961c22045303866:end -->
