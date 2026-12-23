# H3投影共享量化与FA4调参缓存

<!-- fetch-tech:evidence-a6308341419f972f99:begin -->
## 2026-11-20 · [bugfix] FA4 JIT cache vs tuning env, MXFP8 import and scale dtype, H3 VSA gate double quantization

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2049) | 原始日期：2026-11-01T17:13:40Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-20|2026-11-20]]

### 问题与结论

2026-11-20从未读队列补读FastVideo #2049，原始2026-11-01，已合入；固定head `f9e7c77321172ac95339043fcfc102c2edbf250a`、base `4d0a10d98914b6f0110454a8dc4ef89662fc3ac0`。完整12文件diff已读，并追到H3 attention分支及FP8/NVFP4 quant_method上下文。

H3的Q/K/V和VSA compression gate读相同hidden_states，但gate曾单独量化一次。补丁按兼容量化契约分组，每组准备一次输入，再供各自权重投影使用。另三项修复让FA4调参变化失效JIT缓存、Quack变成延迟依赖、uint8 E8M0 scale以正确dtype传给MXFP8 GEMM。

它不改变VSA稀疏率、模型结构或SP通信协议。少一次量化只对命中该共享路径的配置成立；作者GB200测试与局部forward节省不能直接外推整段视频加速。

### 技术实现

#### 共享的是输入量化，投影仍各自执行

`_prequantized_input_key()`要求精确的quant_method类型：NVFP4仅在`wants_prequantized_input()`且`uses_unit_activation_scale(linear)`时返回统一key；FP8按`granularity`分组。无key的层走自己的`linear(x)`，其他每组由第一层的method执行`quantize_input(x)`，所有成员用`apply(..., pre_quantized=pre)`消费，输出按原顺序返回。

NVFP4的unit条件同时排除离线amax表、checkpoint导出的input global scale和动态per-call scale。后两者可能每投影不同，不可强行共享。FP8的tensor粒度是全tensor动态scale，channel粒度对应per-token激活scale；它们不能同组。LoRA wrapper若没有直接暴露quant_method，只让该层fallback，不再使其他兼容QKV全部失去共享。子类也不会被`type(...) is ...`误当作同契约。

普通`MiniMaxH3Attention.forward`先判断gate是否活跃，随后把QKV和可选gate传给共享helper；有grad或`torch.compiler.is_compiling()`时仍逐projection执行。单rank tile-first路径在gather到tile布局后共享准备；SP FP4路径在本地sequence rows上准备，并提前保存gate投影，后续gate_apply复用。提前保存gate可能拉长中间tensor活跃区间，PR没有峰值显存测量，不自动推断省显存。

原有SP路径仍先FP8打包QKV，payload和scale分别all-to-all；输出反向exchange；compression分支all-gather pooled输出后与本地gate相乘。这次少一次输入量化，不会减少这些collective次数。

#### FA4调参缓存与MXFP8边界

新增FA4 guard把`FA4_*`、`FA_*`变量排序成(name,value) fingerprint。首次调用或fingerprint变化时清`compile_cache`、`compile_cache_pre`、`compile_cache_post`字典；相同环境保留缓存。它接在普通、varlen及FP4 forward custom-op实现入口，并清所列forward/backward对象的缓存。未增加跨线程锁，也没有让已capture的CUDA Graph重新执行Python guard；不同调参A/B应重建Graph或用新进程，不能说修改env后旧Graph自动切换kernel。

MXFP8 scale修复用`view(torch.float8_e8m0fnu)`解释uint8中的原始E8M0字节，非数值cast、非重新量化、非自动修正layout；仍需BlockWise1x32及SWIZZLE_32_4_4符合接口。Quack尝试旧/新模块名，缺失时允许模块导入，真正weight prequantization才抛明确错误；激活/SwiGLU Triton量化不要求Quack。

### 调用逻辑

```text
MiniMaxH3Attention.forward(hidden_states)
  ├─ _gate_active() → 确定是否加入gate投影
  ├─ inference/eager共享入口或tile-first/SP专用入口
  │    └─ _shared_input_projections(Q,K,V,[gate], x)
  │         ├─ 生成兼容key；无key层走自己的linear
  │         └─ 每key组 → quantize_input(x)一次
  │              └─ 每投影apply(pre_quantized) → 各自GEMM与bias
  ├─ Q/K norm与RoPE → attention
  │    └─ SP路径：QKV payload/scales all-to-all → 本地heads attention
  │         ├─ output all-to-all恢复local rows
  │         └─ pooled compression all-gather → 使用已保存gate_apply
  └─ out projection（它有独立输入，不能复用QKV的量化）

FA4 forward custom op
  └─ _guard_fa4_jit_cache()
       ├─ fingerprint不变 → 复用JIT
       └─ 首次/变化 → 清字典 → 下一次FA4调用重新编译
```

SP collectives在所读代码使用默认非async调用顺序，没有新增通信stream或event；这张图不代表全模型跨stream完成协议已审计。

### 证据与实验

主要锚点：[shared input helper L189起](https://github.com/hao-ai-lab/FastVideo/blob/f9e7c77321172ac95339043fcfc102c2edbf250a/fastvideo/models/dits/minimax_h3_vsa_fp4.py#L189)、[H3 forward L347起](https://github.com/hao-ai-lab/FastVideo/blob/f9e7c77321172ac95339043fcfc102c2edbf250a/fastvideo/models/dits/minimax_h3.py#L347)、`nvfp4_config.py` L608-694、`fp8_config.py` L146-197及新增`fa4_env_cache.py`全文。

作者报告GB200、FA4已安装时新测试通过；Quack两种helper都不存在时weight-layout测试skip。描述称15k–38k tokens局部forward少2.6–5.5ms，但没给完整视频分辨率、帧数、steps、SP度、timing方法与重复次数，不换算全视频百分比。

测试实际覆盖要细分：FP8 helper以(1,272,128)输入、128→256投影，在tensor/channel两粒度比较独立投影与共享路径，`atol=rtol=0`；dense gate保留QKV共享。NVFP4 CPU假method测试核group与calibrated fallback；真实NVFP4 attention测试对generic/tile-first路径统计准备次数为2（输入一次，out projection另一次），没有在这些case中比对整层输出。故PR文字的“bitwise block output”不能直接视为每个路径都有该断言。

FA4真实缓存测试用BF16 QKV形状(1,512,8,128)，切`FA_DISABLE_2CTA`值，通过统计`cute.compile`验证无guard编译1次、有guard2次，不是kernel速度测试。MXFP8 GPU测试比较uint8 view与E8M0的GEMM输出bitwise一致，并对FP32参考测相对误差<0.05；这验证字节解释不改结果，不证明MXFP8本身无损。

未新增真实多rank SP、CUDA Graph环境热切换或全视频质量回归。此Mac未运行外部代码，源材料无关键技术图片，保留调用图及固定SHA链接。

### 适用性与局限

直接关联MiniMax H3视频DiT VSA，NVIDIA GB200/Blackwell是作者测试平台；FP8测试门槛SM89+不等于所有架构全模型已验证。基础H3的零gate可能被既有逻辑跳过，因此该优化更取决于实际checkpoint的非零/量化gate配置。与[[agent/research/inference/视频推理/MiniMax H3 的 FP4 attention、VAE 输出与音视频重叠|H3 FP4与输出优化]]、[[agent/research/inference/量化/视频NVFP4量化的有效mask与零scale契约|有效mask与scale]]相关，不能混成同一加速比。

论文/其他PR的FP4 attention精度与此处projection输入量化不同；这里也不等于“先量化一次、跨所有层和denoising steps永久缓存”。共享限定同一次helper调用、同输入和兼容scale。

### 待验证

- 在真实H3 checkpoint比较gate活跃/不活跃、NVFP4 unit/calibrated/dynamic、FP8 tensor/channel、LoRA与compile路径，记录实际quantize次数。
- 补SP=2/4真实collective及完整视频质量/延迟/峰值内存，检查提前保存gate的内存寿命。
- A/B调参分别验证eager、重新capture和旧Graph重放；检查多线程并发与FA4未来cache字段变化，不把清字典当通用缓存一致性方案。
- 固定Quack、FlashInfer、Torch、FA4版本，核E8M0 layout/stride/device，不仅核dtype。

### 可追溯证据
- [code_verified] 精确type、unit NVFP4或同granularity FP8才共享；不兼容层独立forward，SP collective次数不变。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/f9e7c77321172ac95339043fcfc102c2edbf250a/fastvideo/models/dits/minimax_h3_vsa_fp4.py)，锚点：_prequantized_input_key L189起、_shared_input_projections、tile-first/SP入口
- [code_verified] 离线校准、checkpoint scale和dynamic scale均排除NVFP4共享；FP8按tensor/channel激活准备区别分组。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/f9e7c77321172ac95339043fcfc102c2edbf250a/fastvideo/layers/quantization/nvfp4_config.py)，锚点：uses_unit_activation_scale L608起，apply L635起；同SHA fp8_config.py
- [code_verified] 首次或FA4_/FA_ fingerprint变化清JIT字典，没有已capture Graph的自动重建机制。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/f9e7c77321172ac95339043fcfc102c2edbf250a/fastvideo/attention/utils/fa4_env_cache.py)，锚点：完整71行及forward custom-op调用点
- [code_verified] FP8 helper有bitwise投影对照；真实NVFP4 attention case主要计数2次准备，没有覆盖每分支整层输出和多rankSP。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/f9e7c77321172ac95339043fcfc102c2edbf250a/fastvideo/tests/transformers/test_minimax_h3_shared_input_quant.py)，锚点：全部251行新测试，另读FA4/MXFP8测试
- [author_reported] 作者局部forward节省2.6-5.5ms，缺完整视频/计时配置，不换算端到端加速；本机未运行。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2049)，锚点：Summary/Tests，GB200，15k-38k tokens

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-a6308341419f972f99:end -->
