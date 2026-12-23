# Split-KV合并的相对LSE归一化与空行约定

<!-- fetch-tech:evidence-0e56537d307a9c4560:begin -->
## 2026-11-08 · Fix no-sink split-KV combine normalization at large LSE offsets

来源：[原文](https://github.com/deepseek-ai/FlashMLA/pull/240) | 原始日期：2026-10-23T05:27:07Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-08|2026-11-08]]

### 问题与结论

2026-11-08 补读 FlashMLA #240（2026-10-23创建，当前open），固定head `2ba28d109c7a84ef55578e370103b8cc8cf4afb3`。完整3文件diff、完整combine.cu及native regression已读。

no-sink split-KV合并原来先构造绝对global LSE，再反推权重。很大的公共log2 offset使FP32加法丢失归一化项，甚至所有partial output都为1时合并结果仍小于1。修复直接在相对max的域内归一化，**只改变no-sink输出权重；输出LSE算法和sink路径不变**。没有性能结果，也未证明真实模型会遇到报告中的极大offset。

### 技术实现

#### 相对域归一化

记各split的log2 LSE为l_i、局部归一化输出为o_i，`m=max_i l_i`，`s=sum_i 2^(l_i-m)`。正确合并为：

$$w_i=\frac{2^{l_i-m}}{s},\qquad O=\sum_i w_i o_i.$$

旧路径先round `g=m+log2(s)` 再计算`2^(l_i-g)`。精确算术等价，FP32不等价。m=2^20时ULP=0.125，log2(3)无法保留全精度；三个相同split的权重和不再精确为1。新路径先减m，只对小范围指数求和/除法，避免这一公共offset的消减误差。

但最终LSE仍写`g/log2(e)`，所以它仍可能在大offset处舍入；不能宣称同时提升LSE精度。sink路径还要加入sink质量，保留旧算法，不能擅自套no-sink公式。s=0时新权重置0，避免除零。

#### 调度、同步与空行约定

launcher按最大split选择32/64/96/128/160模板，CTA为256threads、8个warp/head；grid `[batch,s_q,ceil(h_q/8)]`，尾部无效head以整warp退出。单split直接返回，由前序路径负责输出。

`cudaLaunchKernelEx`启用PDL，combine在读取partials前`cudaGridDependencySynchronize()`。随后每warp读取LSE并shuffle求max/sum，将权重写独立shared行，`__syncwarp()`后累加FP32 partial输出，再写BF16。没有跨warp归约同步，不能把它当整CTA barrier问题。

全-minus-infinity输入把m改为0、s=0；原有输出LSE sentinel为**+inf**，不是数学logsumexp的-inf。新增测试要求零partial得到零O且LSE为+inf，修复保留该ABI。若partial含NaN，0×NaN仍可能传播；零权重不等于自动屏蔽任意坏partial。

### 调用逻辑

```text
sparse decode producer -> FP32 partial O + log2 LSE + split offsets
  └─ run_flash_mla_combine_kernel(params)
       ├─ 选择MAX_SPLITS模板/尾head -> cudaLaunchKernelEx(PDL)
       └─ flash_fwd_mla_combine_kernel
            ├─ 单split退出；其余等cudaGridDependencySynchronize
            ├─ load partials -> warp max m / sum s
            ├─ 写旧规则输出LSE（自然log单位，空行+inf）
            ├─ no-sink: exp2(l_i-m)/s；s=0则0
            │    sink: 保留exp2(l_i-global_lse)
            └─ shared权重 -> __syncwarp -> weighted FP32 accumulation -> BF16 O
```

### 证据与实验

`combine.cu` L87–149为PDL/LSE/权重，L153–186为累加和BF16 store，L215–239为launcher。测试binding调用生产combine kernel，固定Vdim512、no-sink、batch/query1；输入FP32 partial与LSE。

作者当前head回归：RTX PRO 6000 Blackwell Server Edition SM120、Torch2.11.0+cu130、NVCC13.0.88、pinned CUTLASS、`--use_fast_math`。splits `{2,3,5,16}`×heads `{1,8}`×offset `{0,16,1024,65536,1048576}`共40例，加全-inf控制。候选全部通过；相同测试放base `0f11e178...`在splits3/heads1/offset2^20失败。

此前合成对照报告：3 splits输出0.97265625、5 splits为0.96484375，修复控制都为1；40例有4例偏离，LSE输出保持bitwise。测试不覆盖full package/public sparse attention、sink、更多split、混合partial分布或实际模型。Mac未执行该测试或GPU编译。

### 适用性与局限

DeepSeek/GLM服务只有实际dispatch到此no-sink split-KV combine才受影响；Kimi或其他MLA库可能使用另一套归约，需核对路径。PD部署不改变局部数值公式，但TP/DCP下额外跨rank归约应使用一致的LSE单位和empty-row协议。

与 [[agent/research/inference/量化/NVFP4 MLA wide route 小 V scale 数值契约|NVFP4 V-scale边界]] 同属数值稳定性，但一个是split权重、一个是V转换，不能视为同一补丁。与 [[agent/research/inference/kernel计算/稀疏MLA共享内存复用与跨warp同步|稀疏MLA同步]] 的竞态也不是同一根因。此项没有可用官方bitmap图，不自造benchmark图。

### 待验证

- 真实DeepSeek/GLM workload采样partial LSE范围，确定极端offset发生条件，不以合成失败率当线上频率。
- 用FP64 oracle、混合o_i/极小权重/更多split/不同head尾块测试权重和及输出误差；按现有ABI核对空行。
- 单独审查sink路径及输出LSE精度，不能把本补丁的结论扩到未改分支。
- 保留PDL生产者完成依赖，测同SHA完整attention和性能回归，再考虑集成。

### 可追溯证据
- [code_verified] no-sink使用exp2(local-max)/sum，s=0置0；输出空行LSE仍+inf，sink保留旧公式。：[证据](https://github.com/deepseek-ai/FlashMLA/blob/2ba28d109c7a84ef55578e370103b8cc8cf4afb3/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L87)，锚点：PDL L87–88；max/sum/LSE/weights L110–149；sync/accum L153–186；launcher L215–239
- [code_verified] 只编译生产combine，no-sink、V512、batch/query1；测试要求constant1输出严格1，空row输出0/LSE+inf。：[证据](https://github.com/deepseek-ai/FlashMLA/blob/2ba28d109c7a84ef55578e370103b8cc8cf4afb3/tests/test-split-kv-combine.py)，锚点：40-case synthetic constant-output grid与all-inf control；binding完整diff
- [author_reported] RTX PRO6000 SM120、Torch2.11 cu130、NVCC13.0.88、fast-math，候选40+1过而base失败；full API/sink/性能/真实offset未验证。：[证据](https://github.com/deepseek-ai/FlashMLA/pull/240)，锚点：Current-head validation 2026-10-27

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-0e56537d307a9c4560:end -->
