# INT8量化尾块的物理行跨度与写入边界

<!-- fetch-tech:evidence-7a626eff39349c7fdd:begin -->
## 2026-11-23 · [bugfix] Fix TurboDiffusion INT8 quantization tail strides

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/1947) | 原始日期：2026-10-09T19:17:21Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-23|2026-11-23]]

### 问题与结论

2026-11-23补读FastVideo #1947，原始2026-10-09，当前open；固定head `fa6d523274099cfa4f93d1bc035a573b9ced852e`，base `e57464a063de617027a846df9f686225b1b6cdb5`。完整4文件diff及quant.cu/quant.hpp、common allocator/Loader/Saver/launch、Python调用上下文已读。当前diff还含ARM64浏览器测试筛选与H3 FA4检测调整，它们不是INT8写入修复本身。

输出分配是连续`[m,n]`，Saver默认却按`ceil(n/128)*128`当行跨度。宽度非128倍数时即使尾块store有合法列数mask，也会写到错误行地址甚至越界。补丁只对量化实例指定`Round=false`，使物理stride与分配一致，不改变量化数学或输出容量。

作者GB10记录BF16[129,129] memcheck从84错误到0；这些来自较早base的私有quant/GEMM构建，非最新整wheel验证，没有性能加速主张。

### 技术实现

#### mask无法修正错误基址

`create_tensor<128>`分配INT8 `[m,n]`和FP32 `[ceil(m/128),ceil(n/128)]` scale。Saver计算：

```text
stride = Round ? ceil(n/128)*128 : n
addr = Optr + (block_m*128 + local_row)*stride
             + block_n*128 + local_col
```

旧Round默认true。例如m=n=129时实际row stride129，旧逻辑却用256；最后一行第0元素地址为128×256=32768，而分配只有16641个INT8元素，越界不是尾部少几个元素那么简单。行pred和列limit只限制逻辑坐标，不能救错的物理stride。

量化实例传第7个template参数false，SaveScale仍默认true。scale索引继续按block grid，不因output不pad而变为逐元素scale。输入Loader原本按n寻址并把invalid lane初始化为0；amax从1e-8下界开始，经warp shuffle、shared atomicMax和CTA barrier归约。每128×128 tile生成一个scale=amax/128，转换使用CUTLASS round-to-nearest int8 converter。此PR不增加非有限输入、任意stride或维度检查。

n已128对齐时旧新stride相同，因此不应把历史aligned512安装崩溃归因于这个修复。`int8_quant`直接调用native，native主要检查dtype，实际使用需满足当前2D连续CUDA输入契约；外部提供optional output的尺寸、device/stride完整校验不由此patch解决。

#### stream与调用方

Python `int8_linear`先reshape输入，再quantize并调用GEMM；native quant用current CUDA stream提交。`launch_kernel`仅检查launch错误，未在返回时cudaDeviceSynchronize。测试显式同步后读回；生产消费者仍依赖同stream顺序或自行建立跨stream事件。本补丁不改变异步完成或buffer所有权。

### 调用逻辑

```text
int8_quant(x) / int8_linear(x,...)
  └─ quant_cuda(x,None,None)
       ├─ create_tensor → 连续INT8[m,n] + block scales
       ├─ m/n是否128整除 → IsEvenM/IsEvenN专门化
       └─ current CUDA stream launch
            ├─ Loader：n作row stride，尾lane补0
            ├─ amax归约 → int8舍入 + FP32 scale
            └─ Saver<..., Round=false>
                 ├─ row stride=n，逻辑行/列mask
                 └─ 保存block scale
后续同stream GEMM / 测试cuda.synchronize后CPU对照
```

### 证据与实验

固定[quant.hpp](https://github.com/hao-ai-lab/FastVideo/blob/fa6d523274099cfa4f93d1bc035a573b9ced852e/fastvideo-kernel/csrc/turbodiffusion/quant/quant.hpp) Saver实例，`common/store.hpp`地址/掩码，`common/common.hpp`分配，`quant.cu`与`common/launch.hpp`当前stream提交。新增CPU reference和36个GPU quant case完整已读：6形状×random/zero/one×FP16/BF16；检查输出shape/连续性、量化值相等、scale字节相等。

硬件证据为作者DGX Spark GB10/aarch64/SM121a，CUDA13.0.88、Torch2.12.0+cu130、CUTLASS `e67e63c331d6e4b729047c95cf6b92c8454cba89`，baseline `2b164405c3d15ed2d222d0582d6db09ffc5ee6b2`。原始图及numerical_summary.json固定资产SHA `66017b421fb51bd9d1541e10e56516a2a184b386`已下载核对：

- regression63过（含36新case），独立CPU reference6过；BF16[129,129] memcheck84→0。
- GEMM相对量化reference L2=1.486e-8，仍有2元素不同；Int8Linear L2=2.317e-4，139元素不同。不是bitwise GEMM。
- Int8Linear对未量化reference L2=0.0136449，不能把前一较小误差当INT8对BF16损失。
- [129,241] initcheck日志0错误，但probe把输出转CPU，没有独立GPU读者，不证明整个GPU输出完全初始化。

测试wrapper只替换quant/GEMM私有extension，norm仍用已安装extension；不是完整重建wheel。当前head额外test环境变更未被该历史硬件报告证明。无完整H3视频、训练收敛、PD、吞吐或其他GPU验证；本机未执行下载代码。附图只表示内存错误与数值对照，不用于宣传加速。

### 适用性与局限

适用于经过该TurboDiffusion量化入口的尾宽输入，不因FastVideo项目含H3就等于所有H3路径使用INT8。DeepSeek/Kimi/GLM没有直接测试；可迁移的是“分配stride、索引stride和尾mask必须一致”的kernel检查原则。关联[[agent/research/inference/量化/视频NVFP4量化的有效mask与零scale契约|有效mask与scale]]：该主题解决统计/无效lane语义，本条解决实际地址布局，不能互相替代。

### 待验证

- 对最新完整wheel重跑memcheck及GPU消费的initcheck，覆盖更多尾宽、高行数、零尺寸和非法输入拒绝。
- 核call sites提供的contiguous/device/output条件，检查unsupported GEMM shape及空extension错误提示。
- 在实际视频模型确认INT8路径和产生尾宽的条件，再测端到端质量及性能；不要由micro reference直接推出无损。
- 将历史资产与当前构建参数/commit对齐，保留旧aligned512故障未复现的独立问题。

### 可追溯证据
- [code_verified] Round=false使物理stride=n，分配不变；逻辑mask原本存在，不能替代正确基址，当前stream异步提交不变。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/fa6d523274099cfa4f93d1bc035a573b9ced852e/fastvideo-kernel/csrc/turbodiffusion/quant/quant.hpp)，锚点：Saver实例；同SHA quant.cu/common.hpp/store.hpp/load.hpp/launch.hpp
- [code_verified] 36形状/输入/dtype组合核值和scale字节；其他测试环境修改不等于本量化kernel的完整硬件验证。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/fa6d523274099cfa4f93d1bc035a573b9ced852e/fastvideo-kernel/tests/test_turbodiffusion.py)，锚点：int8_quant_ref及test_quant_tails_match_block_reference，完整4文件diff
- [author_reported] memcheck84→0；GEMM与Int8Linear非bitwise但在量化reference阈值内；initcheck非独立GPU读者，完整wheel/视频效果未验。：[证据](https://github.com/fusheng-ji/FastVideo/blob/66017b421fb51bd9d1541e10e56516a2a184b386/gb10-int8-vsa64/2026-10-09/numerics/numerical_summary.json)，锚点：int8字段、baseline2b164405、GB10/CUDA13.0.88私有quant/GEMM构建

### 本地图片
![[agent/research/assets/images/5f62ce8a31913599/6a638768235ad09a544d.png]]

INT8 tail memory and reference errors：作者GB10原图：尾宽memcheck与量化reference误差是两项指标，使用私有构建；没有INT8速度主张。（[原始来源](https://github.com/fusheng-ji/FastVideo/blob/66017b421fb51bd9d1541e10e56516a2a184b386/gb10-int8-vsa64/2026-10-09/figures/int8-tail-memory-and-reference.png)）
<!-- fetch-tech:evidence-7a626eff39349c7fdd:end -->
