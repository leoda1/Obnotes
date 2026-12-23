# 视频NVFP4量化的有效mask与零scale契约

<!-- fetch-tech:evidence-f2af6e11f68ab33f48:begin -->
## 2026-11-13 · [bugfix] NVFP4 fake-quant: mask padding lanes and guard zero-scale groups

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/1933) | 原始日期：2026-10-07T22:21:46Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-13|2026-11-13]]

### 问题与结论

2026-11-13补读FastVideo #1933，原始2026-10-07、11月10日更新，当前open。head `84b7d81cc859dcb415cb7fd00fadd25bf6919b5f`，base `de873eae2dab2d1c72c33d465663f4d77c4f819b`。完整两文件diff和84行新增测试已读，同时核对同SHA `nvfp4_utils.py`全文、`quant_utils.py`全文和QAT前向相关上下文。

这是NVFP4 **fake quant训练/参考路径**的数值契约修复：有效值的scale不能受padding内容影响，全masked组应为零scale，scale下溢为零时不能先做无保护倒数。它没有证明H3整模型生成质量提高或推理加速；作者说现有caller使用全真mask或零padding，新dV工作才需要更一般的P-tile mask。

关联 [[agent/research/inference/视频推理/MiniMax H3 的 FP4 attention、VAE 输出与音视频重叠|H3部署量化]] 和 [[agent/research/inference/kernel计算/视频attention的稀疏与分级精度融合|视频稀疏attention]]。本补丁不能替代H3权重的许可、校准、QAD/QAT训练或部署kernel验证。

### 技术实现

#### mask必须在两级统计前生效

每组16个值，E2M1最大有限幅值6；block scale存E4M3，最大448。令m为valid mask、x为输入、a为组内有效绝对值最大值。新路径计算 `a=max(where(m,abs(x),0))`。旧路径用-1作为无效哨兵，全masked组得到负值，后续产生非零负scale；有正有效值时通常被盖住，但不能保证空组语义。

全局scale模式对masked absolute tensor求tile max；two-level P模式对每行`where(m,x,0)`求max，再以1e-8作floor。**P模式用有符号row max而非amax，适用于非负attention概率，不能据此宣称是任意有符号张量的最佳全局缩放。** 旧row max直接读取未masked的输入，padding=1e4就会改变真实概率的编码尺度；padding NaN也不能留进统计。

令全局/行编码因子为g，解码因子为h=1/g；per-group模式g=h=1。块scale `s=E4M3((a/6)×g)`，实际解码尺度 `d=float(s)×h`。旧实现直接`1/d`。新实现先得到 `r=1/where(d>0,d,1)`，再量化`x×r`，最后在pack前显式清零无效lane。

这里用安全分母避免零除。d=0时取r=1，**不是先把所有有效值无条件改成0**；对测试中零值/极小下溢组，E2M1转换自然得到零码。不要把有限小值测试外推到valid lane中的NaN/Inf或所有负零位型。反量化为`unpack(q)×s×h`，测试同时看packed codes才能暴露“decoded恰为0但code已坏”的情况。

#### fake quant与真实FP4执行的区别

SM100+用`cvt.rn.satfinite.e2m1x2.f32`将相邻两值打包为一字节；旧架构保留软件位操作转换。`_compute_dequant`再展开到BF16/FP16/FP32消费布局。因此这条helper模拟数值误差，后续`tl.dot`不因此自动变成原生FP4 tensor-core GEMM。

`fake_quantize`还返回原始high-precision tensor用于STE路径，这个返回值没有自动套valid mask。调用方仍要保证high-precision分支的padding正确。固定head的`_attn_fwd_inner`对P传all-true mask；Q/K/V加载用row mask和`other=0`，说明这次修复拓宽的是helper在真实mask下的正确性，不能声称所有当前attention已经发生padding污染。

### 调用逻辑

```text
Attn-QAT前向（同SHA读取的相关路径）
  ├─ fake_quantize_q / fake_quantize_kv
  │    └─ masked load(other=0) → fake_quantize(..., valid rows)
  └─ _attn_fwd_inner: QK → exp2得到P
       └─ fake_quantize(P, 当前caller传all-true mask)
            ├─ _compute_quant_and_scale
            │    ├─ mask后组amax / 全局或P行max
            │    ├─ E4M3 block scale → guarded reciprocal
            │    └─ 清零invalid lanes → E2M1两值pack
            ├─ _compute_dequant → 模拟量化后的P
            └─ 返回quantized P + high_prec P
                 └─ PV / STE参考分支 → 累加输出

新增quantize_masked测试kernel（单次launch，无额外跨stream协议）
  └─ 同helper → 写decoded/scales/packed
       └─ host测试检查padding不变性、finite、zero scale与zero codes
```

### 证据与实验

代码锚点：`nvfp4_utils.py` L30-71统计与倒数、L73-137打包、L140-243反量化；`quant_utils.py` L7-28返回双路径、L58-66/L100-124 QKV mask；`attn_qat_train.py` L155-221前向P及STE；新增测试完整84行。原图来自作者固定commit `fb5e8fff0ee54d572b5847563faf62abf0338c53`。

| 作者实验 | 条件及边界 |
| --- | --- |
| 硬件软件 | GB10 sm_121a，driver580.173.02，torch2.12.0+cu130，triton3.7.0；描述称基于main d1416b59测试，未证明与今天base完全相同 |
| mask矩阵 | 32×32 tile，有效区[:29,:23]或全invalid；3种scale模式；padding0/1e4/NaN；随机有效值为非负 |
| 对照 | 当前9 passed；回退reciprocal guard为6 passed/3 failed；pre-change 9 failed，均为作者报告 |
| 原图 | 原实现每例6/6全masked组非零scale；two-level、pad1e4改变604/667有效输出；修复后这两项均为0 |
| zero-scale回归 | 全零及缩小1e-8的有效组，额外检查packed FP4 codes、scale、decoded均零；其余组scale非零 |
| QAT回归 | 162配置，长度128-31200、self/cross attention、B1/2、3 seeds；作者报告O/dQ/dK/dV/STE/M逐字节一致 |

这些数字是helper与QAT回归，不是用户视频样本上的质量指标；没有H3端到端生成、SP通信、吞吐或训练收敛对照。本机未执行外部GPU代码。

### 适用性与局限

可用于FastVideo中消费同helper的视频Attn-QAT。针对H3的价值是为后续更复杂的masked P/dV tile建立可靠scale语义；是否影响具体H3部署需核对backend选择，不能把训练fake-quant函数自动等同到FA4、cuDNN或NVFP4部署cache路径。

与 [[agent/research/inference/量化/NVFP4 MLA wide route 小 V scale 数值契约|MLA小V scale]] 同属低精度边界，但问题不同：本条是统计mask和倒数，后者是decode归一化/缩放路径。对DeepSeek/Kimi/GLM的可迁移项是测试思想，未验证同一代码用于这些模型。

### 待验证

- 覆盖valid NaN/Inf、负值、负零、极小scale及两种FP4转换分支，明确“零码”的位级定义和有效输入域。
- 沿H3实际训练backend检查P/dV mask传播、high_prec返回分支及packed布局；保持新helper与部署kernel语义一致。
- 固定当前head在GB10和数据中心Blackwell重新跑回归，记录编译器版本和run次数，再做代表性长视频/音视频质量与收敛评估。
- 对partial tile、全padding batch、SP分片尾块和mixed lengths检查，不把无效lane存储屏蔽误认为scale统计也已屏蔽。

### 可追溯证据
- [code_verified] masked组amax与P行max，guarded reciprocal，pack前清零invalid lane；有效非有限值未由测试保证。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/84b7d81cc859dcb415cb7fd00fadd25bf6919b5f/fastvideo-kernel/python/fastvideo_kernel/triton_kernels/nvfp4_utils.py#L30)，锚点：L30-71 mask与scale；L73-137 pack；L140-243 dequant
- [code_verified] fake quant反量化后消费；high_prec返回仍依赖caller正确mask，当前P前向传all-true。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/84b7d81cc859dcb415cb7fd00fadd25bf6919b5f/fastvideo-kernel/python/fastvideo_kernel/triton_kernels/quant_utils.py#L7)，锚点：L7-28双返回；Q/K/V L58-124；attn_qat_train.py L155-221
- [code_verified] padding0/1e4/NaN不改有效输出，zero-scale检查packed codes避免仅dequant掩盖错误。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/84b7d81cc859dcb415cb7fd00fadd25bf6919b5f/fastvideo-kernel/tests/test_nvfp4_valid_mask.py)，锚点：完整84行，mask与zero-scale两个parametrized测试
- [author_reported] GB10九测试及162配置QAT回归为作者报告；未验证本机、H3整体质量和分布式部署。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/1933)，锚点：Test Plan / Test Results / 固定commit原图

### 本地图片
![[agent/research/assets/images/1036d11375e20315/84c5b6102781cebad263.png]]

NVFP4 masked padding before/after：作者GB10原图：32×32 tile、有效区29×23；6组无效scale与two-level下604/667受污染有效值被修正。仅helper实验。（[原始来源](https://github.com/fusheng-ji/FastVideo/blob/fb5e8fff0ee54d572b5847563faf62abf0338c53/gb10-qat/nvfp4-masked-groups/fig-b-nvfp4-mask.png)）
<!-- fetch-tech:evidence-f2af6e11f68ab33f48:end -->
