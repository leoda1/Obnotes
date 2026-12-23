# 逐token FP8量化的输入布局与临时显存

<!-- fetch-tech:evidence-79ad7225ce1892f478:begin -->
## 2026-12-02 · Skip the input copy for aligned per-token FP8 quantization

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/526) | 原始日期：2026-11-26T17:08:33Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-02|2026-12-02]]

### 问题与结论
补读 11 月 26 日的 DeepGEMM #526：连续且按组对齐的输入可直接量化，作者的 FP32 算例少用 112 MiB 峰值临时显存。

### 技术实现
只有列数对齐 gran_k、张量连续且当前调用无需记录输入反向梯度时才复用输入。每组取绝对值最大值，下限 1e-4，除以 448 得 scale；可选 UE8M0 向上取整后转 E4M3。非对齐输入仍须补零，打包时不足四个 scale 以 1 补齐。

### 调用逻辑
```text
per_token_cast_to_fp8
  ├─ 判断对齐、连续性、梯度 → 借用输入或分配补零缓冲
  └─ 分组 amax → scale → FP8
       └─ 可选 pack_ue8m0_to_int
```

### 证据与实验
作者对照 09e7d8e，在 [4096,7168] 上测量量化及 UE8M0 转换；11 批交替、每批 10 次，CUDA Graph 重放取中位。FP32 输入从 5.335 降到 3.390 ms，eager 额外峰值从 259 降到 147 MiB；BF16 为 5.401 到 4.673 ms、224 到 168 MiB。GPU 型号未交代。 [固定源码](https://github.com/deepseek-ai/DeepGEMM/blob/82d2c1bffe8f1e055d18086cc489b05105c4f3ee/deep_gemm/utils/math.py#L26-L52)

### 适用性与局限
属于公共工具函数。已知调用示例是另一模型的权重转换；尚无 DeepSeek、Kimi、GLM 线上调用频度、P/D 步延迟或加载耗时数据。

### 待验证
在目标模型加载及运行轨迹中定位调用，统计实际对齐率并核对输出字节及 scale。 作者的关键数据见 PR 表格，无关键原图。

### 可追溯证据
- [code_verified] 只有列数对齐 gran_k、张量连续且当前调用无需记录输入反向梯度时才复用输入。每组取绝对值最大值，下限 1e-4，除以 448 得 scale；可选 UE8M0 向上取整后转 E4M3。非对齐输入仍须补零，打包时不足四个 scale 以 1 补齐。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/82d2c1bffe8f1e055d18086cc489b05105c4f3ee/deep_gemm/utils/math.py#L26-L52)，锚点：deep_gemm/utils/math.py L26-L52
- [author_reported] 作者对照 09e7d8e，在 [4096,7168] 上测量量化及 UE8M0 转换；11 批交替、每批 10 次，CUDA Graph 重放取中位。FP32 输入从 5.335 降到 3.390 ms，eager 额外峰值从 259 降到 147 MiB；BF16 为 5.401 到 4.673 ms、224 到 168 MiB。GPU 型号未交代。：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/526)，锚点：PR 正文实验与测量条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-79ad7225ce1892f478:end -->
