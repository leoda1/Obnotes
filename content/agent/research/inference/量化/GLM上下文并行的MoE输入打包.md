# GLM上下文并行的MoE输入打包

<!-- fetch-tech:evidence-c06c986f92160bfc79:begin -->
## 2026-12-07 · [Perf] glm: Gather CP MoE inputs as one packed FP8 payload

来源：[原文](https://github.com/sgl-project/sglang/pull/46813) | 原始日期：2026-10-27T09:51:23Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-12-07|2026-12-07]]

### 问题与结论
GLM-5.3 在 CP prefill 中先做本地路由和量化，再一次收集专家输入，每 token 从 8192 降到 4304 字节。

### 技术实现
gate_and_topk 读取 BF16 原始行。每 128 个隐藏元素共享一个 FP32 scale，激活转 FP8，随后与路由权重和专家 ID 合并为 16 字节对齐的一行。gather 后解包即可进入预量化专家路径。DeepGEMM 要求各 rank 对 compact 布局达成一致；布局未定、masked 布局或 piecewise graph 均回退。

### 调用逻辑
```text
_gather_fp8
  ├─ gate_and_topk(BF16) + per-token-group FP8
  └─ pack → attn_cp_interleave_gather → unpack
       └─ forward_gathered_prequant → 输出 reduce-scatter
```

### 证据与实验
10 月 27 日提出，12 月 7 日合并。作者在四张 H200、CP4、隐藏维 4096、top-8 加一个共享专家、GLM 第 45 层路由权重下，用 CUDA Graph 取每次最慢 rank。4096 至 65536 个全局 token，输入准备加速 1.43 至 1.70 倍。四张 B300 的 256-token 用例从 32.9 增至 33.6 µs。 [固定版本代码](https://github.com/sgl-project/sglang/blob/7f56b0435713de8ea459bea24b02752a34390e71/python/sglang/srt/models/deepseek_common/cp_moe_fp8_transport.py#L140-L221)

### 适用性与局限
测量排除了专家 GEMM 及输出归约。要求 interleaved CP 与 TP 同组，attention TP1，无 DP、EP、PP 或 MoE all-to-all；不能直接套用到专家并行部署。

### 待验证
用实际 P 端 token 分布按层记录打包时间、通信时间及整机 TTFT。 原始证据以代码或表格呈现，无关键原图。

### 可追溯证据
- [code_verified] gate_and_topk 读取 BF16 原始行。每 128 个隐藏元素共享一个 FP32 scale，激活转 FP8，随后与路由权重和专家 ID 合并为 16 字节对齐的一行。gather 后解包即可进入预量化专家路径。DeepGEMM 要求各 rank 对 compact 布局达成一致；布局未定、masked 布局或 piecewise graph 均回退。：[证据](https://github.com/sgl-project/sglang/blob/7f56b0435713de8ea459bea24b02752a34390e71/python/sglang/srt/models/deepseek_common/cp_moe_fp8_transport.py#L140-L221)，锚点：python/sglang/srt/models/deepseek_common/cp_moe_fp8_transport.py L140-L221
- [author_reported] 10 月 27 日提出，12 月 7 日合并。作者在四张 H200、CP4、隐藏维 4096、top-8 加一个共享专家、GLM 第 45 层路由权重下，用 CUDA Graph 取每次最慢 rank。4096 至 65536 个全局 token，输入准备加速 1.43 至 1.70 倍。四张 B300 的 256-token 用例从 32.9 增至 33.6 µs。：[证据](https://github.com/sgl-project/sglang/pull/46813)，锚点：PR 正文与测试变更

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-c06c986f92160bfc79:end -->
