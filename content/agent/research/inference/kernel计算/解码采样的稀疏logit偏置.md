# 解码采样的稀疏logit偏置

<!-- fetch-tech:evidence-fc9aa21bda87314e09:begin -->
## 2026-11-30 · [Perf] sampling: Write each request's logit_bias once at admission and apply it by slot

来源：[原文](https://github.com/sgl-project/sglang/pull/53695) | 原始日期：2026-11-28T05:44:17Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-30|2026-11-30]]

### 问题与结论
把 logit_bias 常驻请求槽消除了一次逐步 H2D，但在单张 B300 上增加的小 kernel 抵消了可辨别的延迟收益。

### 技术实现
设备端用两行 int32 保存 token ID 和 FP32 位模式。准入时追加连续区间；槽复用先清旧计数，容量不足时紧凑搬移活跃区间。gather 根据 offset 和 count 构造批内行与 token 下标；apply 对当前 logits 定点加偏置，最后转换回原 dtype。

### 调用逻辑
```text
请求准入 → LogitBiasStore.write
  ├─ 容量不足 → _compact → 更新已搬移槽的偏移
  └─ async_h2d_tensor → 追加本批稀疏项
每次 decode / verify
  └─ gather → repeat_interleave 定位条目
       └─ apply_logit_bias → 按行与 token 写回
```

### 证据与实验
开放 PR，原始日期 2026-11-28。[固定版本源码](https://github.com/sgl-project/sglang/blob/8ff0335bbddcfff1db669fc1bc0822ccbb5b420d/python/sglang/srt/sampling/logit_bias.py#L46-L152)。作者用 Llama-3.1-8B-Instruct、单 B300、所有请求带偏置，观察 30 个稳定 decode step。batch 1 和 16 均从每步 1 次 H2D 降至 0；eager kernel 数各增加约 14。每侧两次启动、每次三轮的中位延迟差落在启动波动内。

### 适用性与局限
这是共用采样路径。三种目标文本模型的词表大小、偏置密度及 speculative verify 行数可能改变取舍；尚无这些模型的性能证据。NVIDIA 插件的 verify 接口版本随表示变化升至 4。

### 待验证
分别扫偏置密度、槽复用频率和 verify 宽度，将准入压缩开销与稳态 decode 分开计量。 本次证据是代码与表格，无需归档示意图片。

### 可追溯证据
- [code_verified] 设备端用两行 int32 保存 token ID 和 FP32 位模式。准入时追加连续区间；槽复用先清旧计数，容量不足时紧凑搬移活跃区间。gather 根据 offset 和 count 构造批内行与 token 下标；apply 对当前 logits 定点加偏置，最后转换回原 dtype。：[证据](https://github.com/sgl-project/sglang/blob/8ff0335bbddcfff1db669fc1bc0822ccbb5b420d/python/sglang/srt/sampling/logit_bias.py#L46-L152)，锚点：python/sglang/srt/sampling/logit_bias.py L46-L152
- [author_reported] 作者用 Llama-3.1-8B-Instruct、单 B300、所有请求带偏置，观察 30 个稳定 decode step。batch 1 和 16 均从每步 1 次 H2D 降至 0；eager kernel 数各增加约 14。每侧两次启动、每次三轮的中位延迟差落在启动波动内。：[证据](https://github.com/sgl-project/sglang/pull/53695)，锚点：PR 说明及测试条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-fc9aa21bda87314e09:end -->
