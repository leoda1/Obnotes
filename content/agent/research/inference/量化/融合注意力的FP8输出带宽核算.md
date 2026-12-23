# 融合注意力的FP8输出带宽核算

<!-- fetch-tech:evidence-aa6b7e48ab57eb1687:begin -->
## 2026-12-06 · Fix FP8 output memory accounting in fused attention benchmarks

来源：[原文](https://github.com/deepseek-ai/FlashMLA/pull/259) | 原始日期：2026-12-04T10:06:33Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-06|2026-12-06]]

### 问题与结论
FlashMLA 修正 fused decode 的 FP8 输出字节数；给定测试形状下，旧公式高估有效带宽约 12.2%。

### 技术实现
令 E=batch×query长度×query头数×value维度，旧输出项为 2E 字节，新项为 E+⌊E/32⌋，含 packed scale。Q 与主、额外 KV 池的估算保留，KV 按选中索引去重并乘对应 layout 的 token 字节。计时脚本改用 mem_vol_with_fp8_out。

### 调用逻辑
```text
fused decode benchmark
  ├─ count_flop_and_mem_vol_for_decode → 估算 Q、去重 KV、FP8 输出和 scale
  └─ 估算总字节 / 实测 kernel 时间 → 有效 TB/s
```

### 证据与实验
作者表中 batch=32、64、128，64 heads、每请求 4 个 query、QK/V 维度 512，Q-norm 关闭，每 query 选主 FP8 池 128 项及额外 FP4 池 512 项。batch=32 时输出从 8,388,608 改计 4,325,376 字节，总量为原来的 89.1254%。 [固定版本源码](https://github.com/deepseek-ai/FlashMLA/blob/95985c40f97a4d9f0fedbfc9743ca7ef6ace2a3e/tests/lib.py#L486-L525)

### 适用性与局限
这是由访问模型估算的有效带宽，未测量物理 HBM 事务。PR 仅改变 benchmark，不能推出模型变快；prefill 也补计 scale，LSE 等仍未计入。

### 待验证
按实际 serving 的 top-k 重用率对照 DRAM 性能计数器，并记录计时区间。 本次关键证据以代码与数字呈现，未发现需要下载的原图。

### 可追溯证据
- [code_verified] 令 E=batch×query长度×query头数×value维度，旧输出项为 2E 字节，新项为 E+⌊E/32⌋，含 packed scale。Q 与主、额外 KV 池的估算保留，KV 按选中索引去重并乘对应 layout 的 token 字节。计时脚本改用 mem_vol_with_fp8_out。：[证据](https://github.com/deepseek-ai/FlashMLA/blob/95985c40f97a4d9f0fedbfc9743ca7ef6ace2a3e/tests/lib.py#L486-L525)，锚点：tests/lib.py L486-L525
- [author_reported] 作者表中 batch=32、64、128，64 heads、每请求 4 个 query、QK/V 维度 512，Q-norm 关闭，每 query 选主 FP8 池 128 项及额外 FP4 池 512 项。batch=32 时输出从 8,388,608 改计 4,325,376 字节，总量为原来的 89.1254%。：[证据](https://github.com/deepseek-ai/FlashMLA/pull/259)，锚点：PR 实验说明

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-aa6b7e48ab57eb1687:end -->
