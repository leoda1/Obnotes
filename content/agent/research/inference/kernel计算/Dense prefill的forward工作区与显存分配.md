# Dense prefill的forward工作区与显存分配

<!-- fetch-tech:evidence-033d569eac03c2733f:begin -->
## 2026-12-06 · Avoid a 32 MiB allocation in dense attention prefill

来源：[原文](https://github.com/deepseek-ai/FlashMLA/pull/254) | 原始日期：2026-11-25T07:37:23Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-06|2026-12-06]]

### 问题与结论
FlashMLA 将 dense prefill forward 的临时 workspace 改为空张量，作者在算子入口测得活跃分配减少 32 MiB。

### 技术实现
包装层照常创建缺省 out 与 FP32 LSE，在 q.device 分配长度为 0 的 uint8 张量，占据原有 dispatcher 参数位置，随后传入序列长度、因果标志和缩放因子。

### 调用逻辑
```text
_flash_attn_varlen_forward
  ├─ 检查后端并准备 out / lse
  └─ torch.empty(0) → dense_prefill_fwd → 返回 out、lse
```

### 证据与实验
作者用 PyTorch 参考实现注册到 native schema，10 个 BF16 token、8 heads、维度 128。进入算子时额外分配从 33,575,424 降到 20,992 字节；12 个包装层用例比对了输出及 LSE。 [固定版本源码](https://github.com/deepseek-ai/FlashMLA/blob/239f08d23833d9888c48e43dffc4a5223e0c02c7/flash_mla/flash_mla_interface.py#L235-L284)

### 适用性与局限
减少的是单次调用时的活跃临时显存。尚无原生 SM100/103 实测，不能推算吞吐、整机 reserved memory 或稀疏 decode 的收益。

### 待验证
用同一 Blackwell 原生后端比较峰值 allocated、reserved 和前向耗时。 本次关键证据以代码与数字呈现，未发现需要下载的原图。

### 可追溯证据
- [code_verified] 包装层照常创建缺省 out 与 FP32 LSE，在 q.device 分配长度为 0 的 uint8 张量，占据原有 dispatcher 参数位置，随后传入序列长度、因果标志和缩放因子。：[证据](https://github.com/deepseek-ai/FlashMLA/blob/239f08d23833d9888c48e43dffc4a5223e0c02c7/flash_mla/flash_mla_interface.py#L235-L284)，锚点：flash_mla/flash_mla_interface.py L235-L284
- [author_reported] 作者用 PyTorch 参考实现注册到 native schema，10 个 BF16 token、8 heads、维度 128。进入算子时额外分配从 33,575,424 降到 20,992 字节；12 个包装层用例比对了输出及 LSE。：[证据](https://github.com/deepseek-ai/FlashMLA/pull/254)，锚点：PR 实验说明

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-033d569eac03c2733f:end -->
