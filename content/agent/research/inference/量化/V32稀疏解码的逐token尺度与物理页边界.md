# V32稀疏解码的逐token尺度与物理页边界

<!-- fetch-tech:evidence-7b277b9b0349ce5c9b:begin -->
## 2026-12-14 · Fix SM100 V32 sparse decode FP8 handling

来源：[原文](https://github.com/deepseek-ai/FlashMLA/pull/184) | 原始日期：2026-05-10T07:54:17Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-14|2026-12-14]]

### 问题与结论

V3.2 的一个 KV token 占 656 字节。前 512 字节是 E4M3 latent，随后 16 字节存四个 FP32 scale，末尾 128 字节存 64 个 BF16 RoPE 值。旧 SM100 head64 路径把这四个 scale 先压到仅含指数的 E8M0，导致非二次幂尺度在解码前已失真。

### 技术实现

每个 scale 对应 128 个 latent 分量。生产端验证物理索引非负且小于所选 KV 池的块数乘页大小，并检查 top-k 有效长度；无效时记 TMA 坐标 -1。消费端按当前块选择原始或附加池，在该 token 的 D_NOPE 偏移处读取 float4，转换成 BF16 后通过组内 shuffle 广播。其他模型特化仍可使用 E8M0。

### 调用逻辑

```text
flash_mla_with_kvcache → SM100 head64 稀疏 decode
  ├─ process_one_block → 检查物理页和 top-k 边界 → 写坐标及 mask
  └─ 反量化组等待坐标、raw 数据及上轮 SV 完成
       └─ 组首 lane 读四个 scale → shuffle 广播 → FP8×scale → BF16 shared tile
```

### 证据与实验

作者在 CUDA 12.9、sm103 上用同一份 H20 导出的 V32 KV 与 PyTorch 反量化参考对照。第 0 层相对平均误差从 0.359332 降至 0.000802；只给旧 kernel 加物理边界 mask 时仍有 0.323777。新增合成回归独立使用 batch=1、query 长度 2、64 heads、QK/V 维度 576/512、两个 64-token 页、top-k 64 且有效长度 60，检查输出和 LSE。两组实验使用不同输入。

### 适用性与局限

直接适用于使用此 V32 格式的 D 端。PD 跨机交接时需保留 scale 的字节布局；测试未涉及网络传输、Kimi/GLM 或端到端吞吐。补丁为开放 PR。

### 待验证

在真实 PD 链路比较 handoff 前后的 scale 字节、解码输出和 p99；分别覆盖 extra KV、全无效行以及非二次幂尺度。PR 图为文本流程图，无独立实验位图。

### 可追溯证据
- [code_verified] 每个 scale 对应 128 个 latent 分量。生产端验证物理索引非负且小于所选 KV 池的块数乘页大小，并检查 top-k 有效长度；无效时记 TMA 坐标 -1。消费端按当前块选择原始或附加池，在该 token 的 D_NOPE 偏移处读取 float4，转换成 BF16 后通过组内 shuffle 广播。其他模型特化仍可使用 E8M0。：[证据](https://github.com/deepseek-ai/FlashMLA/blob/5929e532263f4adbf015e09bbf8a53cb5fb9a0f9/csrc/sm100/decode/head64/kernel.cuh)，锚点：L691–718、L761–824
- [author_reported] 作者在 CUDA 12.9、sm103 上用同一份 H20 导出的 V32 KV 与 PyTorch 反量化参考对照。第 0 层相对平均误差从 0.359332 降至 0.000802；只给旧 kernel 加物理边界 mask 时仍有 0.323777。新增合成回归独立使用 batch=1、query 长度 2、64 heads、QK/V 维度 576/512、两个 64-token 页、top-k 64 且有效长度 60，检查输出和 LSE。两组实验使用不同输入。：[证据](https://github.com/deepseek-ai/FlashMLA/pull/184)，锚点：作者实验与回归用例

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-7b277b9b0349ce5c9b:end -->
