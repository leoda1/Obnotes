# Wan DiT的共享时间步广播与RoPE输出复制

<!-- fetch-tech:evidence-4b1173561e5617133b:begin -->
## 2026-12-14 · Speed up DiT forward: remove redundant copies in rope_apply, compute timestep embedding once

来源：[原文](https://github.com/Wan-Video/Wan2.2/pull/453) | 原始日期：2026-11-27T03:01:39Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-14|2026-12-14]]

### 问题与结论

每层 self-attention 都要对 Q、K 做旋转。旧代码逐样本拼回 padding，再 stack 并转 FP32。另一处开销来自每样本唯一的扩散时间步：旧实现将它扩为视频序列长度，再让时间嵌入 MLP 处理数万行相同输入。

### 技术实现

rope_apply 一次分配最终 FP32 输出，有效前缀写旋转值，尾部直接复制。浮点旋转与频率构造保持原顺序。WanModel.forward 将一维 t 从 [B] 变为 [B,1]，以实际长度 lt 还原嵌入形状；六组调制参数从 [B,1,6,D] 广播。真正的逐 token 时间步仍按 [B,L] 运算。L=32760、D=1536、B=1 时，仅原 FP32 调制张量就约 1.21 GB。

### 调用逻辑

```text
WanModel.forward
  ├─ 一维 t → unsqueeze → sinusoidal_embedding_1d → time_embedding → time_projection
  │    └─ 六组调制参数沿 token 广播到 DiT blocks
  └─ self-attention → rope_apply(Q)、rope_apply(K)
       └─ 按样本旋转有效网格并复制 padding → attention
```

### 证据与实验

作者使用 Wan2.1-T2V-1.3B 真实权重，RTX 4090、Torch 2.8.0、FlashAttention 2.8.3、BF16 autocast，480p、81 帧、32760 tokens，单次 DiT 前向取五次中位数。基线 2659.5 ms，单改 RoPE 为 2556.1 ms，两项合用为 2382.4 ms。单改 RoPE 峰值仍为 10.5 GB，合用为 7.8 GB。RoPE 测试覆盖混合尺寸、padding、前向和反向；时间步广播在 t=999/500/37 的相对 L2 约 0.20%/0.97%/0.65%。仓内时间步测试使用四层随机权重，与真实权重计时分开。

### 适用性与局限

开放 PR 位于 Wan2.2 仓库，实测权重属于 Wan2.1。该数据对应单次去噪网络调用；完整视频还包括多步迭代、文本编码和 VAE。H3 能否复用取决于是否有同样的逐样本时间步和调制布局。

### 待验证

用真实多步采样检查固定 seed 的视频质量和峰值显存；对逐 token 时间步、不同 batch、序列并行分片单独测量。证据为代码与表格，无关键实验位图。

### 可追溯证据
- [code_verified] rope_apply 一次分配最终 FP32 输出，有效前缀写旋转值，尾部直接复制。浮点旋转与频率构造保持原顺序。WanModel.forward 将一维 t 从 [B] 变为 [B,1]，以实际长度 lt 还原嵌入形状；六组调制参数从 [B,1,6,D] 广播。真正的逐 token 时间步仍按 [B,L] 运算。L=32760、D=1536、B=1 时，仅原 FP32 调制张量就约 1.21 GB。：[证据](https://github.com/Wan-Video/Wan2.2/blob/a5a84fcf1b2db996d1ff01d7477f95854d0d386d/wan/modules/model.py)，锚点：L39–69、L148–149、L460–484
- [author_reported] 作者使用 Wan2.1-T2V-1.3B 真实权重，RTX 4090、Torch 2.8.0、FlashAttention 2.8.3、BF16 autocast，480p、81 帧、32760 tokens，单次 DiT 前向取五次中位数。基线 2659.5 ms，单改 RoPE 为 2556.1 ms，两项合用为 2382.4 ms。单改 RoPE 峰值仍为 10.5 GB，合用为 7.8 GB。RoPE 测试覆盖混合尺寸、padding、前向和反向；时间步广播在 t=999/500/37 的相对 L2 约 0.20%/0.97%/0.65%。仓内时间步测试使用四层随机权重，与真实权重计时分开。：[证据](https://github.com/Wan-Video/Wan2.2/pull/453)，锚点：作者实验与回归用例

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-4b1173561e5617133b:end -->
