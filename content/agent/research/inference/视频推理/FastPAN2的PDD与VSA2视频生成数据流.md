# FastPAN2的PDD与VSA2视频生成数据流

<!-- fetch-tech:evidence-62fa4b34a548b226eb:begin -->
## 2026-12-04 · [feat] Add FastPAN2 inference (PDD sampler, VSA2 kernel)

来源：[原文](https://github.com/hao-ai-lab/FastVideo/pull/2124) | 原始日期：2026-11-26T01:15:29Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-04|2026-12-04]]

### 问题与结论
FastPAN2 将 29B PAN2 蒸馏为八次 transformer 调用，配合 VSA2 稀疏注意力；作者报告八张 B300 对 5 秒片段约 1.96 秒生成。

### 技术实现
checkpoint fastvideo_inference.json 固定契约：8 个 fused PDD block、guidance=1、无负向 prompt。模型扩宽 proj_out 并 fuse_pdd_block；稀疏 VSA2 按 128-token tiles、90% sparsity 运行，PDD state 为 FP32。支持 sm_100a/sm_103a，序列并行切分视频与稀疏学生文本，teacher 文本保持复制。VSA2 kernel 从源码目录首次 JIT 构建，约 20 秒且未封装进 wheel。

### 调用逻辑
```text
加载 IFM/FastPAN2 checkpoint
  └─ 校验 fastvideo_inference.json 契约
       ├─ 固定 8-call PDD sampler，无 CFG
       └─ transformer fused blocks
            ├─ VSA2 block-sparse attention
            └─ sequence-parallel all-to-all
                 └─ scheduler 解码视频帧
```

### 证据与实验
开放 PR，IFM/FastPAN2 Apache-2.0，按 PR 所述基于 PAN2 29B。8×B300，暖机，每条件 3 次：5 秒/121 帧为 1.95–1.99 秒，10 秒/241 帧为 3.54–3.60 秒；对比 50-step PAN2 为 17.9 秒和 41.2 秒。141 条 held-out 提示词（91 T2V、50 I2V，6–20 秒，seed 1234）输出帧与参考逐帧 bit-identical。1×B300 冷启动包括 Hub 下载、VAE 和 kernel build，生成调用 108 秒；缓存热后单冷请求 52 秒。 [固定版本代码](https://github.com/hao-ai-lab/FastVideo/blob/2d8a3ae143c516bbb12d8ba75c01aa91810ce33b/fastvideo/pipelines/basic/pan2/pdd_denoising.py#L1-L220)。原始日期：2026-11-26。

### 适用性与局限
它是 PAN2 的学生，不是 MiniMax H3。稀疏 attention 仅 Blackwell；首次本地构建意味着 wheel-only 部署不可用。首帧 I2V 纳入提示词测试但 serving HTTP 未实测；显存最低需求未知。

### 待验证
验证部署安装、冷启动构建与 HTTP I2V，再独立查看 VSA2 论文/算子设计及多节点序列并行缩放。。本次未发现需要附入主题笔记的图表。

### 可追溯证据
- [code_verified] checkpoint fastvideo_inference.json 固定契约：8 个 fused PDD block、guidance=1、无负向 prompt。模型扩宽 proj_out 并 fuse_pdd_block；稀疏 VSA2 按 128-token tiles、90% sparsity 运行，PDD state 为 FP32。支持 sm_100a/sm_103a，序列并行切分视频与稀疏学生文本，teacher 文本保持复制。VSA2 kernel 从源码目录首次 JIT 构建，约 20 秒且未封装进 wheel。：[证据](https://github.com/hao-ai-lab/FastVideo/blob/2d8a3ae143c516bbb12d8ba75c01aa91810ce33b/fastvideo/pipelines/basic/pan2/pdd_denoising.py#L1-L220)，锚点：fastvideo/pipelines/basic/pan2/pdd_denoising.py L1-L220
- [author_reported] 开放 PR，IFM/FastPAN2 Apache-2.0，按 PR 所述基于 PAN2 29B。8×B300，暖机，每条件 3 次：5 秒/121 帧为 1.95–1.99 秒，10 秒/241 帧为 3.54–3.60 秒；对比 50-step PAN2 为 17.9 秒和 41.2 秒。141 条 held-out 提示词（91 T2V、50 I2V，6–20 秒，seed 1234）输出帧与参考逐帧 bit-identical。1×B300 冷启动包括 Hub 下载、VAE 和 kernel build，生成调用 108 秒；缓存热后单冷请求 52 秒。：[证据](https://github.com/hao-ai-lab/FastVideo/pull/2124)，锚点：PR 描述与实验表

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-62fa4b34a548b226eb:end -->
