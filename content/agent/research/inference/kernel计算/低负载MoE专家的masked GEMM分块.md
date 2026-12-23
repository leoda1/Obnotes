# 低负载MoE专家的masked GEMM分块

<!-- fetch-tech:evidence-5af41f79d4493e2bef:begin -->
## 2026-12-02 · perf: use BLOCK_M = 128 for SM100 masked FP8/FP4 grouped GEMMs with small expected M

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/537) | 原始日期：2026-12-01T03:07:02Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-02|2026-12-02]]

### 问题与结论
DeepGEMM #537 提议在专家 token 稀少时缩小 SM100 的 masked GEMM 分块；单 B200 的八个受影响 FP8×FP4 算例中位加速 1.48 倍。

### 技术实现
交换 A/B 后，token 对应 UMMA 的 N 维。若按全局对齐取 256，即使有效 token 很少也会计算填充部分。仅当 masked 分组、非 BF16、expected_m ≤ 128、原对齐大于 128 且是 128 的倍数时选择 128；192 等对齐保留原分块，避免组间越界。

### 调用逻辑
```text
get_layout_candidates(desc)
  └─ 选择 m-grouped 的 swap_ab 布局
       ├─ 检查 masked、类型、expected_m 和对齐
       └─ 返回 Layout，使用 128 或原 block_m
```

### 证据与实验
作者对照 09e7d8e，在一张 B200 上两种构建分别预热后交错测八轮。psum=0、每专家期望 20（内部提示值 24）；FP8×FP8、FP8×FP4、FP4×FP4 各八个受影响算例中位分别为 1.18、1.48、1.15 倍。跨对齐测试只核对有效输出行。 [固定源码](https://github.com/deepseek-ai/DeepGEMM/blob/81635ad864d485fadb915377f999bd238eac5c34/csrc/jit_kernels/heuristics/sm100.hpp#L30-L54)

### 适用性与局限
DeepSeek MoE 的 decode 小批次可能满足条件。输入分布、路由不均衡、通信与其他层仍决定整模收益。作者另测 psum 路径，约 45% 的受影响形状仍比补丁后的 masked 路径快 2% 以上。

### 待验证
在实际 EP 路由轨迹中比较每专家有效行、两种布局与每步解码延迟。 作者的关键数据见 PR 表格，无关键原图。

### 可追溯证据
- [code_verified] 交换 A/B 后，token 对应 UMMA 的 N 维。若按全局对齐取 256，即使有效 token 很少也会计算填充部分。仅当 masked 分组、非 BF16、expected_m ≤ 128、原对齐大于 128 且是 128 的倍数时选择 128；192 等对齐保留原分块，避免组间越界。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/81635ad864d485fadb915377f999bd238eac5c34/csrc/jit_kernels/heuristics/sm100.hpp#L30-L54)，锚点：csrc/jit_kernels/heuristics/sm100.hpp L30-L54
- [author_reported] 作者对照 09e7d8e，在一张 B200 上两种构建分别预热后交错测八轮。psum=0、每专家期望 20（内部提示值 24）；FP8×FP8、FP8×FP4、FP4×FP4 各八个受影响算例中位分别为 1.18、1.48、1.15 倍。跨对齐测试只核对有效输出行。：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/537)，锚点：PR 正文实验与测量条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-5af41f79d4493e2bef:end -->

<!-- fetch-tech:evidence-e983f569f09bb66cea:begin -->
## 2026-12-14 · [SM90] Schedule sparse masked BF16 and FP8 grouped GEMMs with warp scans

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/571) | 原始日期：2026-12-13T14:12:40Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-14|2026-12-14]]

### 问题与结论
12 月 13 日的 DeepGEMM #571（open）改的是 persistent CTA 寻找下一块有效工作的成本。MoE decode 中许多本地专家没有 token，逐个读取计数的开销可能超过少数有效 tile 的运算时间。作者在 H20 上观察到收益随活跃专家比例下降而增加。

### 技术实现
每个 lane 读取一个专家的有效行数 r，计算 ceil(r/BLOCK_M)。warp 用五轮 shuffle-up 构建 32 个专家的含本组前缀和，将窗口终点缓存在寄存器。给定 CTA 的全局 tile 序号，ballot 找出终点乘 N 方向块数后超过该序号的组，ffs 选取其中首组，再用原有 swizzle 计算块坐标。若窗口全空则继续推进，最后一个不满 32 组的窗口以零补齐。该分支限定 SM90、masked M-grouped 和至少 64 组。TMA warp 必须全员参与 shuffle，但只有 lane 0 发出传输并排空 pipeline。

### 调用逻辑
```text
m_grouped_fp8_gemm_nt_masked / m_grouped_bf16_gemm_nt_masked
  └─ persistent CTA → Scheduler::get_next_block
       ├─ find_masked_group → 32 lane 扫描 → ballot/ffs → 组内 swizzle
       ├─ TMA producer 全 warp 查找，lane 0 推进异步搬运
       └─ math warps 按同一映射消费有效 tile
```

### 证据与实验
固定 scheduler 的 190–249 行与 BF16、FP8 1D2D 两个 producer diff 相符。回归在 graph replay 之间改 mask，并断言有效结果精确相同、空组输出仍为 NaN。作者在单 H20、CUDA 13.0.88、PyTorch 2.14.1+cu130 上使用相同的额外编译兼容补丁；基线和提案各有独立 JIT cache。容量 128、expected M=8，每个活跃专家 4 行，FP8 单位 scale。每次 replay 十次 GEMM，预热三轮后取十一轮 CUDA event 中位数再除以十。128 组、N×K=2048×768、仅 4 组活跃时 18.34→9.73 µs；反序测量 18.85→9.92 µs。同 shape 的 128 组全活跃时为 131.25→127.26 µs。另一组 64 专家全活跃、4096×2048 的对照两种测量次序下差值异号。

### 适用性与局限
目标 MoE 若在 Hopper decode 上使用这条 masked GEMM 路径，可按本地专家数与实际活跃比例评估。测量未计路由、EP 通信或 PD 交接，也无 DeepSeek、Kimi、GLM 整机 TPOT 数据。数字来自作者，未在本机复现。

### 待验证
按目标模型实际 EP 度数采集每 rank 的本地组数；不足 64 组时此优化不会启用。重放长尾路由与整批活跃两类负载，比较 kernel 时间占比和端到端 TPOT。原文以表格报告，无需下载的实验位图。

### 可追溯证据
- [code_verified] SM90、MGroupedMasked 且组数至少64时，warp 查找代替串行扫描。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/3d33685376072d3ece60d405671ad265737a8033/deep_gemm/include/deep_gemm/scheduler/gemm.cuh)，锚点：L187–249
- [author_reported] 单 H20，128 个本地组仅 4 个活跃时，作者的 FP8 masked GEMM 从 18.34 降至 9.73 µs；稠密对照几乎持平。：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/571)，锚点：Kernel timing / Verification

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-e983f569f09bb66cea:end -->
