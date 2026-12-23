# Hopper稀疏MoE masked GEMM的warp扫描调度

<!-- fetch-tech:evidence-517d92d5d12c6200f7:begin -->
## 2026-12-16 · [SM90] Schedule sparse masked BF16 and FP8 grouped GEMMs with warp scans

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/571) | 原始日期：2026-12-13T14:12:40Z | 状态：closed | 日报：[[agent/research/weekly/2026-Q4#2026-12-16|2026-12-16]]

## Hopper 稀疏 MoE masked GEMM 的 warp 扫描调度

### 问题与结论

DeepGEMM #571（原始 2026-12-13，open）针对 Hopper masked M-grouped GEMM 的低负载场景。很多 local experts 没有 token 时，persistent CTA 逐组串行读计数，遍历空专家可能比运行有效 tile 更贵。

### 技术实现

仅在 SM90、MGroupedMasked 且 `kNumGroups >= 64` 启用 `kWarpScan`。每 lane 读取一个 group 的 `ceil(rows/BLOCK_M)`，用 `__shfl_up_sync` 做含本组前缀和；`__ballot_sync` 找出当前 CTA tile 所属 group，再由 `__ffs` 选择 owner。窗口前缀保留在寄存器，跨空窗口继续推进。TMA warp 全员参加 scan，但仅 lane0 推进 TMA pipeline，原 tile order 和 swizzle 保持。小于64组保留串行路径。

### 调用逻辑

```text
m_grouped_*_gemm_masked
  └─ persistent CTA → Scheduler::get_next_block
       ├─ find_masked_group → warp prefix scan
       ├─ ballot/ffs → group and cumulative M blocks
       ├─ get_swizzled_block_idx
       └─ TMA lane0 + math warps execute valid tile
```

### 证据与实验

作者在单 H20、CUDA 13.0.88、PyTorch 2.14.1+cu130、独立 JIT cache 测量。128 groups、N×K=2048×768、每活跃 expert 4 rows：FP8、4 active 从 18.34→9.73 us，反序为18.85→9.92 us；128 active 为131.25→127.26 us。BF16 4 active 26.46→17.95 us。每次 replay 10 calls，预热3轮后11轮 CUDA event 中位数。graph replay 改 mask 并逐元素核验有效输出，空组保持未写。未测 EP communication、PD、目标模型服务或其它 NVIDIA 架构。

### 适用性与局限

DeepSeek 等 MoE decode 若使用同类 Hopper masked grouped GEMM，可作为 kernel 调度候选；对 Kimi/GLM 需确认内核分支。它不减少 KV 传输，也不改变专家路由，只减少稀疏 mask 的调度扫描。PR 当前 open，数字是作者报告。

### 待验证

在目标模型的真实 local expert count、top-k、长尾分布下测 kernel 与 TPOT；比较 32/64 边界、动态 CUDA Graph replay、FP8/BF16 和多节点 EP。

### 可追溯证据
- [code_verified] kWarpScan、shuffle prefix、ballot/ffs 和 persistent CTA 调度：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/3d33685376072d3ece60d405671ad265737a8033/deep_gemm/include/deep_gemm/scheduler/gemm.cuh)，锚点：L187-L249
- [author_reported] H20、CUDA 13、masked graph replay 与作者计时：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/571)，锚点：Kernel timing / Verification

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-517d92d5d12c6200f7:end -->
