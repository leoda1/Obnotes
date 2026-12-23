# SM100 sparse decode head64寄存器溢出与sink延迟加载

<!-- fetch-tech:evidence-d052f1fdecf7096584:begin -->
## 2026-11-10 · Fix register spilling in SM100 sparse decode head64 split-KV kernels

来源：[原文](https://github.com/deepseek-ai/FlashMLA/pull/253) | 原始日期：2026-11-08T23:42:00Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-10|2026-11-10]]

### 问题与结论

FlashMLA #253 当前仍为 open，固定 head `dca019824f3560e0315c479724abdccbf3421c35`，base `395cb3afbb331fef7b1b21e9340861b9436b42d8`。它修复 CUDA 13.2 及更新版本下 SM100 sparse decode head64 的 split-KV 编译寄存器溢出：`idx_in_warpgroup` 在寄存器重分配前计算，`attn_sink` 在主循环前加载但只在循环后使用，二者导致 `v41_h64.cu` / `v41fp4_h64.cu` 出现 stack frame 和 spill。

这不是新的 attention 算法，而是让默认 spill check 在 CUDA 13.2/13.3/13.4 上重新通过，同时保持结果。对 DeepSeek-V4.1/GLM 类实际 dispatch 到该 SM100 head64 sparse decode 的路径有直接工程价值；对 Kimi 普通 MLA、H3 视频 attention 或未使用该模板的模型没有自动适用性。

### 技术实现

固定源码原来在函数 prologue 计算 `threadIdx.x % 128`，然后在 `warpgroup_reg_alloc<224>()` 之前把它活跃在后续 warpgroup 代码中。修改后只在需要该 index 的两个 warpgroup、且完成 register allocation 后计算：scale/exp warpgroup 在 `warpgroup_reg_alloc<224>()` 后计算，dequant warpgroup 在 `warpgroup_reg_alloc<208>()` 后计算。这样减少了跨 warpgroup 的活跃寄存器范围，避免 ptxas 将它放入 local stack。

`attn_sink` 的加载也从主循环前移除，改到所有 split/no-split 的 KV 主循环结束后。它只在 no-split 路径的最终 O normalization 使用；split-KV 由 combine kernel 统一处理 sink，所以 split 请求根本不需要提前加载它。padding head rows 仍避免读取 OOB sink。

修复同时把 `args.is_no_split` 纳入 sink guard：no-split 且真实 head row 时才读取 `params.attn_sink`，否则使用 `-inf`。这不仅减少 live range，也把 split combine 的责任边界写进了 kernel。

### 调用逻辑

```text
run_flash_splitkv_mla_fp8_sparse_kernel<Config>()
  └─ KernelTemplate::run()
       └─ flash_fwd_splitkv_mla_fp8_sparse_kernel_devfunc()
            ├─ WG0: warpgroup_reg_alloc<224>()
            │    └─ 计算 idx_in_warpgroup（不跨越寄存器重分配）
            ├─ WG1/WG2：TMA Gather4 → dequant → QK/PV barrier chain
            └─ KV 主循环结束
                 ├─ no-split：按真实 head row 延迟加载 attn_sink
                 │    └─ O / LSE normalize
                 └─ split-KV：不读 sink
                      └─ partial O/LSE → combine kernel 统一处理 sink
```

这是固定 CUDA 源码的调用/生命周期图；它不改变 TMA、warpgroup barrier 或 split-KV combine 的通信语义。

### 证据与实验

固定代码证据：`csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh`，head `dca019824f3560e0315c479724abdccbf3421c35`。关键改动位于 `warpgroup_reg_alloc<224>` 后的 WG0 index、主循环末尾 sink 加载以及 `warpgroup_reg_alloc<208>` 后的 dequant index。

PR 作者在 B300 `sm_103a`、CUDA 13.4、PyTorch 2.13 验证：CUDA 13.2/13.3/13.4 均通过 spill check；sm_100a 与 sm_103a 的 head64 decode kernels 无 stack frame/spill，其他 kernel SASS 未改变。`tests/test-sparse-decode.py` 报告 1534/1534 通过，output 和 LSE 对 main bitwise identical。sm_100a 是 compile-time 检查，未在该 PR 描述中报告实际运行卡。

额外 36 个 split-KV cases 的作者报告中，修复后的 geomean overhead 为 +0.06%，最差为 +0.6%，示例从 14.02 us 到 14.10 us；no-split head64/head128 在噪声内不变。以上是作者报告，本 Mac 未运行 CUDA 编译或测试。

### 适用性与局限

该修复的直接目标是 FlashMLA SM100/SM103 sparse decode head64，尤其是 CUDA 13.2+ 下开启 register spill check 的构建。它对 P/D 分离属于 D 侧本地 kernel build/runtime 正确性，不涉及 P→D KV transfer、RDMA、NCCL 或调度。

不能因“DeepSeek/GLM 使用 sparse MLA”就把该修复外推到所有 sparse MLA：必须核对具体 model type、head count、KV format、split/no-split dispatch 和构建 CUDA 版本。CUDA 13.1 没有该 spill 触发条件；关闭 spill check 只是绕过构建保护，不是等价修复。

### 待验证

- 在 SM100a 与 SM103a 各自用 CUDA 13.2/13.3/13.4 编译并运行 1534-case suite，确认生成 SASS 无 spill。
- 对 split/no-split、attn_sink enabled/disabled、padding head rows 和 FP4 extra cache 做输出/LSE bitwise 对照。
- 在 DeepSeek-V4.1/GLM 实际 serving build 记录 kernel 选择、寄存器数、occupancy、split-KV latency 和端到端 TPOT。
- 核对 #253 合入 commit 与 release，避免仅按 open PR 的 head 判断已进入生产 wheel。

### 可追溯证据
- [code_verified] The patch moves idx_in_warpgroup after register reconfiguration and loads attn_sink after the main loop only for no-split requests.：[证据](https://github.com/deepseek-ai/FlashMLA/blob/dca019824f3560e0315c479724abdccbf3421c35/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh)，锚点：warpgroup_reg_alloc, idx_in_warpgroup and delayed attn_sink, fixed SHA dca019824
- [author_reported] CUDA 13.2/13.3/13.4 spill-check, 1534/1534 correctness and split-KV overhead are author reported; no local CUDA reproduction.：[证据](https://github.com/deepseek-ai/FlashMLA/pull/253)，锚点：Description, Validation, Performance

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-d052f1fdecf7096584:end -->
