# 稀疏MLA共享内存复用与跨warp同步

<!-- fetch-tech:evidence-6423a3c49cba555fad:begin -->
## 2026-10-29 · Fix a race on rowwise_max_buf before the li exchange in the SM100 sparse decode head64 kernel

来源：[原文](https://github.com/deepseek-ai/FlashMLA/pull/241) | 原始日期：2026-10-26T19:32:05Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-10-29|2026-10-29]]

### 问题与结论

补读未读队列：FlashMLA #241 于 2026-10-26 创建，2026-10-27 已采集为 merged；本文分析固定 head `dfb98e0ef9cd23deb20683889e728faf46d434d3`。今天 GitHub/API/原始文件均连接失败，因此沿用 10 月 28 日保存的真实 diff、PR 描述和完整 kernel 文件，不能据此确认当前发布版本是否包含修复。昨天只作代码核对，今天补全同步与数据流分析。

结论：**共享内存写后同步，只能保证本轮写入可读，不能自动保证所有读者在下一次覆写前已完成。** sparse decode head64 在最后一个 KV block 结束后，用 `rowwise_max_buf` 从交换最大值切换为交换 softmax 分母 `li`，漏掉了“读完旧值”的同步。修复在切换用途前增加 128-thread 的 `wg0_sync`。这属于正确性修复，没有新增加速算法。

已读固定版本完整 `kernel.cuh` 及实际单行 diff。无 NVIDIA 实验复现；PR 中测试和计时均为作者报告。

### 技术实现

#### 三个 warpgroup 各自负责什么

launch 使用 384 threads，共三个 128-thread warpgroup。WG0 做 scale、exp、softmax 状态更新和输出归一化；WG1 中有负责 QK/PV 的 MMA warp、TMA raw KV 取数 warp，以及 index→TMA coordinates/mask 的 warp；WG2 从 FP8/FP4 raw cache 反量化成供 MMA 使用的共享 tile。具体 cache ABI 由编译期配置选择，不能把不同模型族的维度混作一个通用 MLA 格式。

WG1 等 `bar_quant_part_dequant_ready` 后发 QK，产生 `bar_qk_done`；WG0 等 QK 完成，计算概率块并发布 `bar_so_ready`；WG1 再进行 SV 并发布 `bar_sv_done`。WG2 复用反量化 stage 前也要等旧 SV 完成。这里的 producer/consumer barrier 是 tile 生命周期约束，不能替代 WG0 内另一块 scratch 的读写同步。

#### 竞态发生在用途切换处

固定源码 L219–222：线程 t 写 `rowwise_max_buf[t] = cur_pi_max`，执行 128-thread `wg0_sync`，再读配对线程 `t ^ 64` 的槽位。每行的两半分布在不同 warp；warp 内同步不保证另一半已读完。

在一般循环迭代中，下一轮顶部 L196 的 `wg0_sync` 约束上一轮 scratch 使用结束。但最后一轮退出后没有下一轮顶部 barrier。先跑完的线程可能在对方仍停于 L222 前时，把槽位写成自己的 `li`。慢线程随后读到 softmax 分母而不是 row maximum，破坏两半共同的 maximum、缩放和 LSE。

已有 L220 barrier 发生在两个线程的旧值读取之前，无法证明“读旧值”先于“写新用途”。`__any_sync` 只覆盖 warp；若干 `.arrive()` 是通知而不是等待所有 WG0 读者完成；MMA fence 也不是这两个普通 shared accesses 的跨 warp happens-before。

修复后的顺序为：

1. 所有 WG0 线程读完最后一轮 maximum。
2. L289 新增 `wg0_sync`，形成旧 scratch 使用结束边界。
3. L290 写 `li`。
4. L291 原有 `wg0_sync`，使所有 `li` 写入对交换可见。
5. L292 读取配对 `li`，再写 LSE/归一化输出。

一个 barrier 负责 read-before-overwrite，另一个负责 write-before-read，不能合并成“有 barrier 就安全”。

### 调用逻辑

```text
run_flash_splitkv_mla_fp8_sparse_kernel<CONFIG>()
  └─ KernelTemplate<CONFIG>::run() → 配置 TMA / shared memory / grid
       └─ flash_fwd_splitkv_mla_fp8_sparse_kernel_devfunc()，384 threads
            ├─ WG1 取 indices 与 raw KV → WG2 dequant → quant_part_ready
            ├─ WG1 QK → qk_done → WG0 scale/exp → so_ready → WG1 SV
            └─ WG0 最后一个 KV block
                 ├─ 写 cur_pi_max → wg0_sync → 读配对 maximum
                 ├─ 完成本轮概率和 li 更新
                 ├─ 新增 wg0_sync ← 等所有旧 maximum 读者结束
                 ├─ 覆写 scratch 为 li → 原有 wg0_sync → 读配对 li
                 └─ 写 LSE；等 sv_done → 输出归一化和存储
```

### 证据与实验

代码证据：固定 `kernel.cuh` L194–222 为循环内交换，L281–292 为用途切换，L308 起等待 SV 后输出，L738 为公开模板入口的调用。实际 diff 仅新增用途切换前一条 barrier。

作者验证对象为 **B200 / sm100a、CUDA 13.2、PyTorch 2.14.1+cu130、FlashMLA main `0f11e17`**，运行 sparse decode 测试。原版与修复版各 1534/1534 通过；人为令线程 64–127 在最后一轮 barrier 后、配对读取前延迟 2M cycles 时，无修复为 897/1534，通过修复恢复 1534/1534。强制调度试验验证“合法 interleaving 可出错”，不说明生产中错误概率。

作者报告几何平均 TFlops 657.5 与 657.8、寄存器数均 168，不能由这一个均值判断所有 shape 完全无性能损失。该实验跳过 register-spill 检查；作者称 CUDA13.2 基线 split-KV 原已有 20-byte spill，修复未改变。没有模型、batch/长度全矩阵及线上服务指标，不外推 TTFT 或端到端收益。

PR 描述另引 PTX verifier 的 race-free 结果和一个 prefill 独立 buffer 对照。本次未运行 verifier，也未取得其完整证书或那个对照文件，均按作者报告保存。

### 适用性与局限

适用范围首先是 SM100 sparse decode head64 实际 dispatch 到此模板的配置；DeepSeek/GLM 服务需按冻结版本 kernel 分派与 cache format 判断，不能只按模型名认定受影响。Kimi 的普通 MLA 或 H3 DiT 不因此自动受影响。

P/D 分离不会改变这个 kernel 内的 happens-before 问题。它影响 D 侧数值正确性，和 P→D transport 远端完成是不同层次。已有主题 [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|同轨KV中转]] 也涉及 buffer 复用，但此处的读者是 WG0 的其他 warp，不是 NIC。

没有可下载且有助核验的官方关键图；用上述由实际源码得到的执行图记录，不生成装饰图片。

### 待验证

- 网络恢复后核实 merge commit、首个含修复的 release，以及目标服务实际加载的 FlashMLA build。
- 在部署 GPU 重跑包含最后一轮延迟注入的最小测试；同时检查 empty indices、split/no-split 和不同 top-k。
- 测量 barrier 的每形状开销，检查新的 scratch 复用点，不以整体 TFlops 均值替代尾部回归。
- 补读相邻 prefill scratch 分配与 verifier 证明条件，验证不同 CUDA 编译器的代码生成。

### 可追溯证据
- [code_verified] 循环内写后barrier不能保护最后一次配对读与后续li覆写；修复在用途切换前增加128-thread barrier。：[证据](https://github.com/deepseek-ai/FlashMLA/blob/dfb98e0ef9cd23deb20683889e728faf46d434d3/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L219)，锚点：L194-222 loop scratch exchange; L288-292 scratch reuse
- [author_reported] 作者B200强制延迟暴露合法竞态；修复恢复1534/1534，不代表生产频率已测。：[证据](https://github.com/deepseek-ai/FlashMLA/pull/241)，锚点：archived 2026-10-28 description, Validation / B200 table

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-6423a3c49cba555fad:end -->
