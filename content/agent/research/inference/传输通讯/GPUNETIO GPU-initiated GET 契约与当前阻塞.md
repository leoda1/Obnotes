# GPUNETIO GPU-initiated GET 契约与当前阻塞

<!-- fetch-tech:evidence-44f7b4d4a560bf54ab:begin -->
## 2026-11-06 · [RFC] GPUNETIO GPU-initiated GET prototype for registered views

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2544) | 原始日期：2026-10-28T17:49:10Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-06|2026-11-06]]

### 问题与结论

NIXL Draft PR #2544 讨论 GPU-initiated GET：GPU 根据 hash/index 结果从远端已注册 view 读取数据到本地 destination，面向 SGLang shared Engram 的共享 Host table 场景。它是设计/证据草案，不是当前 main 可编译的 GET 实现。当前 upstream main 的 device GPU API 有 PUT、status、atomic-add 和 pointer helper，没有 GET dispatcher；当前公开 GPUNETIO view/compat 路径也不存在。

最重要的结果不是“GET 加速了多少”，而是把实现边界写清楚：accepted/in-progress/terminal success/error 状态、destination visibility、source/destination/MR/status/scratch 生命周期，以及 remote memory type 必须由支持的 SDK 明确定义。旧 DOCA 3.1 `DUMP_AUTO` 的私有 reference 不能直接移植成 DOCA 3.5+ public API。

### 技术实现

#### 拟议的一次 GET 生命周期

初始范围是一个 GPU thread caller、一个 peer、一个 shared QP lane、同时最多一个 GET。source view 在远端，destination 和 SDK scratch 在本地。提交只能返回 accepted/in-progress 或同步 rejected；只有 accepted request 可以 poll。terminal error 要锁住 lane，timeout 不是 cancellation，直到安全 QP teardown 前仍需保留对象。

### 调用逻辑

```text
GPU consumer thread
  └─ 计算 Engram hash/index
       └─ 生成 remote source view element + local destination view
            └─ GPU GET submit
                 ├─ direction/range/peer/memory-type validation
                 ├─ accepted -> shared QP lane in-flight
                 └─ rejected -> no poll, caller handles synchronous error
                      └─ poll status
                           ├─ in-progress -> retain view/MR/buffer/status/scratch
                           ├─ terminal success -> perform documented visibility step
                           │    └─ local GPU consumer reads destination / validates guards
                           └─ terminal error -> latch lane; retain objects until safe teardown
```

这是 PR 中的拟议 contract/dataflow，不是已核实的 current-main API 调用图。PR 特别要求不能把 PUT receiver 的 `cuFlushGPUDirectRDMAWrites` 证据自动当作 GET visibility 证明。

#### 内存类型与 SDK 边界

验证过的 Engram owner 是约 202 GB 的 pinned Host/`DRAM_SEG` table；与之配套的独立 #2234 PUT proposal 的 native view builder 当前只接受 `VRAM_SEG`，且没有 `compat::get`。因此第一版 portable correctness test 可以先做 VRAM-to-VRAM，但要复现 Engram 必须明确 Host source 支持，不能从 VRAM-only 代码推断。

NIXL core 不应知道 Engram row layout、FP8 scale、hash 或 serving policy。默认 host READ/WRITE path 保持不变，GPU GET 作为 opt-in transport primitive；后续至少需要 public direction-aware GET API、dispatcher arm、supported DOCA profile adapter、memory admission 和双进程 owner/consumer correctness test。

### 证据与实验

- 代码/设计：open PR [#2544](https://github.com/ai-dynamo/nixl/pull/2544)，固定 head `4d3573c5a6bf2e89924040c2cb00c91ac5a16a4e`，base `2170648a6b149bb484f390a71275848a3c2a8af5`。Diff 是 docs 和 inspection-only legacy reference，没有当前 C++ GET implementation。
- 当前 main audit：PR 文档固定检查 upstream main `06dd03bac41d7560809695f0a2e81fc31b855e32`，未找到 transfer GET 或 native GPUNETIO view/compat path；#2234 `d575619...` 是独立 PUT/completion proposal，不是本 PR base。
- 应用证据：legacy research implementation，C8，三轮每 arm 32 个测量请求，16K input、64 output、DP8 decode graph、SWA0.05、HiCache32。local table vs shared remote table：TTFT p50 1638.417 -> 1653.214 ms（+0.903%），TPOT p50 2.116503 -> 2.116785 ms（+0.0133%），throughput 279.958 -> 278.693 tok/s（-0.452%），192/192 outputs 完成，96 对 hash 一致。
- 3P1D follow-up：4 physical nodes/32 H20，3 TP8 P groups + 1 TP8/DP8 D，C24，3 x 96 requests/arm；TTFT p50 1632.793 -> 1647.930 ms（+0.93%），throughput 834.304 -> 828.517 tok/s（-0.69%），576 outputs 正确、288 paired hashes 一致。Native 先于 Shared 且没有 post bracket，小差异不能作为因果 GET cost 或稳定 speedup。
- 以上是 application-level local table vs remote table evidence，不是 GPU GET vs host READ microbenchmark；没有 current-main C++ build、DOCA 3.5 build 或本机 GPU 复现。

### 适用性与局限

对 PD 分离的直接价值是：P 侧可共享大表，D 侧仍走正常 Mooncake KV transfer；它解决的是远端只读状态/Engram table 的 ownership，不是 P->D KV payload transport，也没有改变 decode KV transfer protocol。对 DeepSeek/Kimi/GLM 只有架构层面的潜在适用性，不能把 Engram 的 H20 应用数据写成目标模型 PD 性能。

当前最大阻塞是 SDK contract：public GET symbol、ticket/scratch、completion、visibility、error/lane reuse 和 memory type 都未定。legacy DOCA 3.1 private internals 不能作为 current SDK evidence；Host/DRAM_SEG owner 与 VRAM-only proposed view 之间还有明确缺口。

### 待验证

- 在支持的 DOCA/GPUNETIO SDK 中确认 GET primitive、remote source memory type、destination visibility 和 terminal error semantics；不要从 legacy `DUMP_AUTO` 猜签名。
- 先实现 VRAM-to-VRAM 双进程 guard-byte correctness test，再单独加入 pinned Host/DRAM_SEG owner path。
- 对 accepted/busy/rejected/timeout/error/lane reuse 和 MR lifetime 做状态机测试；accepted 后的 timeout 不得提前释放 buffer/view/status。
- 在同一输入上交替 Native/Shared 并加入 post bracket，区分 table GET 成本、网络噪声和 P/D Mooncake 成本。

### 可追溯证据
- [code_verified] Draft requires one in-flight GET, accepted vs rejected submission, terminal status, visibility step and retention until safe retirement; timeout is not cancellation.：[证据](https://github.com/ai-dynamo/nixl/blob/4d3573c5a6bf2e89924040c2cb00c91ac5a16a4e/docs/GPUNETIO_DEVICE_GET_PROTOTYPE.md)，锚点：Prototype scope, state machine, visibility and lifetime rules
- [code_verified] Current main has PUT/status but no transfer GET or native GPUNETIO view path; separate #2234 view builder is VRAM-only and has no compat::get.：[证据](https://github.com/ai-dynamo/nixl/blob/4d3573c5a6bf2e89924040c2cb00c91ac5a16a4e/docs/GPUNETIO_DEVICE_GET_DEPENDENCY_AUDIT.md)，锚点：What current upstream main provides / separate #2234 proposal
- [author_reported] Legacy application evidence compares local vs shared remote table, not GPU GET vs host READ; results are correct but not causal GET speedup proof.：[证据](https://github.com/ai-dynamo/nixl/pull/2544)，锚点：Engram motivation and 3P1D report

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-44f7b4d4a560bf54ab:end -->
