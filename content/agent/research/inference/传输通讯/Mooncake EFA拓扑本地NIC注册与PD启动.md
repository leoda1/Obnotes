# Mooncake EFA拓扑本地NIC注册与PD启动

<!-- fetch-tech:evidence-a051888627e762fef0:begin -->
## 2026-11-09 · [TE] feat(efa): register device buffers on topology-local NICs by default

来源：[原文](https://github.com/kvcache-ai/Mooncake/pull/5102) | 原始日期：2026-10-30T13:23:26Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-09|2026-11-09]]

### 问题与结论

Mooncake #5102 已合入，固定 head `71070af4bb47625d8dcb0b1d0cb08086e37053ae`，把 `MC_EFA_NIC_SELECTION=local` 设为 EFA device-memory registration 的默认值。每块 GPU 的 device buffer 只注册到拓扑上最近的 NIC；host memory 仍注册到所有 NIC，`all` 仍可显式恢复。

核心原因是启动时注册成本按 NIC fan-out 放大，而 `Topology::selectDevice()` 在第一次选择时本来就从 `preferred_hca` 选本地 NIC；其他 NIC 的 key 主要用于 retry。因此 local 在稳态 GPU-to-GPU bandwidth 上基本不变，却显著减少 KV cache registration 和 PD readiness 的启动时间。代价是本地 NIC 故障时 device buffer 不能通过非本地 NIC retry。

### 技术实现

`GlobalConfig::efa_nic_selection` 默认从 `ALL` 改为 `LOCAL`。EFA 初始化时根据 topology matrix 和 `context_names` 构建 `local_nic_map_`，并记录每个 CUDA device 的本地 NIC。注册 device buffer 时，local 模式缩小实际 MR registration 集合；host buffer 不走该 narrowing。

发送/读取路径的 `selectDevice()` 仍会先按 topology hint / buffer name 选择 preferred device，再按 retry count 走可用 key。固定源码注释说明：局部注册让第一次尝试命中本地 key，但如果 local NIC 全部不可用，`all` 才能提供非本地 key 作为 retry fallback。配置改变的是 memory registration coverage，不是把 transfer 从 one-sided RDMA PUT 改成另一种协议。

这对 PD 的关键作用在 startup：prefill 与 decode 两侧必须先完成大量 GPU KV buffer registration，才能进入真正的 KV transfer。local 把启动时的 N NIC fan-out 变成 GPU topology-local 子集，从而减少进入 ready 状态前的 CPU/provider 工作。

### 调用逻辑

```text
EfaTransport::initializeEfaResources()
  ├─ enumerate EFA devices → construct EfaContext per NIC
  ├─ MC_EFA_NIC_SELECTION=local
  │    └─ buildLocalNicMap(topology matrix, context names)
  └─ start transport resources

registerLocalMemoryInternal(segment, buffer)
  ├─ device buffer + local mode → topology-local NIC subset
  ├─ register MR / publish lkey-rkey per selected NIC
  └─ segment descriptor stores sparse per-NIC keys

EfaTransport::submitTransfer(...)
  └─ selectDevice(..., retry_count)
       ├─ retry 0 → preferred_hca / local key
       ├─ later retry → available keyed NICs
       └─ no keyed NIC → transfer failure
            └─ MC_EFA_NIC_SELECTION=all restores non-local retry coverage
```

这是 Mooncake 固定源码中的 transport 调用逻辑；PD controller、vLLM connector 和远端 admission 没有在本 PR 中修改，不能画成该 PR 已实现的完整 P→D service graph。

### 证据与实验

代码证据：`mooncake-transfer-engine/include/config.h` 的 `EfaNicSelection` 与 `GlobalConfig`；`src/transport/efa_transport/efa_transport.cpp` 的 registration comment、`initializeEfaResources()` 和 `selectDevice()`；`tests/config_test.cpp` 的 `DefaultsToLocal`、环境变量覆盖与空值测试。

作者在 2–3 台 p6-b300.48xlarge（8×B300、16 EFA、每 GPU 2 NIC）上使用 Mooncake main `811c97f0`、CUDA13 wheel 和 vLLM nightly `3966924d`，Kimi-K3 TP8×DCP8、Mooncake connector 做对照。all→local 的 slowest-rank KV registration 为 274→9 s；engine start 到 8 ranks 全部 registration 为 546→283 s；1P1D prefill TP8×DCP8 + decode TP8×DCP8 两端 ready 为 822→308 s。

同一平台 `transfer_engine_bench` 的 8-GPU write/read 为 761.8/763.4 vs 762.3/757.6 GB/s；单 GPU 为 95.7/94.6 vs 95.2/94.1 GB/s。参数是 1 MB block、write batch 32、read batch 64、10 s。8 个并发 greedy prompts 中 7 个输出逐字相同，第 8 个只因并发 batch composition 出现一个词差异；local PD reported 0 `TRANSFER_FAIL`、0 stall warnings。以上是作者报告，本 Mac 没有 EFA/B300，未复现。

### 适用性与局限

这是当前三类文本模型 PD 的直接传输层证据，但实测模型是 Kimi-K3，不能把 308 s readiness 直接当成 DeepSeek/GLM 性能。对 DeepSeek/GLM，只能推断“如果同样通过 Mooncake EFA 注册大量 GPU KV buffers，startup fan-out 可能是同类瓶颈”；KV layout、connector、TP/DP/DCP 和 EFA topology 仍需实测。

local 牺牲的是故障时非本地 NIC fallback，不是稳态带宽。拓扑缺失时源码会保留 all-NIC 行为；host memory 不受影响。该 PR 没有跨节点错误注入，也没有证明网络故障下的 retry 行为、registration cache 失效和 PD controller 的租约处理。

### 待验证

- 在实际 DeepSeek/GLM/Kimi PD 集群记录每 rank 的 registration bytes、NIC count、MR time、engine-ready 和 first KV transfer latency。
- 注入单个 local EFA NIC failure，比较 local 与 all 的 retry/failure/lease 行为，确认失败不会留下 stale key 或半-ready worker。
- 复测 p6-b300、p5 和不同 GPU buffer 数量；分离 topology discovery、MR registration 并发和 vLLM connector 的等待时间。
- 将 local 默认与 NIXL/Mooncake batch status、PXN/proxy GPU 路径组合测试；不要把本 PR 的启动优化和后续 transfer completion 优化合并归因。

### 可追溯证据
- [code_verified] LOCAL is the default for EFA device-memory registration while host memory remains all-NIC.：[证据](https://github.com/kvcache-ai/Mooncake/blob/71070af4bb47625d8dcb0b1d0cb08086e37053ae/mooncake-transfer-engine/include/config.h)，锚点：EfaNicSelection and GlobalConfig::efa_nic_selection, fixed SHA 71070af
- [code_verified] Topology-local NIC map controls device registration; first selection uses preferred_hca and retries need a keyed NIC.：[证据](https://github.com/kvcache-ai/Mooncake/blob/71070af4bb47625d8dcb0b1d0cb08086e37053ae/mooncake-transfer-engine/src/transport/efa_transport/efa_transport.cpp)，锚点：initializeEfaResources, registerLocalMemoryInternal and selectDevice
- [code_verified] The default and explicit all/local environment semantics are pinned by unit tests.：[证据](https://github.com/kvcache-ai/Mooncake/blob/71070af4bb47625d8dcb0b1d0cb08086e37053ae/mooncake-transfer-engine/tests/config_test.cpp)，锚点：EfaNicSelectionEnvTest DefaultsToLocal and environment override cases
- [author_reported] p6-b300 registration, PD readiness, bandwidth and correctness numbers are author reported; no local EFA reproduction.：[证据](https://github.com/kvcache-ai/Mooncake/pull/5102)，锚点：How Has This Been Tested and measurement table

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-a051888627e762fef0:end -->
