# PD缩容时的域约束与请求迁移

<!-- fetch-tech:evidence-5163a0b00b79ddf4dc:begin -->
## 2026-11-21 · fix(router): migrate a disaggregated request whose decode domain empties after prefill

来源：[原文](https://github.com/ai-dynamo/dynamo/pull/19206) | 原始日期：2026-11-19T19:18:55Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-21|2026-11-21]]

### 问题与结论

2026-11-21深读Dynamo #19206，原始2026-11-19，当前open。固定head `6ca3a59b32cd1a055ebe7edf06c51db63f911711`，base `b57aee492bd9bbc2d899b79503656da52c6163db`。完整6文件diff已读，并沿固定版本读取routing、handoff和migration上下文。

required KV-transfer domain要求D与P在可传输域内。P已经发出后，原域所有D退出，旧路径返回不可迁移500，并让bootstrap P继续保留无人来取的KV。补丁将满足条件的无候选错误归为WorkerUnavailable（503），允许既有迁移机制重试；记录原P到排除集合，并取消仍在后台运行的P。

这是请求恢复与资源持有时间的修复，不增加跨域RDMA能力。成功重试要有其他可用P/D域、可重放请求及剩余预算；503不等于必定恢复，stop_generating也不是GPU/NIC已同步排空。

### 技术实现

#### 在classifier生命周期决策前重分类

`select_with_request_lifecycle`在worker选择失败后先调用`decode_domain_unreachable()`，再决定classifier lifecycle是prepare_retry并存回MigrationState，还是abort。Prefill phase直接走原选择路径，query-only也不进入该生命周期逻辑。

重分类要求请求带`staged_kv_cleanup`；错误链存在NoEndpoints或Unavailable；不是classifier failure；required_taints中至少有topology前缀。然后对workers_with_configs结合available_instance_ids检查是否仍有兼容worker。这里使用完整required constraints，而非只检查某个zone字符串；忽略本请求迁移排除集合以判断域是否真的没有可用候选。若discovery没有返回可用列表，代码不会自行把所有worker视作失联。

满足条件后构造WorkerUnavailable；若有MigrationState和prefill_worker_id，调用`record_failure(prefill_worker_id, ...)`。目的是避免下一轮又因prefix命中和低负载选回原P。它不是全局拉黑该worker，也不会删除其cache。

#### 迁移与取消各有边界

现有migration模块按错误reason允许worker_unavailable；pool Unavailable本身不直接等价。classifier拒绝、取消、deadline和capacity pool exhaustion等保持阻止重放的规则。guided decoding、n>1、generation artifact或执行策略不允许replay的请求也可没有重试预算。

`PrefillTask.forward_decode`同时观察后台P和D dispatch/stream。对明确CapacityExhausted或WorkerUnavailable错误链，`cancel_prefill_on_decode_rejection`调用P context的`stop_generating()`。这些错误表示D未接收请求，因此可要求P停止；模糊transport失败仍保留原独立清理，防止已经开始取KV的D失去来源。

drop观察者原本不会abort后台task，客户端断开仍不应直接破坏可能被D使用的KV。若P已经完成，非bootstrap路径没有新增提前释放协议；释放booking和释放engine/NIC缓存也不是同一个动作。取消请求到实际回收完成的时延需要另测。

硬pin按当前tracker phase解释：decode失败时仅pin prefill未必阻止retry，但下一轮P仍可被硬pin回原worker，直到migration-limit耗尽。无tracker时任一显式pin都会阻止猜测式迁移；不能笼统说“所有pin都不迁移”或“排除集合总能覆盖pin”。

### 调用逻辑

```text
P dispatch完成handoff，D请求携带staged KV及required topology约束
  └─ RoutingHost.select_with_request_lifecycle()
       └─ worker选择失败 → decode_domain_unreachable()
            ├─ 非目标错误/无staged KV/classifier失败 → 保留原错误
            ├─ 仍有兼容且可用D → 保留原错误
            └─ 域内无可用D → WorkerUnavailable
                 ├─ MigrationState.record_failure(原P)
                 └─ 可迁移+允许replay → park classifier lifecycle
后台PrefillTask.forward_decode()
  └─ D dispatch或stream明确拒绝 → stop_generating(P context)
       └─ 返回错误给既有RetryManager
            ├─ 无预算/当前phase硬pin/不可重放 → 返回失败
            └─ 释放上一轮prefill booking → 新P/D尝试
                 └─ 普通选择排除失败P，继续既有handoff/传输
```

本图是host async控制流；取消标志不等同CUDA event、MR注销或传输完成，底层执行链未在此次全审。

### 证据与实验

[routing_host/kv.rs](https://github.com/ai-dynamo/dynamo/blob/6ca3a59b32cd1a055ebe7edf06c51db63f911711/lib/llm/src/kv_router/routing_host/kv.rs) L149起生命周期处理及L695起新函数；[handoff.rs](https://github.com/ai-dynamo/dynamo/blob/6ca3a59b32cd1a055ebe7edf06c51db63f911711/lib/llm/src/kv_router/prefill_router/handoff.rs) forward_decode及L285起cancel helper；同SHA`migration.rs`的eligible reason、phase pin和retry限制。

新增Rust回归用同一MigrationState连续尝试P3/P4，检查排除集合累积、classifier lifecycle被park、无staged KV/非topology/classifier/cancel/域仍有D不被重分类；再让唯一D不可用验证分类变化。handoff参数化测试加入WorkerUnavailable，mock E2E将期望500改为503。完整diff无新GPUkernel。

作者报告两个集群，各两组P/D域，DeepSeek-V4-Flash、SGLang、NIXL、KV router、migration-limit3，仅换frontend binary。缩容负载实验旧500为16/10954、16/8928，补丁0/10820、0/8944；分母不同不是严格逐请求配对。全部worker在线时200题GSM8K为0.955/0.965且无HTTP错误，不能推成迁移中生成逐token一致。

报告没给GPU型号/数量、网络、权重/KV精度、TP/EP、prompt长度、并发分布、重试附加TTFT或engine回收时延。故只支持作者场景的恢复改善，不支持性能加速或三目标模型通用保证。本Mac未执行外部代码；源材料无关键原图。

### 适用性与局限

直接模型证据限DeepSeek-V4-Flash；Kimi/GLM可借鉴host路由机制，但混合cache、bootstrap和replay资格需按引擎验证。required仍保持同域约束，修复通过重新选P而非让D跨禁用网络域取旧KV。此前[[agent/research/inference/调度与系统/KV路由的共享缓存与peer副本计分|缓存credit计分]]处理选哪个worker更便宜，本主题处理选完P后拓扑失效，不能靠调credit解决。

PR已知非bootstrap staged KV不提前释放；跨P重试仍会出现既有`Conflicting request tracker write`日志；没有证明所有缩容、leader失败或传输中断都安全。#19130的dispatch前域准入是独立预防层，本次没有深读它。

### 待验证

- 在目标真实PD部署故障注入D域退出、P退出和discovery滞后，分别测最终错误率、重试次数、TTFT及KV回收时延。
- 验证phase pin、classifier拒绝、取消/deadline、guided decoding等不应重试的边界。
- 观察bootstrap stop信号后engine释放、NIXL transfer handle和MR生命周期，不从503推断物理传输已停止。
- 对非bootstrap增加明确staged KV清理证据，并核对迁移前后输出、usage、trace与tracker一致性。

### 可追溯证据
- [code_verified] 在classifier生命周期决策前重分类，检查staged KV、无候选、topology required和域可用性，并记录原P失败。：[证据](https://github.com/ai-dynamo/dynamo/blob/6ca3a59b32cd1a055ebe7edf06c51db63f911711/lib/llm/src/kv_router/routing_host/kv.rs)，锚点：select_with_request_lifecycle L149起与decode_domain_unreachable L695起
- [code_verified] 明确未被D接收的拒绝才stop P；后台task drop不abort，非bootstrap及物理回收仍有独立边界。：[证据](https://github.com/ai-dynamo/dynamo/blob/6ca3a59b32cd1a055ebe7edf06c51db63f911711/lib/llm/src/kv_router/prefill_router/handoff.rs)，锚点：PrefillTask.forward_decode、cancel_prefill_on_decode_rejection；同SHA migration.rs资格/phase pin
- [author_reported] 作者两组DeepSeek-V4-Flash/SGLang/NIXL域缩容错误率改善；GPU/网络/精度/并发等未完整给出，本机未复现。：[证据](https://github.com/ai-dynamo/dynamo/pull/19206)，锚点：Validation，6文件diff的Rust回归与mocker E2E

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-5163a0b00b79ddf4dc:end -->
