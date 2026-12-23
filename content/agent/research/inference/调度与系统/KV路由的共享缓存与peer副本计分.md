# KV路由的共享缓存与peer副本计分

<!-- fetch-tech:evidence-39b3df17ae5bf3ea09:begin -->
## 2026-11-19 · fix(router): avoid duplicate shared and peer cache credit

来源：[原文](https://github.com/ai-dynamo/dynamo/pull/18822) | 原始日期：2026-11-15T21:42:53Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-19|2026-11-19]]

### 问题与结论

2026-11-19完成归档，接续17日至18日已读材料。Dynamo #18822原始日期为2026-11-15，分析固定head `c0f9fd6bd609d8857bccfc24434a4660efde8b89`。该提案修复`kvcr`策略把同一段prompt的shared-cache命中和peer可复制前缀重复计入优惠的问题，避免冷worker凭重复credit胜过已缓存worker。

这是路由成本模型正确性修复，不是新RDMA协议或GPU优化。作者报告重叠缓存合成场景的CPU选择耗时增加约3%到7%，没有目标模型端到端加速证据。三目标模型是否获益取决于部署中真实的shared/peer重叠、复制成本与prefill重算成本。

### 技术实现

`copyable_blocks()`先取local前缀长度`L=device_overlap+host_overlap+disk_overlap`，donor可供复制的前缀长度为`S`。初值`C=max(S-L,0)`；没有copy offer、无cache、没有新增块，直接返回0。没有shared hits时返回C。

有shared hits时，对每个半开区间`[a,b)`计算其与`[T,S)`的交集。存在tier matches时`T=round(L)`；仅有accounting估计时`T=round(max(L,estimated_overlap))`。最终peer credit块数为：

```text
overlap = sum(max(min(b, S) - max(a, T), 0))
peer_copy_credit_blocks = max(C - overlap, 0)
```

`DefaultScorer::score_worker()`继续单独计算shared credit，再加入这里去重后的peer项；乘数仍为`shared_cache_multiplier`。不能把它概括为“所有local/shared层统一去重”：原default shared cutoff仍使用device overlap或accounting estimate，补丁只扣掉非本地可复制前缀中已经获得shared credit的交集。4.4和4.6的accounting估计经round会进入不同边界，不能擅自换成floor。

`SharedCacheHits`约定ranges已排序且互不重叠；`from_ranges`没有自动合并或校验。若上游提供重叠区间，sum可能重复扣除，末尾clamp只能避免负值，不能恢复正确成本。`WorkerCandidate`读取的缓存快照也可能滞后于真实engine状态。

`CopyCreditScorer`请求`WorkerInputs::KV_COPY`以拿到已有copy offer。它不自己发起网络传输，也不证明donor届时存活或数据可用；raw cached-token booking、选择的donor、default策略和拓扑过滤保持原语义。乘数为0时直接走原default scorer。

### 调用逻辑

以下是固定SHA上已有host选择路径；不虚构GPU完成事件：

```text
kvcr::build(config)
  ├─ shared_cache_multiplier == 0 → 原default scorer
  └─ CopyCreditScorer
       ├─ required_worker_inputs() → 原inputs + KV_COPY
       └─ score(context, candidates, costs)
            ├─ DefaultScorer.prepare() → 选择公共参数
            └─ 对每个WorkerCandidate
                 ├─ copyable_blocks()
                 │    ├─ 读取local tier长度与source_prefix_blocks
                 │    ├─ 求新增peer前缀C及shared扣除起点T
                 │    └─ 扫shared ranges → 减去[T,S)交集 → clamp到0
                 └─ DefaultScorer.score_worker(..., copyable)
                      └─ 原shared credit + 去重peer credit → worker成本
后续router按既有选择/offer提交复制意图
  └─ 实际复制完成、超时和engine可见性仍由原执行链负责
```

### 证据与实验

完整四文件diff包括production、文档、回归测试和Criterion基准，且读取固定head的`kvcr.rs`、`scorer.rs`、shared ranges及inputs上下文。核心锚点为[copyable_blocks L62起](https://github.com/ai-dynamo/dynamo/blob/c0f9fd6bd609d8857bccfc24434a4660efde8b89/lib/router-plugins/builtin/src/default/kvcr.rs#L62)与[score_worker L123起](https://github.com/ai-dynamo/dynamo/blob/c0f9fd6bd609d8857bccfc24434a4660efde8b89/lib/router-plugins/builtin/src/default/scorer.rs#L123)。父版本为`b20fe6fe94021b854597965c7305931175e8f482`。

作者报告的回归：旧逻辑选择worker0，新逻辑选择worker1，保留donor2和96 booked cached tokens；5种配置乘1024种shared hit mask，共5120组独立逐位置oracle；另测accounting估计0、4.4、4.6、12。完整builtin-policy suite报告120通过、2项既有忽略，父版本完整suite未重跑。socket受限沙箱内ZMQ生命周期测试abort，外部执行通过，不能隐藏这一环境条件。

CPU基准使用AMD Ryzen 7 6800H、Rust 1.96.1、每场景30个Criterion样本、200ms预热、500ms测量目标、每worker两个DP rank：

| worker数 | 父版本每次选择 | 补丁每次选择 |
| --- | --- | --- |
| 256 | 39.8 us | 42.5 us |
| 1024 | 190.9 us | 197.6 us |
| 4096 | 849.9 us | 873.3 us |

这些是作者短时单进程CPU合成结果，不是GPU推理吞吐；网络、precision、真实prompt/response长度、并发和TP/EP均无对应模型实验。此Mac未运行外部代码或复现GPU测试。原PR无有用技术图片，采用代码调用图，不下载无关示意图。

### 适用性与局限

适合同时利用shared KV与peer KV的PD路由，主要影响prefill放置及重算/搬运选择。DeepSeek/Kimi/GLM兼容性是系统层推断，不能据router单元测试认定三模型均有效。shared snapshot一致性、cache租约、donor失效和copy-vs-recompute实测仍是独立条件。关联[[agent/research/inference/传输通讯/index|传输通讯]]，成本收益需与真实传输完成语义一起判断。

PR提到的DeepSeek Ultrafast仅为比较背景，未移植其kernel、未证明其decode速度，也未复制参考代码；不要把参考项目的tokens/s写成本补丁数据。

### 待验证

- 对同一GPU、网络、引擎版本和模型做启用/禁用kvcr对照，记录shared/peer重叠率、复制字节、prefill重算量、TTFT和P99，而非只数cache hit。
- 验证shared ranges排序不重叠的上游保证，覆盖空区间、截断、accounting小数与滞后快照。
- 注入donor退出、KV驱逐、复制失败和fallback，核对booking回滚、最终输出及无死锁。
- 在多worker实负载下测router CPU增加是否被避免错误路由的收益抵消；保持GPU计算与路由计分的证据边界。

### 可追溯证据
- [code_verified] peer新增前缀扣除shared区间交集，default shared cutoff保留；KV_COPY仅提供已有offer。：[证据](https://github.com/ai-dynamo/dynamo/blob/c0f9fd6bd609d8857bccfc24434a4660efde8b89/lib/router-plugins/builtin/src/default/kvcr.rs)，锚点：copyable_blocks L62-96；scorer.rs score_worker L123起
- [author_reported] 5120组oracle和120通过为作者报告；Ryzen7 6800H短时Criterion选择成本增加3-7%，未跑GPU/RDMA/全模型。：[证据](https://github.com/ai-dynamo/dynamo/pull/18822)，锚点：Validation与CPU cost；head c0f9fd6b

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-39b3df17ae5bf3ea09:end -->
