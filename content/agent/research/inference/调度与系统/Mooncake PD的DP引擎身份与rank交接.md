# Mooncake PD的DP引擎身份与rank交接

<!-- fetch-tech:evidence-10cb356f689b14ca50:begin -->
## 2026-11-25 · fix(vllm): send the DP-suffixed engine id for Mooncake PD with DP prefill workers

来源：[原文](https://github.com/ai-dynamo/dynamo/pull/19470) | 原始日期：2026-11-24T12:29:43Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-25|2026-11-25]]

### 问题与结论

Dynamo #19470（2026-11-24 创建，未合并）解决 Mooncake PD 在 prefill 使用 DP>1 时的身份不匹配：vLLM engine core 注册的是带 `_dp{global_rank}` 后缀的 engine ID，而 Dynamo 旧交接参数只有 worker 配置中的基础 ID，decode 查询 bootstrap 找不到实际 prefill engine，返回 HTTP 500。

固定 head `1c2f23d768e7c58e7e8ac27dd35e3b7df387c997` 不只是补一个字符串后缀，而是先明确本次请求真正在哪个 DP rank 执行，再把相同的全局 rank 写进 decode 交接身份。这是可用性与控制协议修复，没有改变 KV 字节布局或传输带宽，也不能解决 hybrid model 的 P/D 不同 TP 状态重排。

### 技术实现

`KvConnectorProtocol` 每次 prefill 请求建立一个实例，新增 `needs_dp_rank=False` 和 `set_dp_rank()`；Mooncake 子类在 P 的 `data_parallel_size>1` 时需要 rank。每请求独立对象保存 `transfer_id` 与 `_dp_rank`，避免把不同请求的交接状态放入共享 protocol 实例。

`PrefillWorkerHandler._prefill_dp_rank()` 先把 router 的全局 rank 映射到本 worker 的局部 rank。以 `dp_range=(4,4)` 为例，router rank 6 对 vLLM `generate()` 传 local rank 2，对 protocol 则写 global rank 6。`dp_range` 的第二个字段是 rank 数量，不是结束坐标。external LB 时每 worker 一个 rank，hybrid LB 使用 local DP size，internal LB 使用配置 DP size；这些由 `dp_topology.get_dp_range_for_worker()` 决定。

如果 connector 需要 rank，而 router 没有指定或指定值超出本 worker 范围，handler 在自己管理的 ranks 中 round-robin pinning。随后将实际选择的 `dp_start+local_rank` 交给 protocol，再把局部 rank 交给 engine。不能直接把越界 router rank 的字符串发给 D，也不能让 engine 自选后又猜它选了谁。旧 `_to_local_dp_rank()` 的 warning 仍写“fallback to vLLM internal selection”，在这个新 Mooncake 路径上实际是 round-robin pin，日志有误导性。

`MooncakeConnectorProtocol.decode_request_kv_transfer_params()` 对基础 ID 追加 `_dp{rank}`；若需要 rank 却尚未设置则立即报错。NIXL 的参数来自 prefill response，LMCache MP 是共享缓存中介，Mooncake DP1 不加后缀，这些保持原路径。MultiConnector/PdConnector 解析到实际 PD 子 connector，并用 child config 的 engine ID，不能用 wrapper ID 替代。

在弹性 EP 缩扩容成功后，handler 从 engine 更新后的配置重新计算 `dp_range`，避免新请求仍被分配到已退役 rank。修改没有证明扩缩容过程中在飞请求的身份与配置快照原子一致：协议仍读取配置属性，这一并发窗口需要单独检查。

跨项目契约也已核对。vLLM v0.34.0 tag 解引用为 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`；`vllm/v1/engine/core.py` 1661-1666 行确实用全局 `dp_rank` 修改 engine ID，Mooncake `request_finished()` 在 1356 行返回 `delay_free_blocks, None`，不会给 Dynamo 一个可直接透传的真实 engine ID。vLLM 自带 proxy 从 bootstrap `/query` 读取各 rank ID，用 `X-data-parallel-rank` pin P，并在 D 请求中发送同一 rank 的 ID，支持补丁的根因解释。

### 调用逻辑

```text
vLLM DP engine core启动
  └─ base engine_id + _dp{global_rank} → Mooncake bootstrap注册

PrefillWorkerHandler._generate_token_mode(request)
  ├─ _prefill_kv_protocol()：每请求创建protocol与transfer_id
  ├─ _prefill_dp_rank(protocol, routed_global_rank)
  │    ├─ _to_local_dp_rank()：校验本worker范围
  │    ├─ Mooncake DP>1且未确定rank → 在本worker范围round-robin pin
  │    ├─ protocol.set_dp_rank(dp_start + local_rank)
  │    └─ 返回local_rank
  └─ engine_client.generate(data_parallel_rank=local_rank)
       └─ async返回prefill结果
            └─ _prefill_disaggregated_params()
                 └─ protocol.decode_request_kv_transfer_params()
                      ├─ transfer_id保持一致
                      ├─ remote_bootstrap_addr使用canonical helper
                      └─ remote_engine_id = child/base ID + _dp{global_rank}
                           └─ D查询相同engine的bootstrap信息 → 进行既有KV交接

成功scale_elastic_ep(new_size)
  └─ 等engine更新配置 → get_dp_range_for_worker() → 更新后续pinning范围
```

本图只延伸到已核的交接协议；Mooncake 底层 DMA 的线程、event 和完成回调没有在这个 diff 中改变，不把传输性能改善画进这条修复。

### 证据与实验

已读五文件完整 diff、相同 head 的 handler/protocol/topology，以及上述 vLLM 固定版本实现。核心改动在 `handlers.py` 1514-1516、4253-4272、4352-4369 行和 `kv_connector_protocols.py` 106-145 行；三个测试文件覆盖后缀、缺rank报错、global/local转换、未路由和越界pinning、MultiConnector及缩容范围更新。

作者报告 GLM-5.3-Flash：单节点 8×H200，P用0-3、D用4-7；vLLM0.34.0、Dynamo1.8.0.dev20261118叠加本PR两文件、Mooncake TE0.3.14，transport为TCP，router-mode=kv。两端开启EP、FP8KV、prefix cache，max-num-seqs12、max-num-batched-tokens8192、memory-utilization0.90、MTP关闭。闭环 c4/c12/c24，各120秒，约2K输入/256输出；另有11K retrieval prompts。

- P DP4+D DP4：旧实现单请求0/10、burst0/20、长输入0/3、load0/1104；修复后分别10/10、20/20、3/3、900/900。load每步固定时长，失败返回更快，所以请求数不同，不能用900对1104计算吞吐变化。
- 修复后c4/c12/c24 TTFT p90为686/1134/1435 ms，TPOT p90为13.8/16.7/21.2 ms。旧实现全失败，不存在可比较的成功请求延迟基线。
- P DP1 TP4+D DP1 TP4对照在两版本均成功；P DP4+D DP1 TP4旧版仍失败；同DP4配置改NixlConnector旧版成功，支持故障位于P侧Mooncake engine身份。
- P TP4与D TP1混用时，bootstrap lookup能成功，但作者的3个约11K retrieval样例全答错，且补丁前后相同。这是独立hybrid状态布局问题，原因仅为作者猜测关联另一修复，不能说本补丁解决。

原问题也在跨两节点、各8×B300观察到，但本次修复验证是单节点H200/TCP；没有跨节点RDMA结果。作者CPU测试比较为stock31失败/193通过、PR17失败/207通过，剩余17个共同失败涉及可选依赖；不是“完整测试全绿”。GPU压测中请求都由KV router pin，未路由round-robin仅有单测。此Mac未执行外部代码或GPU实验，无可用关键原图。

### 适用性与局限

直接验证是GLM-5.3-Flash的上述DP布局；DeepSeek/Kimi若走同一vLLM MooncakeConnector与Dynamo协议也有机制相关性，但模型、混合state、TP不对称、MTP均需独立测试。与 [[agent/research/inference/调度与系统/PD投机解码的seed缺失与跨rank执行一致性|缺draft seed的rank执行一致性]] 不同，本项先保证“D找到的P是谁”；找到engine之后仍要满足KV/state与投机执行契约。

round-robin明确了身份，但也改变原先engine内部调度自由度，可能影响KV命中和负载均衡。没有rank的请求需观察实际尾延迟。bootstrap地址的可达性是另一独立问题，正确ID不能弥补错误地址。弹性缩容可参考 [[agent/research/inference/调度与系统/PD缩容时的域约束与请求迁移|PD缩容与迁移]] 的在飞请求约束。

### 待验证

- 真实多worker、非零全局rank起点、external/hybrid/internal LB及MultiConnector逐一做端到端交接，核生成local rank、协议global rank与bootstrap ID三者一致。
- 未路由/越界请求的round-robin做真实GPU压测，并修正日志语义；保持有KV affinity的正常请求原路由。
- 缩容与交接并发时冻结每请求身份快照，验证已选rank和后续协议构建不受可变配置影响。
- 分开测TCP/RDMA、同TP/异TP、MoE/混合线性state、MTP开关；不要把lookup修复当state正确性或带宽优化。

### 可追溯证据
- [code_verified] 实际local rank用于generate，global rank给protocol；未指定或越界时pin RR，成功扩缩容后刷新dp_range。：[证据](https://github.com/ai-dynamo/dynamo/blob/1c2f23d768e7c58e7e8ac27dd35e3b7df387c997/components/src/dynamo/vllm/handlers.py)，锚点：_prefill_dp_rank 4253-4272; generate 4352-4369; scale success 1514-1516
- [code_verified] Mooncake DP>1要求rank并拼后缀，缺失时失败；其他connector保持原路径，wrapper选择child config。：[证据](https://github.com/ai-dynamo/dynamo/blob/1c2f23d768e7c58e7e8ac27dd35e3b7df387c997/components/src/dynamo/vllm/kv_connector_protocols.py)，锚点：per-request protocol; Mooncake needs_dp_rank and decode params 106-145; MultiConnector resolution
- [code_verified] vLLM实际用global dp_rank给engine_id加后缀，支持根因解释。：[证据](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py)，锚点：run_engine_core lines 1661-1666, v0.34.0 resolved commit
- [code_verified] 返回delay_free_blocks,None，不提供真实engine ID给Dynamo直接透传。：[证据](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py)，锚点：request_finished line 1356
- [author_reported] 作者单节点8H200/GLM/FP8KV/MTPoff测试从全失败变900/900；跨节点RDMA未验证，17个共同CPU测试失败仍存在。：[证据](https://github.com/ai-dynamo/dynamo/pull/19470)，锚点：Validation; GLM-5.3-Flash H200/TCP DP4; unit-test differential

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-10cb356f689b14ca50:end -->
