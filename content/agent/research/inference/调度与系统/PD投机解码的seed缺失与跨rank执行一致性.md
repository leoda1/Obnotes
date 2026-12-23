# PD投机解码的seed缺失与跨rank执行一致性

<!-- fetch-tech:evidence-21f2c01bebf7823ca3:begin -->
## 2026-11-24 · [Fix] speculative: Prevent draft deadlock under DP attention when the DSA seed is missing

来源：[原文](https://github.com/sgl-project/sglang/pull/41269) | 原始日期：2026-09-25T19:31:49Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-24|2026-11-24]]

### 问题与结论

SGLang #41269 修复了 target-only prefill 与 DSA 投机解码结合时的一条分布式死锁路径：新请求到 D 时没有 draft 的稀疏 attention seed，有请求的 attention-DP rank 单独切换到 eager draft，其他 rank 仍走 draft CUDA Graph，随后 MoE collective 的调用阶段不能匹配。

PR 已合并，原始创建日期 2026-09-25，本次补读其完整单文件 diff 和固定 head `00496b05f02cef46fbca4cf419d80bb530131659` 的调用上下文。修复只是让 DP attention 下不因“缺 seed”而取消已有的 Graph 资格；没有强制所有 batch 进入 Graph，也没有修好 Graph 关闭或超过 capture 尺寸时的 eager DP 路径。

### 技术实现

`EAGLEWorkerV2.draft()` 先调用 `prepare_for_draft()`，其中 `eagle_worker_common.py` 591-594 行通过 `cuda_graph_runner.can_run_graph(forward_batch)` 计算资格。旧逻辑在四个条件同时满足时把资格改成 False：原本能走 Graph、不是 idle、启用 draft-extend DSA seed、当前 seed 为 None。该判定依赖 rank 本地请求状态，而 draft 的 MoE collective 跨 attention-DP ranks，局部回退就可能破坏一致的 collective 顺序。

新增的唯一条件是 `and not get_parallel().enable_dp_attention`（`eagle_worker_v2.py` 724-733 行）。因此有 DP attention 时保留上游资格；没有 DP attention 时保留原 eager fallback。这里不能换成“只要需要 MLP sync 就禁用 fallback”：MoE all-to-all 场景也可能需要同步，而没有 DP attention 的 ranks 看到相同 batch，本地判定本来就一致。

Graph 能继续跑的前提是现有静态 seed buffer 支持缺省值。`eagle_draft_cuda_graph_runner.py` 748-753 行把有效 seed 拷入 `buffers.dsa_seed_topk[:raw_bs]`；若没有 seed，就把这些真实请求行清零，避免沿用上一轮 seed。Graph capture 使用静态 buffer，replay 后暂态 spec seed 清理，不应把零值 seed 描述为从 P 传过来的索引。

target verify 后，`draft_extend_for_decode` 的 1340-1349 行从 draft indexer 捕获结果中按每个请求最后一个接受位置 `select_index` 取行，fancy indexing 生成独立 tensor，作为下一轮真实 seed。`EagleDraftInput.merge_batch` 的普通合并分支在有 seed 的 batch 混入无 seed 请求时丢弃整个 batch seed；因此代价可能波及该 rank 的已有请求。future-index 合并分支有单独的可用性合取逻辑，不能把普通分支的描述概括到所有 speculative 状态路径。

作者报告首轮零 seed draft 被 target 拒绝、只保留 bonus token。代码核实的是零填充和后续 seed 恢复，不能据此证明“所有输入的零 seed 必然全部拒绝”。输出正确性的保障应来自 target verification 的契约及相应验证，而不是把零索引当成一个数学上必然无效的输入。

### 调用逻辑

```text
target-only P 完成 prefill → Mooncake 将请求/KV 交给 D
  └─ 新请求没有 draft-extend 的 DSA top-k seed
       └─ EAGLEWorkerV2.draft()
            ├─ prepare_for_draft()
            │    └─ cuda_graph_runner.can_run_graph()：先判定 capture 资格
            ├─ 缺 seed + 非 idle + seed 模式
            │    ├─ 无 DP attention → 保留原来的 eager fallback
            │    └─ 有 DP attention → 不因本地缺 seed 取消 Graph 资格
            ├─ 仍符合 Graph 资格 → cuda_graph_runner.execute()
            │    ├─ 拷贝真实输入/seed；seed 不存在则真实行 zero_()
            │    └─ replay draft Graph → 跨 rank MoE collectives
            └─ build_eagle_verify_input() → 后续 target verify
                 └─ draft_extend_for_decode()
                      └─ 按 select_index 取最后接受位置的 indexer 行
                           └─ 独立新 tensor 成为下一轮 seed

未修复的分支
  └─ Graph 未启用 / batch 超过 capture 范围
       └─ 上游资格本来就是 False → 仍走 eager draft
```

旧死锁的等待关系是“忙 rank 在 eager draft MoE，其他 ranks 已转入不匹配的 Graph/target-verify 阶段”；PR 作者的栈里 host 线程卡在等待 NCCL kernel 的 CUDA module load。这里不把表面 `cuModuleLoadData` 卡顿解释成编译性能问题。

### 证据与实验

固定 head 的 `eagle_worker_v2.py` 711-780、1340-1349 行，`eagle_worker_common.py` 568-594 行，`eagle_draft_cuda_graph_runner.py` 的静态 buffer/capture/replay 和 `eagle_info.py` 的 `merge_batch` 已检查。完整 diff 只新增条件与说明注释，没有新增回归测试文件。

作者报告的部署为 GLM-5.3-Flash，NVIDIA ModelOpt NVFP4 权重，D 侧 4×H20，TP4、attention DP4，max-running-requests 128、额外 decode slots 8；NEXTN steps=3/topk=1/draft tokens=4，FP8 KV，开启 CUDA Graph。P 是独立 target-only server，传输使用 Mooncake，约 140K 输入、1000 输出。没有给出足以复原全部网络拓扑和 P 侧硬件的配置。

修复前 PD warmup 挂住，健康检查停在 503；修复后作者报告 20/20 短 known-answer greedy 请求通过，C8 闭环的 96+296+32 请求均完成，真实平均接受长度为 3.24-3.32，接近 TP-only 的 3.26-3.31。这些是外部报告，不是本 Mac 的 GPU 测试，也不是完整模型精度基准。

PR 的开环 1.2/1.6/2.0/2.4/2.8 req/s 对应 TPOT p50 12.7/16.0/21.0/27.2/31.7 ms，使用了本地模拟 patch 强制每位置接受率 0.766/0.527/0.347。它可以支持作者的压力下无挂起观察，不能当成自然接受率下的真实端到端吞吐改善，更不能与闭环真实接受长度混用。

### 适用性与局限

直接相关的是 GLM DSA + target-only P + DP attention + EAGLE/NEXTN seed 模式且 decode 可用 Graph 的组合。DeepSeek/Kimi 只有采用同样 seed 与 collective 路径才可能受益，不能由模型名字推出兼容；视频 H3 不属于这个自回归 speculative draft 协议。

作者明确列出 eager DP 尚有 MAX_LEN padding 后 metadata 尺寸问题、SUM_LEN 下 FlashMLA splits 不匹配，以及 idle hybrid-SSM rank 的零行 TARGET_VERIFY 问题。因此这个补丁不能作为“DP speculation 全面支持”的依据。目标请求继续到来时，整批 seed 失效造成的额外 draft 损耗也需要计量。

与 [[agent/research/inference/模型结构/DSA跨层索引复用与MLI重叠调度|DSA 索引复用]] 的区别是：此处处理跨请求/阶段的 draft seed 生命周期和跨 rank 一致性；与 [[agent/research/inference/调度与系统/MoE通信缓冲区的SP容量与Graph分桶|MoE Graph 分桶]] 的共同点，是 Graph 资格、padding 与 collective 顺序必须作为一组约束来验证。

### 待验证

- 为至少两个 attention-DP ranks 构造“一个忙 rank 接新请求、其他 idle”的最小回归，记录每轮 draft/verify collective 序列与超时位置。
- 同时覆盖新请求混入已有 batch、seed 全有/全无、Graph 分桶边界及 capture 上限；确认 patch 只取消预期 fallback。
- 使用自然接受率测定长上下文开环 SLO、首轮损耗和持续 admission 下接受长度，不采用强制接受率替代 serving 结果。
- eager DP 修复需独立跟踪并验证 metadata、FlashMLA splits 和 hybrid-SSM 零行路径；不要通过扩大此条件掩盖问题。
- 本项没有可用的原始关键图；保留代码调用图，不生成示意性能图冒充测量。

### 可追溯证据
- [code_verified] 仅在缺seed fallback条件加入非DP attention限制；verify后extend选取最后接受位置的索引seed。：[证据](https://github.com/sgl-project/sglang/blob/00496b05f02cef46fbca4cf419d80bb530131659/python/sglang/srt/speculative/eagle_worker_v2.py)，锚点：draft 711-780; draft_extend_for_decode 1340-1349
- [code_verified] Graph replay对缺seed的真实请求行zero_，不沿用旧seed。：[证据](https://github.com/sgl-project/sglang/blob/00496b05f02cef46fbca4cf419d80bb530131659/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py)，锚点：static seed buffer, replay lines 748-753
- [code_verified] Graph资格先由runner.can_run_graph计算，补丁并不强制不合格batch进入Graph。：[证据](https://github.com/sgl-project/sglang/blob/00496b05f02cef46fbca4cf419d80bb530131659/python/sglang/srt/speculative/eagle_worker_common.py)，锚点：prepare_for_draft lines 568-594
- [code_verified] 普通合并分支混入无seed请求可使整个batch失去seed；future-index分支另有可用性合取。：[证据](https://github.com/sgl-project/sglang/blob/00496b05f02cef46fbca4cf419d80bb530131659/python/sglang/srt/speculative/eagle_info.py)，锚点：EagleDraftInput.merge_batch
- [author_reported] GLM-5.3-Flash NVFP4/4×H20 TP4 DP4/Mooncake/FP8KV/Graph下有作者准确性和无挂起报告；开环速度使用模拟接受率，eager DP仍有未覆盖错误。：[证据](https://github.com/sgl-project/sglang/pull/41269)，锚点：Accuracy Tests; Speed Tests and Profiling; Not covered

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-21f2c01bebf7823ca3:end -->
