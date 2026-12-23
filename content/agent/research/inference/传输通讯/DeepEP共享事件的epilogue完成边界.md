# DeepEP共享事件的epilogue完成边界

<!-- fetch-tech:evidence-5b7fbfc7c5ce524625:begin -->
## 2026-11-29 · Fix shared event completion after deferred epilogues

来源：[原文](https://github.com/deepseek-ai/DeepEP/pull/806) | 原始日期：2026-10-28T07:34:04Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-29|2026-11-29]]

### 问题与结论

DeepEP #806 是未读队列补读，原始日期 2026-10-28，今天仍为 open。固定 head `751b8fa42e9d451a3fee4dd4c579d33e41226574`、base `091d508330867de3e77c00c2c1afda14bb6e1219`。已读完整三文件 diff、event wrapper、BucketSession copyback、原生 bucket all-gather 及 EP dispatch/combine 的固定版本调用位置。

问题是 **producer 完成不等于 deferred epilogue 完成**。第一次 `EventOverlap.wait()` 把 hook 的 barrier、排序或 copyback 入队后清除 hook，但旧 CUDA event 仍只标记早期 producer。第二个 consumer stream 等同一个 event 时，可能在第一条 stream 的 epilogue 完成前读结果。

补丁在 hook 成功返回后，把共享 event 的完成点推进到当前 stream，再清 hook。它恢复后续消费者的依赖关系，不增加传输带宽，也不自动覆盖在 hook 外另一个 stream 提交且未 join 的工作。这里的 wait 是 CUDA stream 等待，不是 CPU 阻塞至全部 GPU 工作完成。

### 技术实现

#### 一个 handle 对应两个先后不同的完成边界

`csrc/buffers/bucket.hpp::stream_control_epilogue` 先在 comm stream 记录 `EventHandle`。CUDA Graph 捕获或 `EP_AVOID_RECORD_STREAM` 开启时，handle 还持有 tensor 引用，避免原有 producer 的存储提前回收。

Bucket all-gather 的 C++ 返回值是 event 与 epilogue。跨 RDMA domain 时，epilogue 在**等待者当前 stream**执行 `comm::barrier`；纯 RDMA 与 hybrid 的 flush 参数不同，hybrid 在此之前依赖 tail signals 确认 put。Python `BucketSession._wrap_handle` 再包一层 hook，先调用原 epilogue，然后对真正需要外部目的 buffer 的结果执行 `torch._foreach_copy_`。因此外部输出可能晚于最初 event 很多，不能只以通信提交完成判断它可读。

EP 路径也使用同一个 wrapper：`dispatch` 的 deferred hook 调 `finalize_dispatch(deferred_epilogue(), False)`；确定性排序可作为 hook 执行。`combine` 的 deferred epilogue 同样挂到 `EventOverlap`。补丁修的是这个公共完成边界，而非只修某个 collective。

#### 重录共享对象，而非更换每个 handle 的引用

Python 顺序变为：`self.event.current_stream_wait()` → 调 hook → `self.event.record_current_stream()` → 清 `hook_after_wait`。无 hook 路径不新增 record。首次 wait 仍返回 hook 的结果，后续 wait 返回 `None`，不能再次依赖首次返回值。

C++ `EventHandle` 持 `shared_ptr<torch::Event>`，默认复制共享其 event。相同 device 直接 `event->record(stream)`；若首次 consumer 位于另一个 device，先在该 device 创建并记录新 event，再把新 event move 到 `*event`。共享对象地址不变，复制的 handle 能观察推进后的完成点；若仅给当前 handle 换一个 shared_ptr，其他副本仍会指向旧完成点。

hook 抛异常时不会走到 record 或清除，允许之后重试。但这不等于任意失败 hook 都可安全重试：若 hook 已提交部分有副作用工作才失败，调用方仍需保证重试幂等；event record 自身失败后的重复执行也没有被该补丁变成事务。

`release_handle=True` 在本次等待逻辑之后清 Python 的 event 引用，后续同 wrapper 的 wait 会被断言拒绝；其他 C++ alias 的所有权另论。不要把“提前释放 handle”当成多消费者同步方案。`with handle:` 在 `__exit__` 才 wait，进入上下文并不会提前完成依赖。

### 调用逻辑

```text
Bucket/EP producer（comm stream）
  ├─ 等输入 compute stream → 提交通信或 producer kernel
  └─ stream_control_epilogue() → 记录共享 event E（早期完成点）
第一条 consumer stream A 调 EventOverlap.wait()
  └─ current_stream_wait()
       ├─ A 等 E 的 producer 完成点
       ├─ hook_after_wait()
       │    ├─ 原 epilogue：barrier / deferred EP / deterministic sort
       │    └─ BucketSession._wrap_handle：必要时 foreach copyback
       ├─ record_current_stream() → E 现在记录在 A 的 epilogue 之后
       └─ 清 hook，返回第一次结果
第二条 consumer stream B 调 wait()（host 调用发生在上述 record 后）
  └─ B 等共享 E 的新完成点 → 后续读结果受 epilogue 依赖保护
CUDA Graph replay
  └─ 重放 capture 中记录的 stream/event 依赖；不重新执行 Python hook
```

### 证据与实验

固定 head 的关键位置：`csrc/utils/event.hpp:14–47` 为 shared event、复制构造和跨设备重录；`deep_ep/utils/event.py:39–108` 为 hook/record/release/上下文顺序；`deep_ep/buffers/bucket.py:81–98` 为 session copyback；`csrc/buffers/bucket.hpp:406–423` 为 all-gather event 及 barrier；`deep_ep/buffers/ep.py:765–789,872–879` 为 deferred EP 包装。

新增 `tests/buffer/test_event.py` 为独立 GPU scenario：三种 wait 入口、1024 元素延时写入后第二 stream 读、hook 失败重试与释放、跨 device 的 CPU-only hook，以及双 stream Graph 三次 replay。跨 device 测试不包含复杂跨 GPU epilogue；文件内也没有构造复制 C++ handle 的测试，该部分来自作者另外报告的 native scenario。

作者报告使用两张 NVLink H200、CUDA 13.1.115、GCC 13.3、DeepJIT `cba802df`、NCCL 2.32.3，PyTorch `2.12.0.dev20260408+cu128` 配合官方 CUDA 13.1 compatibility driver。正文的 native extension 对照点是 main `f6aa38fe` 与 candidate `e0c1f5a`；**并未提供与今天 head `751b8fa4` 一一对应的全量复跑记录**，不能将历史验证直接标为当前 head CI 通过。

报告中的代表性正确性结果：

- 真实 `BucketSession._wrap_handle` copyback，8 次、每次4096元素：main 共28,672个 stale 元素，candidate 为0。
- 两 rank 原生 NVLink all-gather/all-reduce/reduce-scatter 各4轮，含第二 stream 读与实际 `sm_90a` JIT kernel。
- 公共 EPBuffer 的 BF16 expanded dispatch/combine：33 tokens、hidden512、4 experts、top-k2、alignment8，每 rank4轮；deferred-combine 对照中 main 第二轮每 rank16,896元素错误，candidate4轮通过，期望结果由输入及两个0.5路由权重独立计算。

这些不是全模型精度或吞吐实验。公共 BucketBuffer 构造在该主机的固定 `mlx5_0` 带宽查询失败，实际 NIC 名为 `mlx5_bond_0` 等，因此 bucket 测试绕到 native 构造、提供现有探测函数的带宽并关闭 GIN/IB；公共 EPBuffer 测试未改构造路径。RDMA、跨节点 GIN、FP8、全形状矩阵与性能比较仍未做。本 Mac 未执行外部代码。PR 没有适合下载的关键图，采用上述调用逻辑图。

### 适用性与局限

DeepSeek/Kimi/GLM 如果使用这一代 DeepEP deferred EP 或 bucket session，可把它作为多 stream 正确性检查；当前没有三个模型的端到端验证。它关系到 P、D 各自内部的 EP/collective，不等于 P→D KV 的传输完成协议。

本次固定代码仍未添加 host 并发锁，多 host thread 同时首次 wait、两个 Python wrapper 各自带 hook 的复制方式、hook 向未 join 的额外 stream 发工作，都不能由“共享 event”自动保证正确。测试覆盖的是 host 依次提交 wait、GPU stream 异步执行。需要数据的 consumer 必须在 event 推进后再提交其 wait。

与 [[agent/research/inference/传输通讯/DeepEP分组拓扑的带宽探测与all-gather规划|DeepEP 拓扑与 all-gather]] 中记录的多 stream 未验证点衔接；本文补充共享完成点修复，旧主题的拓扑探测结论仍保留。另可对照 [[agent/research/inference/kernel计算/MegaMoE的Graph重放代际与combine完成语义|MegaMoE Graph 代际]]：一个是 event 覆盖范围，一个是设备 readiness 的代际，不能互相替代。

### 待验证

- 在当前 head 重跑公共构造、两 consumer、alias、Graph replay 与真实 deferred dispatch/combine，核对基线和候选二进制版本。
- 覆盖 RDMA/GIN、多 QP、FP8 以及跨 device GPU hook，逐项区分通信到达、flush、排序和 copyback 完成。
- 测新 record 的 host/device 开销及无 hook 对照，不根据正确性通过宣称性能提升。
- 检查应用是否在首次 epilogue 完成依赖建立前把 handle 交给另一个 host thread，或在所有消费者入队前释放 retained tensors。

### 可追溯证据
- [code_verified] 先wait producer，再hook，再record共享event，成功后清hook；上下文在退出时wait。：[证据](https://github.com/deepseek-ai/DeepEP/blob/751b8fa42e9d451a3fee4dd4c579d33e41226574/deep_ep/utils/event.py#L39-L108)，锚点：current_stream_wait, wait, __exit__
- [code_verified] 同设备重录，跨设备先记录新event再move到共享对象，保留复制handle可见的完成点。：[证据](https://github.com/deepseek-ai/DeepEP/blob/751b8fa42e9d451a3fee4dd4c579d33e41226574/csrc/utils/event.hpp#L14-L47)，锚点：EventHandle::record_current_stream and shared_ptr event
- [code_verified] session hook在原epilogue后做foreach copyback，早期producer event不能单独覆盖该工作。：[证据](https://github.com/deepseek-ai/DeepEP/blob/751b8fa42e9d451a3fee4dd4c579d33e41226574/deep_ep/buffers/bucket.py#L81-L98)，锚点：BucketSession._wrap_handle; csrc/buffers/bucket.hpp:406–423
- [code_verified] 新增wait入口、重试/释放、跨device CPU hook及两stream Graph测试；不等于完整RDMA矩阵。：[证据](https://github.com/deepseek-ai/DeepEP/blob/751b8fa42e9d451a3fee4dd4c579d33e41226574/tests/buffer/test_event.py)，锚点：run_scenarios
- [author_reported] 作者H200验证stale读修复，但公共Bucket构造被NIC名阻塞，使用native构造；未提供当前head完整复跑和RDMA/FP8/性能数据。：[证据](https://github.com/deepseek-ai/DeepEP/pull/806)，锚点：Verification; reported f6aa38fe/e0c1f5a versus inspected 751b8fa4

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-5b7fbfc7c5ce524625:end -->
