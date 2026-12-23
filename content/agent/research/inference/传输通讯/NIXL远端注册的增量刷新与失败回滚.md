# NIXL远端注册的增量刷新与失败回滚

<!-- fetch-tech:evidence-9f4a65f80d3536b1d1:begin -->
## 2026-11-28 · Core: Preserve remote registrations after a rejected metadata refresh

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2764) | 原始日期：2026-11-25T17:07:48Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-28|2026-11-28]]

### 问题与结论

NIXL #2764 于 2026-11-25 创建，仍为 open。已读五文件完整 diff、固定 head `8e81003d546dc93edb0ec608a6cd6edbd8f7f4e0` 的 agent、memory section、descriptor 容器和相关 UCX 测试。核心变化是 **拒绝一次坏的远端内存元数据刷新时，保留旧注册对象及基于它准备好的请求**，同时撤销本次已导入的有效前缀。

旧路径可能因后续 descriptor 重叠或损坏而失效整个 peer，使与错误项无关的已注册 buffer 请求也失效。新路径先在临时 section 中加载新增 key，全部内存段成功后再增量合入。事务边界仅限本次 memory-section 更新；connection info 先处理，不随内存导入失败统一回滚。它改善 PD 连接复用和错误隔离，不提供带宽加速，也不能让 exporter 已 deregister 的物理内存继续有效。

### 技术实现

#### 保留 registration generation

`nixlAgentData::loadRemoteSections` 记录 `first_load`。首次导入创建 section，内存段导入失败仍调用 `invalidateRemoteMDLocked` 清理；已有 section 刷新失败则返回错误而保留原 shared object。`postXferReq` 检查请求所引用注册对象的弱引用是否过期，所以“保留同一对象”与仅重新创建同内容对象不同：后者仍可能让已准备的请求失去原 generation。

`loadRemoteMD` 持 agent lock，先解析并加载 connection info，再到 `MemSection`。已有同 backend 的不同 connection blob 会被拒绝；新 backend 的连接信息可能已经被接受。这里不承诺整个 blob 原子性，也没有新解决所有在 MemSection 之前发生的首次导入错误。

#### 临时所有权使坏前缀可回滚

`nixlRemoteSection::loadRemoteData` 创建局部 `added(agentName)`，每个受支持 backend 的新 descriptor 通过 `added.addDescList(..., registered)` 导入。校验同时查询原 section 和本次已暂存的 descriptor：

- 地址、长度、设备等描述符精确相同且 `metaBlob` 相同：幂等跳过，不再调用 backend `loadRemoteMD`。
- 同 descriptor 但 blob 改变，或与旧/新区间重叠：拒绝，不隐式替换旧 key。
- 新且不重叠：backend 解包远端 key，由临时容器接管。

全部成功后，空旧 section 直接 swap；已有 section 则对每个 `(memory type, backend)` 合并 `addDescs(std::move(descs))`。继续检查 `src/infra/nixl_descriptors.cpp:427–451` 可见 descriptor vector 按值移动后批量合并，原临时列表不再持有已接收的元素。失败提前返回时，`added` 析构仅对自己的 key 调 `unloadMD`，不会卸载旧 section。空段仍按现有实现拒绝，尚不表示删除请求；这是增量并集语义，不是以最新 blob 完整覆盖旧表。

#### 替换必须显式失效

若确实要以不同 key 替换重叠范围，调用方必须先结束相关在途传输，再显式 `invalidateRemoteMD`，导入新元数据并重建请求 handle。该失效路径擦除 section、断开 backend；因此不能在旧 READ/WRITE 仍在飞行时随意调用。保留 consumer 的注册表不等于延长 exporter 实际 MR 生命周期，owner 必须继续保持内存和注册。

### 调用逻辑

```text
loadRemoteMD(blob)（agent lock）
  ├─ 反序列化 Agent / Conns
  ├─ loadConnInfo() ← 已接受的连接变更不由后续 memory rollback 撤销
  └─ loadRemoteSections()
       ├─ 记录 first_load；已有 peer 复用原 shared section
       └─ nixlRemoteSection::loadRemoteData()
            └─ 临时 added.addDescList(new, backend, existing)
                 ├─ 相同 descriptor + blob → 幂等跳过
                 ├─ 重叠 / blob 改变 / 后端导入错误 → 返回失败
                 │    ├─ added 析构 → unload 本次新 key
                 │    └─ 仅 first_load 才 invalidate 整个 peer
                 └─ 全部成功 → swap 或移动并集合入原 section
已准备的请求 postXferReq()
  └─ 校验旧注册弱引用仍有效 → 按原流程提交传输
       └─ 消费者仍需正常等待 transfer completion；刷新成功不等于数据到达
```

### 证据与实验

固定 head 中 `src/core/nixl_agent.cpp:1922–1994` 显示先连接后内存的顺序，`2036–2115` 为失效及首次加载判断，`1351–1359` 为请求注册引用检查；`src/infra/nixl_memory_section.cpp:510–598` 为幂等/重叠校验、暂存与合并，`648–655` 为卸载所有权。

测试 `ReadAfterFullAndPartialRefresh` 覆盖先 partial、再 full 增补第二 buffer、再重放旧 partial，两个已准备 READ 均检查内容；`LoadRemoteAfterSectionError` 覆盖首次失败清理与已有 peer 坏刷新之后旧 READ 仍可用；`RejectOverlappingRemoteDescriptor` 覆盖先有效新前缀再遇重叠时，新前缀不残留、旧表保留，以及显式失效后替换。最后一例在 owner 侧先注销旧内存，因而保留旧表的断言只是元数据状态检查，不能拿它证明注销后旧 RDMA 访问仍安全。

作者报告 249 个 core 与 11 个 metadata-exchange 测试通过，4 项因 etcd/local-only backend 缺失跳过。本机仅核代码，没有运行 UCX/NVIDIA 测试。正文微基准用两次独立 GB200 allocation、host memory、每组四对 base/patch；单项重复导入从 277→303 ns 与 284→260 ns，方向相反，不应抽出其中一次宣称加速。

服务验证是 vLLM 0.24.0 / SGLang `1408d9740` 的 eager gpt-oss-20b；小 Qwen 只是作者控制组，本笔记不作为研究目标。单节点并发 1，跨节点另有并发 1/4/16；UCX 日志确认 mlx5 RC，vLLM D 发 READ、SGLang P 发 WRITE。跨节点六次 allocation 共检查 2,880 个 warm 请求、24 个首请求及 516 个 warmup，含结果摘要和客户端重叠检查。

这些仍不足以给生产无回退界限：vLLM TP1→TP2 在 C4 的初始 warm median +16.8%/+3.5%，换节点和顺序后变 +1.3%/−1.8%；SGLang 1P/2D 的尾部对比甚至出现单对 +264.2%。每次重启 vLLM 32、SGLang 48 个 warm 请求，p95 样本有限且含队列时间。prompt/output 长度、完整精度与训练无关参数没有充分披露，不作推断。没有可用机制原图，以调用图保留执行关系。

### 适用性与局限

适合把 DeepSeek/Kimi/GLM PD 的“远端注册失效”和“某次增量导入被拒”分开处理：一个坏 blob 不应连带打断仍有效 buffer 的请求。但目标模型未做直接验证，graph mode、重启身份重用和高并发长请求还需检查。

与 [[agent/research/inference/传输通讯/KV传输的可选通知与handle复用|通知与 handle 复用]] 相邻，这里维护 handle 引用的注册 generation；通知/数据完成语义并未改变。[[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|描述符批量与完成轮询]] 讨论提交成本，本项也不减少 KV payload 字节。

### 待验证

- 在目标模型 P/D 引擎模拟重复 partial/full、坏后缀、peer 重启、同地址不同 rkey 和超时取消，确认注册 epoch、请求 handle 和实际 MR 生命周期一致。
- 注入 backend 导入失败和新连接已接受/内存段失败的组合，量化残留连接并验证错误恢复；不要把 memory staging 误称全 agent 事务。
- 显式替换前等待所有在途请求完成，检查新旧请求隔离，增加高并发 graph/eager 对照。
- 对固定长度、精度、并行拓扑与流量分布做多轮服务测试，报告失败率和 p95/p99；当前纳秒级 metadata 波动不足以推出 TTFT 收益。

### 可追溯证据
- [code_verified] 临时section拥有新key；重复同blob幂等、重叠拒绝，成功增量合入，失败仅卸载临时key。：[证据](https://github.com/ai-dynamo/nixl/blob/8e81003d546dc93edb0ec608a6cd6edbd8f7f4e0/src/infra/nixl_memory_section.cpp#L510-L655)，锚点：addDescList, loadRemoteData, ~nixlRemoteSection
- [code_verified] 先处理连接再处理内存；内存失败只对first_load清理整个peer，已有shared section保留。：[证据](https://github.com/ai-dynamo/nixl/blob/8e81003d546dc93edb0ec608a6cd6edbd8f7f4e0/src/core/nixl_agent.cpp#L1922-L2115)，锚点：loadRemoteMD, loadConnInfo, loadRemoteSections, invalidateRemoteMDLocked
- [code_verified] descriptor vector移动并集合入，暂存section不再持有已接收元素。：[证据](https://github.com/ai-dynamo/nixl/blob/8e81003d546dc93edb0ec608a6cd6edbd8f7f4e0/src/infra/nixl_descriptors.cpp#L427-L451)，锚点：nixlSecDescList::addDescs
- [code_verified] 测试覆盖旧READ跨坏刷新保持可用和坏后缀回滚；overlap测试中的旧表保留不证明owner注销后RDMA仍安全。：[证据](https://github.com/ai-dynamo/nixl/blob/8e81003d546dc93edb0ec608a6cd6edbd8f7f4e0/test/gtest/metadata_exchange.cpp)，锚点：ReadAfterFullAndPartialRefresh, LoadRemoteAfterSectionError, RejectOverlappingRemoteDescriptor
- [author_reported] 作者GB200/UCX微基准与eager PD服务对照仍有尾延迟和重复间波动，未验证目标模型，也不构成生产无回退界限。：[证据](https://github.com/ai-dynamo/nixl/pull/2764)，锚点：Performance validation, Multi-node gpt-oss-20b; head 8e81003d

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-9f4a65f80d3536b1d1:end -->
