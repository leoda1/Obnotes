# KV传输描述符批量与完成轮询

<!-- fetch-tech:evidence-2861291513a6c3f230:begin -->
## 2026-10-30 · mooncake: size batches to the descriptor count and use MOONCAKE as the plugin name

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2497) | 原始日期：2026-10-23T19:10:07Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-10-30|2026-10-30]]

### 问题与结论

2026-10-30 补读未读队列。来源是 [NIXL #2497](https://github.com/ai-dynamo/nixl/pull/2497)，创建于 2026-10-23，固定 head `fa31efeea1251f1076cbc60c71f85b5337243b8e`，base `a9f1f7a76f46f0ee78ec7448936d48ca52073fe3`。使用 10 月 28 日保存的完整 16 文件 diff 和 PR 实验报告；该快照为 open，今天的合入状态未能刷新。

大 KV 请求可能包含许多不连续的页、层和状态组件。NIXL Mooncake 插件已经用动态数组构造传输请求，却一直按 1024 个请求申请 Transfer Engine batch，导致超过 1024 个 descriptor 的单次 post 在提交时失败。修复让 batch 容量等于这次 post 的 descriptor 数。**这是传输可用性和容量修复；它没有消除逐 descriptor 查询完成状态的 CPU 开销。**

完整新增回归测试与实际修改已读；现有 `checkXfer` 的完整实现及 TE 内部提交/轮询链路本轮未取得。下文将 diff 能证明的行为和作者报告分开，不把未读的 #2499/#4910 当作已经核实的实现。

### 技术实现

#### batch 容量与 descriptor 列表分开管理

在 `src/plugins/mooncake/mooncake_backend.cpp` 的 `nixlMooncakeEngine::postXfer`（固定 head 约 L260 起）中，先检查 local/remote descriptor 数相同，再令 `request_count = local.descCount()`。当 handle 的 `batch_id == INVALID_BATCH` 时，调用 `allocateBatchID(engine_, request_count)`；分配失败返回 `NIXL_ERR_BACKEND`。成功后保留 batch ID 并把已记请求数置零，然后构建同样大小的 `std::vector<transfer_request_t>`，逐项检查长度相同。

旧代码的 vector 已是动态大小，真正遗漏的是下层 batch 的容量参数。增加上层 vector 容量、压缩 payload 或更换网络不会自动修复这个边界。descriptor 数也不等于 token 数或 MR 数：同一 MR 内可以有大量独立片段。减少分片可降低 CPU 开销，但是否能合并必须由真实地址连续性和层布局决定。

作者说明：成功完成后的 `checkXfer` 会释放 batch，因此已完成 handle 可以重新 post，并按新 descriptor 数重新分配；失败 submit 或失败 check 后 batch 仍存活，不能把对失败 handle 的再次 post 当作受支持的恢复协议。这段释放逻辑未出现在本次 backend diff 中，当前证据等级是作者报告。

#### 新回归测试检查的契约

完整新增 `test/gtest/plugins/mooncake/mooncake_batch_test.cpp`（158 行）读写两个 DRAM buffer，stride=32 B、有效长度=16 B，序列为 `1, 1023, 1024, 1025, 1, 2048, 1025`。间隔区域和尾部 guard 保持 `0xff`，有效区每轮改变内容；这能发现越界、少搬、旧数据和错误合并。READ/WRITE 与通知开关组合成 4 个参数化 case。

测试只在首次调用 `prepXfer`，后续复用同一 handle；每轮 `postXfer` 后循环 `checkXfer`，最多等待 10 秒，完成后再次 check 必须仍为成功。通知打开时还检查发送方和每轮不同的 tag。它覆盖正常完成后的增长/缩小及复用，**不覆盖失败后的恢复、空 descriptor、跨主机宕机和并发操作同一 handle**。

Meson 测试默认 `MC_FORCE_TCP=1`、`MC_DISABLE_HIP=1`、回环 IP，可作不依赖 RDMA 的容量回归。但作者指出现有 CI 脚本显式列出测试 binary，新增 binary 虽构建却尚未在该 CI 列表执行。本机只读代码，没有运行外部测试。

#### 插件身份也是部署变更

构建产物、静态选择、debug pluginlist 和调用方统一为 `MOONCAKE`，动态库改为 `libplugin_MOONCAKE.so`。原来 `createBackend("Mooncake")` 和 `--backend Mooncake` 不再找到插件。静态构建增加所需 include 路径、通过 `declare_dependency` 传递 TE 依赖，CUDA 仅在找到时链接。升级需要同时检查应用配置、插件目录与静态构建选项。

### 调用逻辑

下面前半是已读 diff/完整新增测试可核实的调用，完成状态内部只保留作者报告边界：

```text
DescriptorBoundariesAndCompletedHandleReuse（READ/WRITE × notify）
  ├─ SetUp：registerMem → loadRemoteConnInfo → loadRemoteMD
  └─ 每个 count 构造有空隙的 local/remote descriptor
       ├─ 首轮 prepXfer() → 保存 handle
       ├─ postXfer(..., handle)
       │    └─ nixlMooncakeEngine::postXfer()
       │         ├─ 校验 local/remote count
       │         ├─ INVALID_BATCH → allocateBatchID(engine_, count)
       │         └─ 构建 count 大小 request vector，校验每项长度
       │              └─ TE 提交内部：本轮未取得完整固定 SHA 上下文
       ├─ IN_PROG → 循环 checkXfer(handle) → 成功或超时
       │    └─ 成功后释放 batch：作者报告，未逐行核实实现
       ├─ 验证 payload / gaps / guards，通知开启时再 getNotifs()
       └─ 下一轮复用已完成 handle，count 可以增长
```

### 证据与实验

代码锚点：[postXfer 固定版本](https://github.com/ai-dynamo/nixl/blob/fa31efeea1251f1076cbc60c71f85b5337243b8e/src/plugins/mooncake/mooncake_backend.cpp#L260)、[完整新增测试](https://github.com/ai-dynamo/nixl/blob/fa31efeea1251f1076cbc60c71f85b5337243b8e/test/gtest/plugins/mooncake/mooncake_batch_test.cpp)、[插件构建](https://github.com/ai-dynamo/nixl/blob/fa31efeea1251f1076cbc60c71f85b5337243b8e/src/plugins/mooncake/meson.build)。三者实际 diff 已核对。

PR 作者报告 TCP 和 RDMA 参数化测试各 4/4，旧 `postXfer` 四个 case 都在 1025 失败。VRAM E2E 是 **同一 GB200 主机上两个进程，GPU0→GPU1 READ+通知，一块 RoCE HCA 的 RDMA loopback，DMA-BUF 注册，无 nvidia_peermem**。它不是跨两台机器的 PD 服务实测，也没有模型/精度/TP/输出长度等模型实验条件。

每 descriptor 32,256 B，各 case 新进程对，2 波 warmup、10 波计时；64/256 MRs 下测试 1024、1025、4096、207360 个 descriptor。旧 main 为隔离容量变化，对插件名做私有 symlink 后比较：1024 两边通过，更大三档旧版首次 post 失败，新版 payload、gap/guard、通知检查均通过。

207360 descriptors、256 MRs 的作者 P50 诊断值（2–3 次进程重启范围）：

| 后端/TE | post ms | 累积 checkXfer ms | post→DONE ms |
| --- | ---: | ---: | ---: |
| MOONCAKE / v0.3.10.post1 | 135–146 | 980–982 | 1119–1128 |
| MOONCAKE / main dd1217b6，默认 | 76–77 | 956–960 | 1217–1223 |
| 同上，MC_MAX_WR=4096，MC_RDMA_SIGNAL_INTERVAL=32 | 59–69 | 292–306 | 382–390 |
| UCX，无线程池 | 17 | 182–184 | 207 |
| UCX，4 线程 | 3.2–3.3 | 2.1–2.2 | 134 |

这些是容量修复后的性能起点，不是该 PR 的 speedup。阶段有重叠和未列出的开销，不能把几列相加或相减推断纯 RDMA 时间。作者称逐 descriptor 查询主导 MOONCAKE check 开销；后续 #2499 及其依赖 Mooncake #4910 本次未读，尚不能确认接口、版本或可发布性。PR 没有需要下载的关键技术图。

### 适用性与局限

DeepSeek/Kimi/GLM 若经 NIXL 的 Mooncake backend 迁移大量 KV 片段，这个容量上限可成为模型无关的阻塞点；是否实际达到 1025 取决于 KV layout、层数、页大小、是否合并和每批策略。它不改变 MLA/DSA/KDA 的状态兼容性，也不等于这些模型的 PD 已验证。

TENT、ROCm 未测试；作者提醒 TENT 路径可能仍有独立的 1024 限制。新插件名是明确兼容性变化。GB200 单机 RDMA loopback 数据不能直接外推多节点 tail latency，也不能替代错误恢复、跨进程退出和真实 PD admission 的测试。

与 [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|同轨 KV/PXN]] 的关系：前者改变走哪条物理路径，本条改变一次能够提交多少片段及 CPU 如何确认完成；应分别计量，不能把容量改善归因于 rail 拓扑。

### 待验证

- 网络恢复后取得固定 head 的完整 backend 和 TE C API 上下文，核实 batch 生命周期、失败后释放/重建以及提交状态。
- 检查 #2499/#4910 的实际 diff、批量状态语义与正式 release 依赖，确认是否真的把轮询调用次数从 descriptor 级降到 batch 级。
- 在目标 DeepSeek/Kimi/GLM PD 上记录每请求 descriptor/MR 分布，分别测 host post、check CPU、线上字节和 GPU 等待，覆盖 1024/1025 及请求并发。
- 检查生产插件选择是否已改名，补 CI 的实际执行入口；TENT 单独验证，不从 Classic 测试推断。

### 可追溯证据
- [code_verified] allocateBatchID容量从固定1024改为local.descCount；旧checkXfer整段未取得。：[证据](https://github.com/ai-dynamo/nixl/blob/fa31efeea1251f1076cbc60c71f85b5337243b8e/src/plugins/mooncake/mooncake_backend.cpp#L260)，锚点：postXfer实际diff；16个文件列表完整，固定head fa31efee
- [code_verified] READ/WRITE×notify边界序列检查payload、gap、guard、通知与成功完成后的handle复用；不覆盖错误恢复。：[证据](https://github.com/ai-dynamo/nixl/blob/fa31efeea1251f1076cbc60c71f85b5337243b8e/test/gtest/plugins/mooncake/mooncake_batch_test.cpp)，锚点：DescriptorBoundariesAndCompletedHandleReuse，完整新增158行
- [code_verified] 统一MOONCAKE库名、静态选择和依赖传递；旧Mooncake配置不兼容。：[证据](https://github.com/ai-dynamo/nixl/blob/fa31efeea1251f1076cbc60c71f85b5337243b8e/src/plugins/mooncake/meson.build)，锚点：plugin build/static selection/interface实际diff
- [author_reported] 同GB200主机两进程GPU0→GPU1、单HCA RDMA loopback、DMA-BUF、每desc32256B、2warmup/10measured；容量修复不等于性能改善，逐项check耗CPU。：[证据](https://github.com/ai-dynamo/nixl/pull/2497)，锚点：End-to-end validation on GB200 / Baseline；2026-10-28保存的完整报告

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-2861291513a6c3f230:end -->

<!-- fetch-tech:evidence-0e8a6cfeb75f8a8243:begin -->
## 2026-11-04 · mooncake: whole-batch status in checkXfer, deferred batch free, parallel submit

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2499) | 原始日期：2026-10-23T21:07:49Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-04|2026-11-04]]

### 问题与结论

2026-11-04 补读 10 月 23 日创建的 NIXL #2499，今天取得完整 6 文件 diff 与完整 backend。固定 head `e38fbf6917358a77aaa9831db586ca97e46e7543`，base `a2165b565e78e1eea268655c3b5550e8d35de6ed`；检查时仍为 open。它承接本主题上次的 #2497 容量修复，进一步处理大量 KV descriptor 的 **CPU 提交、完成轮询和释放临界路径**。

结论是三种成本必须分开看：支持新 TE C API 时按 batch 查询，默认关闭的线程池可拆批并行提交，完成后的释放则移到下次 post 或 release。释放没有消失，完成资源会保留更久；错误状态也不能被解释为所有 DMA 已停止。作者的 GB200 数据来自较早 head `78eff559`，没有重测今天的 review head，不能当作当前版本的复现结果。

### 技术实现

#### 状态聚合与 buffer 安全

`queryBatchStatus()`（L112-132）在 Meson 探测到 `getBatchTransferStatus` 时调用 TE 的 C 接口。成功的 pending/waiting 返回 `NIXL_IN_PROG`，成功的 completed 返回 success；聚合接口报错或返回其他终态时，再走 `queryRequestStatus()`。后者逐 descriptor 扫描，只要有 pending/waiting 就继续等待，能正常取得各task状态时，全部终止后才报告失败；timeout也属于失败。这处理了“一个task先失败、其他仍在读写”的排空问题。但逐项查询API本身报错只设置has_failed，不能从这个错误值证明DMA已停止，应用仍需遵循TE buffer所有权契约。按批查询也不等于任意TE、任意状态都严格O(1)。

作为依赖另读了 Mooncake #4910 的完整 3 文件 diff。GitHub API 确认它于 `2026-10-24T07:11:15Z` 合入，merge SHA `44094f2e01a05bde80a5a7440caa6d324aa02c12`；所读 diff head 是 `2ba7f1d57e193fb81c41a1f09f5f481807e0607a`。C wrapper 校验空 engine、空 status、INVALID_BATCH，仅在原生调用成功后填写 status。头文件明确限定：classic engine 的 **RDMA-only、未设置 MC_SLICE_TIMEOUT、in-flight** 查询可不扫描 task，字节数先为 0；观察到 completed 的那次调用还可能同步发送通知。TE 内部 counter 的完整实现未在本次逐行跟进，不把 wrapper 当作 counter 算法证据。

#### 拆批提交与一次通知

`postXfer()` 先调用 `recycleBatches()`；若旧 batch 仍在飞行，返回 `NIXL_ERR_REPOST_ACTIVE`。然后校验描述符、构造 `std::vector<transfer_request_t>`。设 descriptor 数为 N、线程数 T、最小分块为 S，则 `chunk_size = max(ceil(N/T), S)`，再计算实际 chunk 数，可能少于 T。默认 S=1024，线程数 0/1 都不启用线程池。backend 参数优先于环境变量。

每个 pool task 独立 allocate batch ID、submitTransfer。主线程会对 **全部 futures 执行 get() 后才返回**，因为 task 引用局部 request vector；因此只是 host submission 并行，并非 post 立即返回，也不是每个 descriptor 一线程。所有提交都成功后，split handle 保存一个 `pending_notif`；`checkXfer()` 要等全部 batch 成功后才 `genNotif()` 一次，任一失败不通知。未拆分时仍使用 `submitTransferWithNotify()`。

WRITE 只在编译时具备新批状态 API 时允许拆分。代码以这个能力作为新引擎的保守标志，避开旧 TCP WRITE 提前报告完成、接收方尚未应用数据的行为；旧 TE 仅拆 READ。它不是通过运行时对每条链路做 remote-visibility 探测。

#### 延迟释放与失败边界

成功 `checkXfer()` 保留 batch，`releaseReqH()` 或下一次 `postXfer()` 才真正调用 free。`dropFailedBatch()` 把非零 free 结果标为 handle failed；`BATCH_CLEANUP_DEFERRED=5` 虽已把 batch 清理所有权交给引擎，但仍不能重用该 handle。busy 的 batch 保留至 release 重试。作者明确指出老 TE 在失败 submit 后没有继续观察已发出 chunk，release 可能 busy 并泄漏；新引擎 deferred cleanup 才覆盖这类生命周期。

另一个待验证边界：split 通知在 `genNotif()` 前清掉 optional，若通知发送失败，本次返回 error，后续 poll 不会从这份 optional 自动重试。代码能证明这个顺序，但本次没有故障注入验证应用层如何处理，不能宣称通知端到端 exactly-once。

### 调用逻辑

```text
nixlMooncakeEngine::postXfer(handle)
  ├─ handle.failed → ERR_BACKEND，需 release 后重新 prep
  ├─ recycleBatches()
  │    ├─ 旧请求尚在飞行 → ERR_REPOST_ACTIVE
  │    └─ 全部终止 → releaseBatches()，清旧通知
  ├─ 构造本地 request vector，决定是否拆批
  ├─ split：SubmitPool.submit(packaged_task)
  │    └─ 各 worker：allocateBatchID → submitTransfer
  │         └─ 主线程 get 全部 future ← 保证 request vector 生命周期
  │              ├─ 失败：dropFailedBatch；保留仍在飞行的成功批
  │              └─ 成功：保存一次 pending_notif → IN_PROG
  └─ unsplit：submitTransfer[WithNotify] → IN_PROG

调用方循环 checkXfer(handle)
  └─ queryBatchStatus(each batch)
       ├─ 新 C API：getBatchTransferStatus()
       │    ├─ pending/waiting → IN_PROG
       │    ├─ completed → success
       │    └─ failed/调用错误 → queryRequestStatus() 等其余 task 排空
       └─ 旧 API：逐项 getTransferStatus()
            └─ 所有子批成功 → 清 pending_notif → genNotif() 一次
                 └─ 不在此释放任务；下一次 post 或 releaseReqH 才 free
```

### 证据与实验

已读固定 backend L89-169、L175-259、L397-619、L635-647；6 文件 diff 包括 Python 参数传递、Meson API probe 和 `TestTransfer` 新线程池实例。Mooncake #4910 C wrapper、头文件契约、TCP 回归测试也已读；没有运行外部仓库代码。

以下全为 **作者报告、非本机复现**：同一 GB200 主机两进程，GPU0→GPU1 READ+notify，DMA-BUF 注册，单 RoCE HCA RDMA loopback；207,360 descriptors ×32,256 B，双方各256 registered buffers；新进程对2 warmup+10 measured waves，数值为2-3次重启间P50范围。TE测试构建 `2ba7f1d5`，before NIXL `d85a52d4`，after `78eff559`，不是今天所读最新head。没有模型/精度/TP实验，也不是跨机器PD。

`MC_MAX_WR=4096 MC_RDMA_SIGNAL_INTERVAL=32`：

| 路径 | post wall ms | 累积 check ms | post→DONE ms | release ms |
| --- | ---: | ---: | ---: | ---: |
| before | 62-70 | 289-307 | 379-400 | 0 |
| after，1线程 | 69-77 | 8.5-8.8 | 272-283 | 85-91 |
| after，4线程 | 19-27 | 6.1-9.8 | 217-218 | 80-90 |

4线程 caller CPU 约1.2ms，不等于 post wall 19-27ms。TE 默认参数下 post→DONE 仍约1054-1077ms，不能只归因于线程池；旧 `v0.3.10.post1` fallback 的逐项check仍约931-932ms。报告中的释放时间迁移会改变 DONE 指标含义，应另测完整 handle 生命周期。CPU 未绑核、单线程post略慢，作者认为可能与placement有关，尚非已证实归因。

新增 `mooncake_threadpool` 实例设置4线程/最小256，1025 descriptors分4批检查payload；作者报告TCP、ASAN/UBSAN通过，旧/新TE均测，fault injection仅本地未提交。TSAN跳过MOONCAKE，TestTransfer的RDMA未跑。NIXL描述称新C接口在`v0.3.14-pre-4`预发布、CI仍pin旧TE；本轮独立核实了合入API，没有逐tag核实正式包可用性。

### 适用性与局限

DeepSeek/Kimi/GLM 若经 NIXL MOONCAKE backend 迁移大量KV小片段，host polling和submit成本具有直接关联；但是否跨瓶颈取决于每请求descriptor数、注册方式、CPU NUMA、链路及通知消费。不能把单机loopback提升外推成三类模型的服务收益，也不能用通用传输修复证明MLA/DSA/KDA状态兼容。

与 [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|同轨KV/PXN]] 是不同层次：本条处理CPU/handle生命周期，PXN改变物理路由。vLLM connector不会自动向Mooncake传线程参数是作者当前报告，部署需核对connector版本。PR仍open，TE正式release依赖未完整核验，不建议当默认稳定功能。

### 待验证

- 在真实P/D上同时记录post wall/caller CPU、poll CPU、DONE、release、retained memory和request TTFT；覆盖单批/拆批、READ/WRITE、NUMA绑核与跨主机网络。
- 跟进TE counter与notification发送内部，覆盖失败task尚在飞行、timeout、busy/deferred free、通知失败及调用方重试。
- 将作者本地fault injection变为固定版本回归；对新head重测而不是沿用78eff559性能表。
- 核对正式TE包、header和运行库一致性、vLLM参数转发；旧版本失败清理问题单独跟进。

本次两个PR无关键技术图，保留真实代码调用图，不制作装饰性图片。

### 可追溯证据
- [code_verified] 批状态失败后逐task排空；查询本身错误不证明DMA已停止。：[证据](https://github.com/ai-dynamo/nixl/blob/e38fbf6917358a77aaa9831db586ca97e46e7543/src/plugins/mooncake/mooncake_backend.cpp#L112-L132)，锚点：queryBatchStatus L112-132 / queryRequestStatus L92-104
- [code_verified] 分批submit等待所有future，成功通知一次，完成free后移；deferred cleanup仍标handle failed。：[证据](https://github.com/ai-dynamo/nixl/blob/e38fbf6917358a77aaa9831db586ca97e46e7543/src/plugins/mooncake/mooncake_backend.cpp#L431-L619)，锚点：recycleBatches, dropFailedBatch, postXfer, checkXfer, releaseReqH
- [code_verified] in-flight RDMA-only特定条件不扫描task且字节为0；completed查询可同步通知，failed可能仍有在飞task。：[证据](https://github.com/kvcache-ai/Mooncake/blob/2ba7f1d57e193fb81c41a1f09f5f481807e0607a/mooncake-transfer-engine/include/transfer_engine_c.h#L165-L178)，锚点：getBatchTransferStatus声明契约；同PR C wrapper及TCP测试完整diff
- [author_reported] 旧head78eff559单GB200主机单HCA loopback READ：interval32下DONE379-400→217-218ms但release80-90ms；未重测当前head。：[证据](https://github.com/ai-dynamo/nixl/pull/2499)，锚点：Before/after on GB200, Trade-offs, Testing，2026-11-04保存的description

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-0e8a6cfeb75f8a8243:end -->

<!-- fetch-tech:evidence-5b9484c9778985fe7b:begin -->
## 2026-11-20 · PLUGINS/UCX: Track every request of a transfer until it completes

来源：[原文](https://github.com/ai-dynamo/nixl/pull/2693) | 原始日期：2026-11-17T19:41:20Z | 状态：closed | 日报：[[agent/research/weekly/2026-Q4#2026-11-20|2026-11-20]]

### 问题与结论

2026-11-20补读NIXL #2693，原始2026-11-17，固定head `40b59b50ec870ac10ecd9e77520e81489eabecbc`，base `e0fd3c26a723da90e21167cd339404d166e30cc7`。最新状态为**closed，未合入**。完整3文件diff、request handle全文及backend提交/轮询上下文已读。另读UCX #12381完整12文件diff，head `03b2a3e7481c08993d58082c47437bfb4b2de2e5`，当前仍open；尚未沿UCX所有调用者做完整源码审计。

故障是多descriptor READ报告DONE时，早先的GET片段仍排在UCP pending队列，decode可能读未到位的KV。NIXL提案保留每个in-progress request，而非只保留最后一个；作者后续确认UCX修复endpoint flush也能消除复现。因此需分别跟踪NIXL封装层完成判断和UCX底层flush保证，不能说NIXL #2693已经修复正式版本。

### 技术实现

#### 为什么最后一个GET与flush不足以代表整批完成

原`sendXferRange()`每发出下一个请求，就free之前的in-progress request handle，只保留最后一个。free handle不意味着取消或排空底层数据操作。endpoint多RMA lane的GET可分片：某lane资源不足，把整个请求挂到pending；稍后恢复时，它仍可向另一条已经flush过的lane发送新片段。于是“每条lane已提交工作flush完”不一定覆盖“先前UCP请求尚未提交的片段”。这里不是GPU kernel缺barrier，也不是默认配置必现。

固定NIXL提案对每个descriptor调用`append(ret,req)`，只把IN_PROG请求存入`absl::InlinedVector`；即时完成不保存。尾部继续追加flush request。inline容量仍是2，超过后需要堆容量，一个未完成请求一个指针，空间与in-flight descriptor数相关。

`status()`先progress worker，最后一个request未完成时快速返回IN_PROG；最后一个成功后才逐个检查所有保留请求。成功/失败终态释放request，仍在飞行的原地压紧保留；无剩余且通知完成才返回success。这是显式保留所有请求后让既有遍历真正覆盖全批，不是强制UCX按提交顺序完成。

错误路径仍有边界：`append`遇错调用`release()`，未完成请求走cancel/release，源码保留“仅cancel可能不够”的TODO。`status`末项报错也提前返回。因此错误不是buffer已可释放的证明，不能从成功路径修复推出失败时DMA已完全排空。

#### 通知仍早于数据的可能性

普通未拆批handle的`flushCb()`仍直接`sendNotif()`；立即flush成功也直接发通知。若底层flush存在该缺陷，即便本提案的本地`status()`继续等各GET，**远端通知仍可能先发**。PR明确未修这一点。对用通知回收P侧KV的协议，这比本地DONE更关键，必须核对通知与所有数据使用者完成之间的关系。

#### UCX上游方案

UCX #12381给endpoint新增有序`pending_rma_reqs`：无request ID的PUT/GET首次进入lane pending队列时加入；完成或取得request ID后移出，后者交由既有remote completion counters覆盖。`ucp_ep_flush_internal()`在list非空时排到这些请求后，先等它们完成再flush lanes。头部请求完成后经worker progress queue的oneshot恢复等待的flush，并以endpoint refcount保护生命周期。

lane failure后重启flush会再检查list。若strong fence由list内请求自己触发，只等排在它前面的请求，再flush lanes，避免等待自己。`ucp_ep_flush_lanes_internal()`是更低层接口，常规入口仍不等待pending RMA list；不能把所有名字含flush的内部API都解释为同一语义。上游提案不跟踪所有协议类型，也不取代另一个#12266的覆盖范围。

### 调用逻辑

```text
nixlUcxEngine::postXfer()
  ├─ 校验descriptor数 → 保存可选notification
  └─ sendXferRange()
       ├─ 每descriptor → ep.read()/write()
       │    └─ append(IN_PROG, req) → 保留所有未完成句柄（本提案）
       └─ int_handle.flush()
            ├─ flush request也入列表
            └─ flushCb成功 → sendNotif()（未拆批通知仍在此）
checkXfer() → handle.status()
  ├─ worker.progressLoop()
  ├─ 尾request仍在飞行 → IN_PROG
  └─ 逐个request检查 → 释放终态、保留未完成
       └─ 全部成功且notification完成 → SUCCESS

UCX #12381方案（独立open提案）
  ├─ PUT/GET因lane资源不足pending → endpoint有序list
  ├─ endpoint flush发现list非空 → 排在前序请求之后
  └─ 前序请求完成/转入request-ID计数 → 移出list
       └─ progress queue恢复flush → lane flush → 完成回调
```

### 证据与实验

固定NIXL证据为[ucx_backend.cpp sendXferRange/postXfer/checkXfer](https://github.com/ai-dynamo/nixl/blob/40b59b50ec870ac10ecd9e77520e81489eabecbc/src/plugins/ucx/ucx_backend.cpp)、[request handle全文](https://github.com/ai-dynamo/nixl/blob/40b59b50ec870ac10ecd9e77520e81489eabecbc/src/plugins/ucx/ucx_backend_req.h)和`test/gtest/test_transfer.cpp`的`TestTransferFragmentedRead.DataInPlaceWhenDone`。原raw下载失败后改用GitHub contents API按同SHA获取，未执行下载代码。

作者复现是**单机两个agent、host DRAM、mlx5单port RC loopback、UCX1.23.0、GET fragment64KiB、两RMA lanes**，不是两节点GPU KV实测。640×2MiB和1300×1965568B两种形状，4种progress/threadpool配置，每组300次；旧代码报告提前成功的次数分别65/73/17/22和20/32/14/12，补丁均0。默认fragment设置未观察故障。wheel1.5.2的1300-block复现17/100、15/100；限制单rail的那次测试0/100，不能直接把降rail称通用生产解决方案。

新增测试每轮检查每4KiB的一字节，640×2MiB、100 posts、DRAM、60秒单次轮询上限，DONE后立刻核数据。它能揭露片段未到，不能证明全部字节无损；WRITE没有这项专门复现。作者称500次未分片640×2MiB对照耗时三轮在1%内，没有完整CPU/并发信息，故不作为性能优化数字。

11月18日作者评论报告UCX #12381对照master `4748c2a00`：纯UCX 640×2MiB、双lane64k分片，flush时仍有GET在飞行由100/100变0/100，各三轮；1300-block及16k分片也为0；NIXL main仅加测试、不改backend，配新UCX四变体均通过。此为作者报告，不是本机复现。评论中的“计划1.7/UCX1.24采用SGL READ”仅为计划；本次固定NIXL代码的SGL分支只对WRITE启用，不能据此说READ已经走SGL。

CI机器人报告新增重型测试在无RC设备的TCP sanitizer环境超600秒预算；本次未下载原始CI日志，只把它记作待核的CI报告。原始新测试没有RC硬件skip，UCX上游测试则在不足两RMA lanes时skip。不要将TCP通过理解成复现RC分片缺陷。

### 适用性与局限

DeepSeek/Kimi/GLM若在D侧经NIXL UCX读取P侧KV，数据完成边界直接相关；作者没有给具体模型、GPU、precision、TP/EP、输入输出长度，不能称三模型已验证。只升级NIXL Python包未必更换wheel内UCX，需检查实际动态库版本/构建SHA。

此更新合并到既有批量与轮询主题：此前Mooncake方案优化提交/查询成本，本条揭示UCX成功状态的语义。二者不能用同一DONE延迟直接比较，先保证DONE含义一致。另见[[agent/research/inference/传输通讯/KV传输的可选通知与handle复用|通知与handle复用]]，成功通知、数据可见、MR可释放是不同条件。来源无关键原图，以实际调用图呈现。

### 待验证

- 跟进UCX #12381合入和backport，固定wheel实际UCX构建；不把NIXL closed提案当已发布修复。
- 在GPU memory、跨主机、多MR/多rail、READ/WRITE及有/无progress thread下核“DONE时全数据到位”。
- 给未拆批notification与P侧MR回收加故障注入；检查flush callback、超时、取消及peer退出后不会提前复用buffer。
- 将复现分片配置与生产默认分开，补轻量RC-gated回归及sanitizer覆盖，记录真实读取校验范围。

### 可追溯证据
- [code_verified] 提案保留每descriptor的IN_PROG句柄，最后追加flush；当前SGL仅WRITE分支，READ SGL是后续计划。：[证据](https://github.com/ai-dynamo/nixl/blob/40b59b50ec870ac10ecd9e77520e81489eabecbc/src/plugins/ucx/ucx_backend.cpp)，锚点：sendXferRange L528起、postXfer/checkXfer；3文件完整diff
- [code_verified] status遍历所有保留request，但未拆批通知仍由flush callback触发；错误返回不能证明DMA排空。：[证据](https://github.com/ai-dynamo/nixl/blob/40b59b50ec870ac10ecd9e77520e81489eabecbc/src/plugins/ucx/ucx_backend_req.h)，锚点：append/status/release/flushCb完整类
- [author_reported] 单机host内存RC loopback、双lane64k分片复现；作者报告UCX12381修复后回归通过，NIXL提案closed而非merged。：[证据](https://github.com/ai-dynamo/nixl/pull/2693)，锚点：PR复现条件及2026-11-18作者评论
- [code_verified] open上游方案让endpoint flush等待前序pending RMA，重启再检查；不把仅lane-flush内部接口等同完整保证。：[证据](https://github.com/openucx/ucx/blob/03b2a3e7481c08993d58082c47437bfb4b2de2e5/src/ucp/rma/flush.c)，锚点：pending_rma_reqs add/remove/resume、flush_internal及strong fence；完整12文件diff

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-5b9484c9778985fe7b:end -->

<!-- fetch-tech:evidence-f93d152e64e8cec98e:begin -->
## 2026-12-09 · [TransferEngine] Export batch transfer status through the C API

来源：[原文](https://github.com/kvcache-ai/Mooncake/pull/4910) | 原始日期：2026-10-23T18:54:42Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-12-09|2026-12-09]]

### 问题与结论
10 月 23 日 UTC 的 Mooncake 变更把整批查询暴露给 C 调用方，NIXL 插件可用一次调用查询一批 KV 描述符。

### 技术实现
C 入口检查 engine、输出与 batch ID，然后调用原生 getBatchTransferStatus；成功时才填写状态和字节数。经典引擎 RDMA-only 且未设 MC_SLICE_TIMEOUT 时，进行中的查询可跳过任务遍历，字节数先报零；观察到完成的调用可能同步发送通知。

### 调用逻辑
```text
C 调用者 → getBatchTransferStatus
  └─ 原生 TransferEngine 批查询
       ├─ 成功 → 返回聚合状态及字节数
       └─ 错误 → 返回错误码，保持输出不变
```

### 证据与实验
作者引用 GB200、207360 个 32 KiB READ、RDMA loopback 的过往实验：插件改成批查询并配合 CQ 计数后，累计 checkXfer 时间由 581.7 到 27.8 ms。数字属于组合改动，当前 PR 只是提供 C 接口。 [固定版本源码](https://github.com/kvcache-ai/Mooncake/blob/2ba7f1d57e193fb81c41a1f09f5f481807e0607a/mooncake-transfer-engine/src/transfer_engine_c.cpp#L201-L216)

### 适用性与局限
FAILED 可能在其他任务仍在传输时出现。不能据它直接重用全部缓冲；进行中字节为零也不能解释为链路没有进展。归档快照显示该接口已合并。 此次复核使用 2026-11-03 UTC 保存的 diff；PR 状态以该快照为准。

### 待验证
核对当前 NIXL 插件是否实际调用此 C 接口，分别测量轮询 CPU 时间和最终传输延迟。 归档证据没有可下载的关键图，实验条件见原 PR 表格或正文。

### 可追溯证据
- [code_verified] C 入口检查 engine、输出与 batch ID，然后调用原生 getBatchTransferStatus；成功时才填写状态和字节数。经典引擎 RDMA-only 且未设 MC_SLICE_TIMEOUT 时，进行中的查询可跳过任务遍历，字节数先报零；观察到完成的调用可能同步发送通知。：[证据](https://github.com/kvcache-ai/Mooncake/blob/2ba7f1d57e193fb81c41a1f09f5f481807e0607a/mooncake-transfer-engine/src/transfer_engine_c.cpp#L201-L216)，锚点：mooncake-transfer-engine/src/transfer_engine_c.cpp L201-L216
- [author_reported] 作者引用 GB200、207360 个 32 KiB READ、RDMA loopback 的过往实验：插件改成批查询并配合 CQ 计数后，累计 checkXfer 时间由 581.7 到 27.8 ms。数字属于组合改动，当前 PR 只是提供 C 接口。：[证据](https://github.com/kvcache-ai/Mooncake/pull/4910)，锚点：归档 PR 说明和实验条件

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-f93d152e64e8cec98e:end -->
