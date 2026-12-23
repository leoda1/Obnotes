# KV向量传输的协作式proxy调度与MR生命周期

<!-- fetch-tech:evidence-0aa92a52f513eb940b:begin -->
## 2026-11-11 · [P2P] Add opt-in cooperative proxy scheduling

来源：[原文](https://github.com/uccl-project/uccl/pull/1120) | 原始日期：2026-11-03T21:25:46Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-11|2026-11-11]]

### 问题与结论

补读 UCCL #1120（2026-11-03创建），检查时open且作者声明为设计审查/硬件验证草案。固定head `3a0b4d421553b7663956e4991cad14fc5da4ea7e`，base `8677c4ecf60fad90bd29919250d5ab26c40ccffc`。已读12文件diff、完整新scheduler/adapter测试/benchmark，并读取同SHA engine上下文；raw站点失败后用GitHub contents API保存源码数据。

一个NIXL KV请求可成为一个RDMA vector，旧proxy把整个vector跑完才取下一个。默认关闭的`UCCL_P2P_COOPERATIVE_PROXY=1`让独立、raw-eligible vector按有界轮转共享提交额度，意图缩短大vector后的小请求等待。**还没有GPU/RDMA延迟或吞吐实测，fake-clock tick不是微秒。** 相近大小请求可能比FIFO更晚完成，不能当通用加速开关。

它与 [[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|NIXL批状态与提交]] 不同：后者降低host调用成本，本条改变同一proxy的服务顺序；与 [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|Mooncake同轨中转]] 也不同，本条不改变物理链路。

### 技术实现

#### Admission、额度和依赖

`ProxyScheduler`保留入队顺序的deque，独立`service_id_`轮转，只在实际接受post后推进游标，空CQ poll不转动，避免完成周期与轮询相位对齐时饥饿。每proxy最多32个scheduler-owned请求；每request最多64个在飞IOV且受总额限制；每轮最多16个IOV，adapter进一步限制1MiB（若单IOV本身更大仍允许一个）。总额来自`max_one_sided_inflight_ops()`，不把header的256默认视为所有backend有效配置。

每轮先drive transport、poll全部wait并回收对应IOV credits，再finish已排空且无依赖的请求，随后按游标服务可运行项。`blocked()`扫描更早请求：同connection始终FIFO；WRITE比较remote数值地址区间，READ比较本进程目标区间；exclusive与任何前后请求有序。不同进程同VA会保守串行；send/recv两个proxy没有共同预算或跨proxy依赖检查。

有界admission不等于优先级：32个槽全被依赖阻塞时，输入ring里更晚的独立小请求仍进不来。不能抢占已posted work，也不拆多chunk IOV。CC、compression、不满足raw批提交或staged-network路径走既有blocking接口；scalar/ineligible vector在该proxy构成exclusive barrier。

#### 完成计数与错误排空

`ProxyWait{wr_id,iov_count}`按所代表的IOV回收credits，一条QP-tail完成可以覆盖多个IOV，不能按CQE数量减一。scheduler校验`sum(wait.iov_count)==posted<=budget`；即使post部分失败，已经接受的wait必须全部终止后才能发布失败。零IOV请求也要等前面的connection/exclusive依赖。

production adapter的`poll()`只返回Pending/Complete；通用scheduler的Failed支持不代表production获得了QP错误恢复。provider tracker分配后的fatal行为未改；永远不来的completion会一直阻塞本请求及其依赖，没有timeout协议。shutdown停止新admission并排空scheduler已接管请求（包括未提交IOV），不保证还留在输入ring里的请求全部处理。

#### MR owner与用户buffer

registry由raw pointer改为`shared_ptr<MR>`，即使开关关闭也有这个变化。`prepare`初查合法性但不长期持MR锁；首次`post`重新查registry并保存每个IOV的MR owner。排队时被deregister的MR会在第一次post失败。`dereg`先从registry移除并放锁，最后owner释放才调用transport dereg。它只pin注册记录，不拥有用户数据buffer。

`finish()`先保存success、释放registrations和task，再release-store `status->done=true`；`poll_async()` acquire-load后立即删除status，调用方观察完成后不能继续poll同handle。endpoint析构先join proxy，再释放registry余下mhandle并置空；deleter检测空指针，保留既有teardown不调用transport dereg的行为。

### 调用逻辑

```text
Endpoint::writev_async / readv_async
  └─ UnifiedTask + TransferStatus -> send/recv ring -> wake proxy
       └─ cooperative_proxy_thread_func
            ├─ prepare -> raw资格/地址范围 -> bounded enqueue
            └─ ProxyScheduler::progress
                 ├─ drive -> poll(wait) -> 按iov_count回收额度
                 ├─ finish_drained：终态 + 无依赖 + inflight=0
                 └─ eligible request按service_id轮转
                      ├─ 首post取得shared MR owners
                      ├─ <=16 IOV / 约1MiB -> post_write_or_read_batch
                      └─ QP-tail waits -> 后续poll全部排空
                           └─ finish -> 放MR/task -> done.store(release)
                                └─ poll_async(acquire) -> 删除status
```

图基于固定scheduler/engine，不虚构远端CUDA event或把host completion提升为所有backend统一remote-visibility保证。NIXL→vector的描述来自该PR文档，本次未追NIXL固定版本。

### 证据与实验

固定`engine.cc` L178-209为raw资格/总额，L759-788为MR持有，L1034/L1387为异步入ring，L2371-2384为完成消费，L2508-2780为adapter/loop；新`proxy_scheduler.h`211行完整已读。host tests覆盖same-connection、range冲突、grouped wait、backpressure、partial-post失败排空、exclusive、单credit公平性、shutdown和空请求顺序。

作者报告Linux amd64 CPU容器：12 scheduler cases、11 adapter/proxy scenarios、4 benchmark descriptor cases及ASan/UBSan通过。production CUDA/RDMA `make all`只代表编译/link成功，且NCCL/CXI/EFA/DietGPU关闭，wheel build.sh未跑。base fake ticks small_first=20/large_complete=20，候选11/21仅证明事件顺序，不是9微秒改善。

benchmark脚本给出未来单机NIC loopback（三进程）/两机试验；默认large64MiB×depth2、IOV512KiB，small64KiB×depth1、IOV4KiB；2秒warm、10秒提交后drain。small latency含Python submit/poll，throughput含末尾排空，CPU是initiator整个进程不含peers。每phase只检验各slot最后payload，未逐transfer epoch检验。以上是脚本配置与计量定义，**不是已运行结果**；无具体GPU/NIC/model/TP或网络带宽可报告。

### 适用性与局限

DeepSeek/Kimi/GLM的PD若多个独立连接共享一个UCCL proxy，且请求尺寸差异大，可能获益；必须先确认raw路径、IOV大小及完成协议。均匀大vector、同connection、冲突VA、compression/CC fallback不一定受益。NVIDIA集群只是待验证目标，不能从CPU测试宣称某款GPU适用性已验证。

解除注册锁的长期持有与shared MR只减少对象生命周期风险，不能让调用方在DMA期间free buffer。跨proxy、同步/direct操作和多Endpoint仍由调用方排序。新scheduler本身不解决timeout、QP故障恢复或NIXL cancel。

### 待验证

- 用真实IB/RoCE GPU注册先跑READ混合大小A/B，再跑WRITE并验证不同peer数值地址确实不冲突。
- 同时记录小请求P50/P99、大请求完成时间、总吞吐、credits与CPU；包含同大小向量的预期回退。
- 在生产completion error/半提交/timeout/cancel下注入故障，区分“API报错”和“NIC已不访问buffer”。
- 追固定版本NIXL vector接线、raw provider waits及allocator所有权；测32-slot admission堵塞是否仍伤小请求。

本PR没有关键原始性能图，保留源码执行图；不生成硬件benchmark图。

### 可追溯证据
- [code_verified] 入队顺序控制依赖，service游标只随post前进；credits按iov_count，全排空且无依赖才finish。：[证据](https://github.com/uccl-project/uccl/blob/3a0b4d421553b7663956e4991cad14fc5da4ea7e/p2p/util/proxy_scheduler.h)，锚点：完整211行：progress/blocked/finish_drained/ProxyWait
- [code_verified] raw向量bounded提交，首次post持shared MR，finish释放后发布done；同conn/数值写区间有序，不提供completion-error恢复。：[证据](https://github.com/uccl-project/uccl/blob/3a0b4d421553b7663956e4991cad14fc5da4ea7e/p2p/engine.cc#L2508)，锚点：adapter/loop L2508-2780；MR L759-788；poll_async L2371-2384；raw资格 L178-209
- [code_verified] 测试用transport doubles；benchmark只定义未来硬件测量，计时包括Python与drain，非已取得GPU结果。：[证据](https://github.com/uccl-project/uccl/blob/3a0b4d421553b7663956e4991cad14fc5da4ea7e/p2p/tests/test_cooperative_proxy_adapter.py)，锚点：完整adapter/host tests、benchmark_proxy_fairness.py/.md
- [author_reported] 作者CPU12+11+4、ASan/UBSan和部分backend编译通过；真实GPU/RDMA未验证，无速度保证。：[证据](https://github.com/uccl-project/uccl/pull/1120)，锚点：How Has This Been Tested / draft limitations

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-0aa92a52f513eb940b:end -->

<!-- fetch-tech:evidence-2143b8a34fcde4a51e:begin -->
## 2026-11-22 · [P2P] Drain accepted raw RDMA windows before returning

来源：[原文](https://github.com/uccl-project/uccl/pull/1144) | 原始日期：2026-11-11T15:28:12Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-22|2026-11-22]]

### 问题与结论

2026-11-22由UCCL #1175线索追到原始#1144。#1175已关闭为重复提案；GitHub确认#1144于2026-11-11 21:08:35Z合入，merge SHA `0920df40b8c638ae85cfee83f96b6de26df21fb4`。两者head均为`8042ead6e344f923cb11688bb793a48e4b6d909d`，完整两文件diff一致；另核主分支引用`3e81f42c`的目标函数已有同逻辑。按#1144归档一次，不把重复PR算新功能。

raw RDMA vector跨多个提交窗口时，后一窗口验证失败会使旧实现立即返回false，而先前已接受的DMA仍使用调用方buffer。修复停止新提交，继续drive并退休所有已接受wait后才返回失败。它还把wait压紧存储，减少CPU扫描；作者没有物理IB/EFA实跑证据，CPU微测不等于网络带宽提升。

### 技术实现

#### IOV容量和wait数量不能混用

`Endpoint::readv/writev`先解析MR、检查compress_only等约束；满足每IOV只需一个chunk、可raw batch、CC关闭等条件才调用`run_raw_one_sided_pipeline`。write启用大消息压缩时不走该raw路径；非raw向量已有自己的排空循环，本补丁不重写它。

循环维护`next_iov`、`num_inflight`（已接受未完成IOV数）、`num_pending`（wait记录数）和`post_ok`。窗口大小为`min(limit-num_inflight, total-next_iov)`。成功提交才增加三项计数；被拒绝后post_ok=false，不再发新窗口，但pending不空就继续`uccl_drive_send`和`uccl_check_wr_fast`。全部wait退休时返回post_ok，保留失败结果，不把部分成功改成true。

每wait覆盖至少一个IOV，因此`num_pending≤num_inflight≤limit≤数组容量`；新窗口wait能装入dense prefix之后的空尾部。`remove_if`删除完成项并原地压紧，只扫描live waits。每个完成wait按`iov_count`扣inflight，不假定一个wait等于一个IOV。

#### 下层提交和完成边界

固定`SendConnection::post_write_or_read_batch`先验证整窗口的local地址/size/chunk/MR与channel，再分channel构造raw requests。EFA每IOV产生wait；verbs每channel只保存该channel最后一个WR及覆盖数，依赖既有同channel完成语义，不是跨所有QP只看最后一个。

需要区分可返回的验证拒绝和真正provider post失败：后者在tracker WR IDs分配后被记录为FATAL，原错误策略不改；本补丁不是任意partial post失败的完整恢复。循环也没有新增超时或证明NIC永不停止progress，Python信号处理/异常和fatal退出不在正常false排空保证内。

同步路径与后台proxy调用共享这个函数。readv_async先排队，recv proxy调用readv后把success写入status，再release-store done；因此正常任务完成标志也晚于函数排空。该状态不等于远端应用消费确认或CUDA各stream自动可见。

### 调用逻辑

```text
readv/writev
  ├─ 解析MR、raw资格检查 → 非raw走原实现
  └─ run_raw_one_sided_pipeline
       ├─ 有容量且post_ok → 构造下一窗口
       │    └─ post_write_or_read_batch
       │         ├─ 全窗口验证 → 分channel提交
       │         ├─ EFA逐IOV wait / verbs每channel尾WR wait
       │         └─ 可返回拒绝 → post_ok=false，不再提交
       ├─ pending非空 → drive_send → poll每live wait
       │    └─ 完成：按iov_count扣inflight → 压紧pending数组
       └─ pending归零 → 返回post_ok
异步proxy调用方
  └─ 上述函数返回 → 写success → release-store done
回归测试
  └─ 前8个4B read + 第9个null地址
       ├─ 要求返回false且前8值均已到位
       └─ initiator发socket完成字节 → 两侧dereg后free
```

图中socket完成字节是测试控制协议，不能当成库新增的生产通知机制。

### 证据与实验

固定[engine.cc](https://github.com/uccl-project/uccl/blob/8042ead6e344f923cb11688bb793a48e4b6d909d/p2p/engine.cc) L1064起循环，readv L912起、writev raw路由及proxy完成写入；[rdma_connection.cc](https://github.com/uccl-project/uccl/blob/8042ead6e344f923cb11688bb793a48e4b6d909d/p2p/rdma/rdma_connection.cc) L284-444资格、窗口验证、分channel wait；完整native regression和`native_runtime.py`读回函数均已核。

#1144作者报告可控completion source模拟1920组READ/WRITE，变化窗口、乱序完成和首/后窗口拒绝；旧版108组提前返回，修复全过并含ASan/UBSan。CPU调度微测为256×4KiB IOV、绑单Xeon Platinum8558核、GCC13 -O3、15组交错样本：逐IOV wait从16.652→1.473us，8聚合wait1.216→0.812us，1聚合wait1.341→0.964us，全部排除NIC传输。

CUDA12.8/IB verbs扩展和C库构建完成，但物理uverbs设备访问因EPERM被拒；socket-loopback只验证测试控制协议。两节点脚本增加`readv-reject`，强制RDMA/IB/EFA、CC=none、window=8，8个有效float读后跟null目标，失败返回后检查8个值为1，再通知远端注销/释放。读取使用同步device-to-host memcpy，并无独立硬件时间戳证明所有可见性竞态；需实际IB/EFA运行。测试没有WRITE拒绝/掉线/多线程复用完整硬件矩阵。

原始#1144创建2026-11-11，#1175评论于11月21日确认重复；本轮未独立做Git整棵树合并对比，仅确认相同head/diff及目标函数。没有本机GPU测试，无关键原图。

### 适用性与局限

适合NIXL-UCCL或其他KV向量搬运调用方审计“返回失败后是否可复用buffer”。DeepSeek/Kimi/GLM的实际集成、GPU/NIC、TP/EP及模型负载未由该PR验证。与[[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|整批完成轮询]]不同，本条处理新窗口验证失败时先前接受请求的排空；与[[agent/research/inference/传输通讯/UCCL本机低延迟通信的buffer驻留与IPC|LL buffer驻留与IPC]]也不是同一EP路径。

### 待验证

- 在物理IB/EFA验证readv-reject、writev拒绝、不同channel数、乱序completion、buffer立即覆盖和MR注销。
- 补provider失败、断链、超时和Python中断的清理协议，避免把正常返回保证外推fatal退出。
- 检查安装wheel含原始merge或等价修复，记录完整UCCL/driver/NIC版本，不以#1175关闭推断未修。
- 同时量CPU调度和端到端网络延迟，不能把模拟逐IOV 11倍调度提速当网络提速。

### 可追溯证据
- [code_verified] 拒绝后停止post但继续drive/poll，dense prefix按iov_count退休wait；正常返回false晚于已接受工作完成，fatal/异常不纳保证。：[证据](https://github.com/uccl-project/uccl/blob/8042ead6e344f923cb11688bb793a48e4b6d909d/p2p/engine.cc)，锚点：L1064 run_raw_one_sided_pipeline；readv/writev路由与proxy done发布
- [code_verified] 窗口验证在post前，EFA逐IOV等待、verbs每channel尾WR聚合；provider post失败保留fatal策略。：[证据](https://github.com/uccl-project/uccl/blob/8042ead6e344f923cb11688bb793a48e4b6d909d/p2p/rdma/rdma_connection.cc)，锚点：L284-444 raw资格、post_write_or_read_batch
- [author_reported] 作者1920可控完成测试与CPU微测通过；物理uverbs因EPERM不可用，IB/EFA尚待执行。：[证据](https://github.com/uccl-project/uccl/pull/1144)，锚点：Verification，2026-11-11合入；test_cross_node_rdma_native.py完整diff
- [code_verified] 1175为1144重复关闭，原始merge为0920df40b8c638ae85cfee83f96b6de26df21fb4；不重复计数。：[证据](https://github.com/uccl-project/uccl/pull/1175)，锚点：2026-11-21关闭评论；同head与完整diff对照

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-2143b8a34fcde4a51e:end -->
