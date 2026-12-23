# DeepEP分组拓扑的带宽探测与all-gather规划

<!-- fetch-tech:evidence-bfadc4d6f720cf71f0:begin -->
## 2026-11-16 · Require bucket bandwidths only for hybrid groups

来源：[原文](https://github.com/deepseek-ai/DeepEP/pull/782) | 原始日期：2026-10-15T12:25:15Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-16|2026-11-16]]

### 问题与结论

2026-11-16补读DeepEP #782，原始2026-10-15、11月9日更新，当前open。head `d6f0bf7fe1121fc0e8fae9c0a769cf00eb7cfb0c`，base `b5a33eefda39485f438dc764695b71ba7b9249b6`。完整三文件diff、同SHA Python/C++构造、all-gather launcher全文、Python event wrapper和comm handle上下文已读。

BucketBuffer原来无论拓扑都要求同时检测到NVLink/RDMA带宽，纯NVLink机器缺ibstat也会被构造断言挡住。补丁仅在某group同时跨NVLink与RDMA域时检测两种带宽，C++按实际group再次检查。**它修启动资格，不新增传输能力，也没有性能实测。**

尤其不能说“单类互连今后完全不探测带宽”：同一head的reduce-scatter/all-reduce自动SM规划仍会按路径调用对应带宽函数。构造阶段放宽与所有collective的运行条件不同。

### 技术实现

#### Python与C++双重拓扑检查

构造可接一个或多个ProcessGroup，先取NCCL handles，再调用physical-domain API得到 `(num_rdma_ranks,num_nvl_ranks)`。Python以`any(min(domain_sizes)>1)`判断是否有hybrid group；没有则传(0,0)，不调用nvidia-smi/ibstat带宽检测。有任一hybrid则两者必须大于0。

C++先要求传入值非负，再对每个group检查：rdma ranks=1或nvl ranks=1可用零带宽，真正hybrid必须两者>0。storage对齐、group数量和context id一致性检查保留；context初始化仍有NCCL AllGather并把一致性结果读回host，不能把“不探测带宽”称为无同步初始化。

physical-domain信息来自NCCL comm，不是仅判断hostname。创建comm是否可用是另一件事：此固定head的`get_nccl_comm_handle`仍直接复用PyTorch `_comm_ptr()`，未把后续单独PR #727的非空检查算入本补丁。

#### 带宽为什么只影响hybrid all-gather分块

`launch_all_gather`有三条路径。纯RDMA使用cooperative kernel，SM数来自device；纯NVLink构造copy-engine descriptors，前后signal同步并push；hybrid用GPU RDMA加CE转发，才消费构造保存的nvl/rdma bandwidth。

hybrid估算local push、RDMA收取和NVLink转发时间，枚举chunk数，代价里含每wave约10us CE overhead，chunk搜索以4MiB下限约束并保持每QP有效传输大小。两个带宽作为除数，所以不能对hybrid放任0；纯路径根本不进入该代价模型。

`all_gather(num_sms=0)`是公共参数约定，**不代表RDMA/hybrid物理上占0个SM**。launcher纯RDMA开全device SM，hybrid按RDMA ranks开CTA；NVLink才由CE搬运。这一差别应保留在资源预算里。

#### 返回handle与epilogue

C++让comm stream等compute，再launch，返回event和延后epilogue。Python包装EventOverlap，`wait()`先让当前stream等event，再执行hook；RDMA相关路径在hook里做barrier，hybrid靠每QP tail signals确认到达、其flush参数与纯RDMA不同。wait是stream依赖，不是保证CPU可以随意读取GPU结果。

同SHA event wrapper在hook成功后清hook但未重新record event；本条只核实单消费者路径，不宣称多stream二次wait也涵盖首次hook工作。销毁及session复用仍需用户满足原有生命周期规则，带宽资格修复没有改变它们。

### 调用逻辑

```text
BucketBuffer(groups)
  ├─ get_nccl_comm_handle → get_physical_domain_size
  ├─ any(RDMA>1 && NVLink>1)?
  │    ├─ 是: 探测两带宽并要求>0
  │    └─ 否: 传(0,0)，跳过构造探测
  └─ _C.BucketBuffer → 逐group再次检查 → contexts/storage

all_gather(srcs, group)
  └─ comm_stream等compute_stream → launch_all_gather
       ├─ RDMA-only: cooperative kernel
       ├─ NVLink-only: CE signal → push → signal
       └─ hybrid: 带宽代价选chunk → RDMA → 等各QP tail → CE转发
  └─ EventOverlap.wait
       ├─ 当前stream等待event
       └─ epilogue hook → 必要barrier → 返回storage views
```

### 证据与实验

锚点：`deep_ep/buffers/bucket.py` L195-236构造、L238-295自动SM、L364-395 all-gather；`csrc/buffers/bucket.hpp` L60-105构造、L247-326返回event/hook；`csrc/kernels/bucket/all_gather.hpp` L24-230三路径；`deep_ep/utils/event.py`完整wrapper。

PR没有公开GPU/网络型号、payload大小、节点数、准确性测量或耗时对照。README新增mixed/session/barrier/gate等已有测试命令，不是新增测试实现，更不是证明这些测试已运行。所有图景来自源码静态核验，未执行外部测试。没有可用原始图片，不绘制虚构benchmark。

### 适用性与局限

可缓解使用BucketBuffer的纯NVLink或纯RDMA部署被无关带宽探测拒绝的问题。DeepSeek/Kimi/GLM的具体引擎是否走BucketBuffer，需要先查调用链；不能从DeepEP名称外推到所有EPBuffer或PD KV路径。hybrid仍受NIC、NCCL与NVLink资格限制。

对照 [[agent/research/inference/传输通讯/Mooncake EFA拓扑本地NIC注册与PD启动|Mooncake启动资源选择]]：二者都关注部署前置条件，本条不缩减memory registration集合或测得ready耗时改善。

### 待验证

- 构造测试覆盖纯NVLink缺ibstat、纯RDMA、单rank、多个纯group组合、混入一个hybrid、零/负带宽与错误comm。
- 分别调用all-gather、reduce-scatter和all-reduce，区分构造成功与自动SM探测成功；记录显式num_sms能否满足各自契约。
- 在真实NVLink/RDMA硬件核对三路径输出和stream完成，测试session/copyback与多stream重复wait，不能绕过hook只等早期event。
- 补公开可重复的硬件矩阵和测试日志，保留open状态及无性能数据这一事实。

### 可追溯证据
- [code_verified] any physical hybrid决定构造探测，其他collective自动SM仍可能读取各自带宽。：[证据](https://github.com/deepseek-ai/DeepEP/blob/d6f0bf7fe1121fc0e8fae9c0a769cf00eb7cfb0c/deep_ep/buffers/bucket.py#L195)，锚点：L195-236构造、L238-295自动SM、L364-395 all_gather；comm/handle.py
- [code_verified] hybrid用带宽代价选chunk；纯RDMA仍launch GPU kernel；wait需执行epilogue，未建立新多stream完成协议。：[证据](https://github.com/deepseek-ai/DeepEP/blob/d6f0bf7fe1121fc0e8fae9c0a769cf00eb7cfb0c/csrc/buffers/bucket.hpp#L60)，锚点：L60-105逐group检查；L247-326 event/epilogue；all_gather.hpp完整launcher
- [unverified] README补命令不是新增测试实现，未提供实际硬件/性能测量；当前open。：[证据](https://github.com/deepseek-ai/DeepEP/pull/782)，锚点：完整PR描述与README diff

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-bfadc4d6f720cf71f0:end -->
