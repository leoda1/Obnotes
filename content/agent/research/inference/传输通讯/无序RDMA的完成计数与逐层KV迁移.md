# 无序RDMA的完成计数与逐层KV迁移

<!-- fetch-tech:evidence-e37c10e146d3762e97:begin -->
## 2026-11-13 · fabric-lib: RDMA Point-to-Point Communication for LLM Systems

来源：[原文](https://proceedings.mlsys.org/paper_files/paper/2026/file/dea9b4b6f55ae611c54065d6fc750755-Paper-Conference.pdf) | 原始日期：2025-10-31T17:28:22Z | 状态：published_mlsys26 | 日报：[[agent/research/weekly/2026-Q4#2026-11-13|2026-11-13]]

### 问题与结论

2026-11-13历史补读 Perplexity AI 的 fabric-lib。最初预印本 arXiv:2510.27656 为2025-10-31，v2为2026-04-13；MLSys2026官方会议版日期为2026-05-18。本条读取会议PDF全文、附录A/B及图表，不把它写成今日新成果。

核心问题是弹性P/D和MoE点对点流量需要独立连接、不同大小的分页写入及明确完成通知，而不同NIC的排序与编程接口不同。fabric-lib选择**可靠但无序**的传输公共语义，用WriteImm完成事件累加ImmCounter，再由host proxy把完成状态交给GPU。它没有依赖“最后一个包到了，前面就一定到了”。

对本研究最有价值的是三个契约：接收完成按预期计数；发送buffer复用按本地完成；取消请求后，远端不能再写才能回收目标KV页。作者有DeepSeek-V3 MoE与Kimi-K2权重更新数据，但**PD端到端表使用Qwen3-235B，不是DeepSeek/Kimi/GLM实证**。保留该表仅用于限定证据范围，不作为目标模型推荐。

公开仓库为 [perplexityai/pplx-garden](https://github.com/perplexityai/pplx-garden)，本轮读取仓库元数据、目录和README，确认fabric-lib及p2p-all-to-all存在、顶层许可证元数据为MIT。没有核对论文对应的源码commit，以下函数名以论文图2、附录伪代码为准，不声称审计了当前Rust实现。

### 技术实现

#### NIC抽象与提交

一个TransferEngine管理多个GPU。每GPU的DomainGroup含1至4个NIC domain，由绑定本地NUMA核的worker处理；先绑核再分配局部状态。请求通过无锁队列送入worker，独立线程轮询GPU watcher，callback线程处理完成。当前设计要求通信两端每GPU的NIC数量一致，不能把“多NIC透明管理”理解为任意异构数量自动适配。

`reg_mr`返回本地MrHandle和可序列化MrDesc，后者包含地址及每NIC的remote key。`submit_paged_writes`用page indices、stride、offset表达离散KV页；一个逻辑请求可拆成多个WR并跨NIC分配。`submit_send`复制控制消息，允许调用者立即复用原控制buffer；零拷贝WRITE的源数据则必须等完成，二者不能混淆。

ConnectX使用UD交换RC握手，每peer把SEND/RECV与WRITE/WRITE_IMM拆成两个RC QP，避免二者消耗接收队列项时相互干扰；最多串接4个WR减少doorbell。EFA通过libfabric实现，对零长度的immediate-only通知也要求有效目标descriptor。

#### 计数、可见性与生命周期

`expect_imm_count(imm,count,callback)`以32位immediate标识接收事件，ImmCounter聚合CQ完成。附录的简化PD示例中，L层、P页、一个tail context对应期望数 `P×L+1`。实际sharding、多个KV buffer、分块和prefix复用需要额外记账；论文没有给出可直接复制到所有模型的计数公式。

网络无序不等于内存可见性无需约束。§3.3的论证依赖WriteImm的数据先于completion通知，以及CPU观察CQ后经GDRCopy写GPU flag或launch kernel形成的可见性顺序；§3.5同时允许`IBV_ACCESS_RELAXED_ORDERING`。因此生产迁移仍须核对provider、PCIe relaxed-ordering和GPUDirect可见性保证，不能把CPU计数阈值孤立地当成GPU acquire。本文只记录作者的论证，不补写未经检查的flush API。

GPU在每层attention输出后递增UVM watcher。CPU回调接收old/new两个值，按区间补处理进度，避免轮询没看到每次中间值而漏层。各层KV写入与后续层计算重叠；末块再写tail。D提前注册期望计数，达到阈值才处理tail并开始decode。

取消时D需得到P确认：P停止新提交并等待在途操作结束后确认，D才能复用KV页。论文还描述heartbeat和超时处理，但**heartbeat超时本身不证明失联P已无法写入**，实际隔离、断连和迟到WR处置仍需审计。对照 [[agent/research/inference/传输通讯/NIXL barrier 的 PUT 完成语义与状态复用|NIXL源buffer完成语义]] 与 [[agent/research/inference/传输通讯/KV向量传输的协作式proxy调度与MR生命周期|proxy队列和MR生命周期]]。

#### MoE怎样隐藏host proxy成本

dispatch先交换每expert的token计数来确定连续接收位置，同时把少量tokens预先写入每source私有区，隐藏route交换；确定offset后发其余tokens。inter-node每peer至多两批payload写，combine复用路由发一批。GPU先通知host，再在grid barrier后写NVLink peers，避免同一system-scope barrier被先前NVLink stores拖慢RDMA启动。

send和recv kernel分开，空隙可执行shared experts。recv等ImmCounter/GDRCopy完成后按expert重排；combine复用buffer前既要NVLink/RDMA rendezvous，也要发送完成。kernel短时使用全部SM，并非永远不占SM；prefill没有DeepEP式分块及发送端聚合，buffer与网络代价较大。

### 调用逻辑

以下是论文图2/附录A的算法与伪API流程，不是当前仓库的固定SHA调用图。

```text
全局调度器选择P和D
  └─ D: decoder_engine(req)
       ├─ alloc_pages / alloc_tail / alloc_imm
       ├─ expect_imm_count(imm, P×L+1, ev.set)  ← 先注册期望
       └─ submit_send(P, 目标MR和页号)
            └─ P: prefiller_engine(req)
                 ├─ alloc_uvm_watcher(uvm_cb)
                 ├─ 每层attention → scalar_inc_(watcher) → MLP
                 │    └─ CPU watcher(old,new)逐层补处理
                 │         └─ submit_paged_writes → DomainGroup worker
                 │              ├─ 多NIC WRITE_IMM
                 │              ├─ P侧CQ完成 → 更新源buffer可回收计数
                 │              └─ D侧CQ → ImmCounter → GPU可见性通知 → ev.set
                 └─ tail准备好 → submit_single_write → 等全部本地完成
       D: ev.wait → process_tail → autoregressive_decode
       取消: P停止新写并排空在途 → 确认 → D才可复用目标页

MoE dispatch_send
  ├─ 计数/route交换 + 私有区先发少量tokens
  ├─ CPU确定连续offset → 余下tokens scatter
  └─ shared expert计算与传输重叠
       └─ dispatch_recv等待通知 → expert重排/GEMM
            └─ combine_send复用route → 完成/barrier → combine_recv累加
```

### 证据与实验

实验平台为每节点8×H200、每GPU2×200Gb/s EFA，以及每节点8×H100、每GPU400Gb/s ConnectX-7；E2E使用自研PyTorch推理引擎。不是Blackwell评测。本机仅核读。

| 证据 | 作者条件及结果 | 不能推出的结论 |
| --- | --- | --- |
| 表2，分页写 | 64KiB page：EFA364Gb/s、CX7 370Gb/s；单写256KiB仅54/116Gb/s | 不是任意小KV块均能跑满400Gb/s；Gb/s不是GB/s |
| §7.1，对比版本 | NIXL0.6.1；硬件峰值分别参考ib_write_bw、单EFA fi_rma_bw再乘2 | 不可称胜过今日NIXL/Mooncake；论文的EFA支持比较已过时 |
| 表3，PD | Qwen3-235B、H200 TP4、32kB/128token页、chunk≤16384、CUDA Graph；4K TTFT214→260ms，128K16735→17056ms | 此表是额外decode pass及传输重叠的证据边界，不是三目标模型性能 |
| 表4，watcher | Rust p99 12.6us、max64.8us；Python p99 20.4us、max3325us | Python平均低不代表没有毫秒级尾延迟 |
| 表6，目标模型 | DeepSeek-V3，MTP draft1/接受率80%，EP=DP=64；H100/CX7 batch2：78.420 vs DeepEP73.758 token/s；batch32：36.066 vs36.253 | 表头仅写decode speed，不转写为集群总吞吐；batch32并非更快 |
| §7.4.3微测 | hidden7168，FP8 dispatch+56个FP32 scales，BF16 combine，top8随机专家；128token decode/4096token prefill；1万warmup+1万测量，插GEMM清cache | 不代表真实路由偏斜、当前DeepEP版本或完整PD负载 |
| 表5，权重更新 | Kimi-K2-1T：256训练GPU BF16/FSDP16-PP2-EP8 →128推理GPU FP8/EP32，单rank总1233ms，其中full_tensor518ms、等待357ms | 这是RL权重更新，不是KV迁移或1T模型推理延迟 |

负面结果：EP8多约2us路由开销；EP64 dispatch的逐peer提交成本变明显；prefill combine因缺少发送端partial sum较慢，buffer开销限制部署。表7的dual-batch overlap也并非所有batch受益。完整软件版本、网络交换拓扑、E2E输入输出长度/重复次数及论文实现commit仍不充分。

### 适用性与局限

DeepSeek-V3的EP decode有直接实测；Kimi-K2有权重更新实测；GLM没有直接数据。P/D的可迁移部分是逐层ready、显式页描述符、无序完成计数与取消排空协议。MLA副本和GQA切片的映射仍由引擎负责，库不能自动推断模型布局。

与 [[agent/research/inference/传输通讯/小块KV传输的NUMA放置与本地worker分发|Mooncake NUMA局部性]] 相关但不同：这里每GPU多NIC抽象与通知协议为主，不能叠加两篇的吞吐数字。跨NIC完成顺序、请求ID复用、迟到通知和GPU重启都应作为单独的生命周期测试。

### 待验证

- 固定论文实现SHA并阅读ImmCounter聚合、callback、cancel token和MR注销代码，确认逻辑transfer计数与底层WR数量的对应。
- 对provider relaxed ordering、跨PCIe switch、GDRCopy flag发布做可见性litmus，分别记录远端可读和源buffer可复用时刻。
- 在DeepSeek/Kimi/GLM真实PD中注入取消、P超时、重连、迟到WR、ID循环，验证页回收不被旧写污染。
- 用当前NIXL/Mooncake/DeepEP重测；分别报告KV页大小、路由偏斜、EP规模、并发、TTFT/ITL和CPU核占用。

### 可追溯证据
- [author_reported] 可靠无序传输、ImmCounter、host可见性、逐层watcher及取消排空；伪代码不等于当前源码审计。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/dea9b4b6f55ae611c54065d6fc750755-Paper-Conference.pdf)，锚点：§3-4、图2-3、附录A/图13-15
- [author_reported] H100/CX7与H200/EFA、旧NIXL0.6.1；DeepSeek EP、Kimi RL和Qwen PD实验分别列出，不混用收益。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/dea9b4b6f55ae611c54065d6fc750755-Paper-Conference.pdf)，锚点：§7、表2-9、图9-12

### 本地图片
![[agent/research/assets/images/bfc99ccbe4bb1e13/71983e82878d3fc8a43d.png]]

图3，PDF第5页：作者图3：P向D的多GPU/NIC KV迁移。图片不替代计数与取消协议的正确性论证。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/dea9b4b6f55ae611c54065d6fc750755-Paper-Conference.pdf)）

![[agent/research/assets/images/bfc99ccbe4bb1e13/cfbb54030125daca9ca5.png]]

图6，PDF第8页：作者图6：GPU-CPU-NIC dispatch/combine协作，先通知host再做NVLink写入，buffer复用前完成与barrier均需满足。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/dea9b4b6f55ae611c54065d6fc750755-Paper-Conference.pdf)）

![[agent/research/assets/images/bfc99ccbe4bb1e13/b43b079075bf61f41410.png]]

表6，PDF第10页：作者表6：DeepSeek-V3 MTP、EP=DP=64的decode speed；CX7 batch32略低于DeepEP，不是所有batch都提升。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/dea9b4b6f55ae611c54065d6fc750755-Paper-Conference.pdf)）
<!-- fetch-tech:evidence-e37c10e146d3762e97:end -->
