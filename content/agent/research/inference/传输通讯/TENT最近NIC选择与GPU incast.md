# TENT最近NIC选择与GPU incast

<!-- fetch-tech:evidence-ef1c8019afc2a86b0a:begin -->
## 2026-11-23 · [TENT] Add closest_tier_only RDMA NIC selection

来源：[原文](https://github.com/kvcache-ai/Mooncake/pull/5726) | 原始日期：2026-11-21T10:19:17Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-23|2026-11-23]]

### 问题与结论

2026-11-23深读Mooncake #5726，原始2026-11-21，当前open。固定head `a135e91ad1d78e0a7ac3ba19a166723a4cf25cae`，base `08ef32b5ffcec391eedec609dc1ece457bc6f4c6`。完整7文件diff和同SHA DeviceSelector、Workers选路/故障回退上下文已读。

TENT的rail映射可能给GPU选到较远NIC，GPU incast时接收端PCIe路径成为瓶颈并产生PFC。默认关闭的`transports/rdma/closest_tier_only`缩小正常路径选择范围：本地smart只在最近有合格NIC的tier内分配；远端rail映射只保留目标buffer首个非空tier中的NIC。故障回退仍可跨tier，显式目的NIC affinity优先。

作者8H20/4CX7单机RDMA incast证据显示公平性和尾延迟改善，但默认round-robin聚合带宽52.4→48.7GB/s下降。小Qwen PD对照TTFT基本不变，仅用于共用传输机制的边界验证，不能写成DeepSeek/Kimi/GLM推理加速。

### 技术实现

#### 本地最近合格tier先于QoS选择

`candidateRankEnd()`顺序找首个含`usable && device_mask允许 && isNumaEligible`设备的tier，返回rank+1；`buildCandidates()`仅扫描此前范围。较早tier已无合格设备，故有效候选集中在所找tier内。首轮仍按QoS priority过滤，空结果再忽略QoS重试，但不会因此扩到更远tier。最近NIC忙并不等于不合格：backlog增加只影响tier内评分，不自动借远NIC。

原评分为`(inflight_bytes+slice_bytes)/EWMA_bandwidth * tier_penalty + jitter`，多路径按反分数加权分slice，每100次probe round-robin也只看到缩小后的候选集。非smart baseline本来就只在首个合格tier轮询，所以源端baseline行为没有同等变化。选路使用已学到的GPUDirect不可达排除及mask；未知故障不凭空提前判断。

#### 远端规则不等于本地规则

`selectOptimalDevice()`先经RailMonitor和本地selector得到source_dev。若`dest_device_affinity`能找到同名远端NIC，直接pin并跳过tier检查。否则尝试rail映射的remote NIC：开关开启时只查目标buffer首个**非空**tier，映射不在其中就进入既有fallback选择该tier的一个NIC。这里没有复刻本地usable/mask/QoS筛选；随后才检查GDR排除及rail.admit，不可用再走`selectFallbackDevice()`。

`selectFallbackDevice()`仍枚举所有source/target tier对并保留原NUMA、mask、GDR/rail约束，因此closest只约束正常优选，不承诺任何故障后都不跨tier。已pin affinity的不可用路径可直接失败，不能宣称开关必然保证容灾。自定义topology rank也不必等于物理PIX，需核配置。

它不把数据复制到proxy GPU，不改变注册NIC集合，也不修改RDMA PUT/GET、completion或MR释放协议。新增配置进入runtime-update allowlist，但本轮只核到构造时读取参数，未独立验证在线重配路径实际何时生效，不宣称无中断热更新已测试。

### 调用逻辑

```text
请求切成RDMA slices
  ├─ allocateDevices / DeviceSelector.allocate
  │    ├─ GDR已知不可达mask + NUMA/可用性
  │    ├─ baseline → 首合格tier轮询
  │    └─ smart → candidateRankEnd → tier内score/probe分配
  └─ worker.asyncPostSend → generatePostPath
       └─ selectOptimalDevice
            ├─ 显式同名dest affinity → 保留pin
            └─ rail映射remote NIC
                 ├─ 位于目标首非空tier → 保留
                 └─ 否则该tier选NIC → GDR/rail.admit
                      ├─ 接受 → 原注册keys/endpoint提交链
                      └─ 不可达 → selectFallbackDevice跨tier扫描
原asyncPollCq完成/重试/释放流程继续负责buffer生命周期
```

只核选路相关上下文，不把“NIC选中”当“传输完成”，也不推断改变GPU计算stream。

### 证据与实验

固定[quota.cpp](https://github.com/kvcache-ai/Mooncake/blob/a135e91ad1d78e0a7ac3ba19a166723a4cf25cae/mooncake-transfer-engine/tent/src/transport/rdma/quota.cpp) L97 allocate、L225 candidateRankEnd、L238 buildCandidates和multi-path分配；[workers.cpp](https://github.com/kvcache-ai/Mooncake/blob/a135e91ad1d78e0a7ac3ba19a166723a4cf25cae/mooncake-transfer-engine/tent/src/transport/rdma/workers.cpp) L1747附近selectOptimalDevice、L1937附近fallback、L2034 generatePostPath。新增单测完整已读，200次分配包含周期probe，并测masked/down最近NIC向下一tier退让；新增case主要覆盖本地selector，非完整远端failover测试。

作者平台：同一节点8×H20、4×400G ConnectX-7 RoCE，各NIC PIX连接两GPU；GPU0/2/6向GPU4发WRITE，64KiB、batch32、4线程、10s、每sender独立256MiB目标范围，未pin NIC。无本机复现，运行重复次数/驱动版本未完整提供。

| 配置 | 开关前→后 | 解释 |
| --- | --- | --- |
| RR，3:1 aggregate | 52.4→48.7GB/s | 聚合下降，原先两接收NIC累加不等于公平 |
| RR，发送者份额 | 35.0/8.0/9.3→16.3/16.4/16.1GB/s | 更公平，不能称每个sender都更快 |
| RR，P99范围/PFC | 258–2913→546–553us；161667→0 pause frames | 最慢端显著改善，最快端原值可能更低 |
| smart，aggregate/P99 | 35.3→48.7GB/s；1163–1269→537–544us | source与target两侧拓扑偏离都被限制 |

附带SGLang 4P4D Qwen3-32B、P/D各TP4、NVLink关闭、约8K输入，8个C1请求后32个C8请求：RR本来rail就配PIX，TTFT p50 1186→1185ms、9020→9034ms，PFC/CNP均0。该对照没有证明目标大模型收益，反而说明计算受限或默认映射已正确时开关几乎无效。rebase前smart的PFC/CNP数据是另一版本，不混为同一A/B。

作者报告selector41/41、config lifecycle24/24、rail24/24、RDMA184过1跳过，未勾选整体验证；这些为作者结果，完整CI日志未读取。该PR无关键原图，保存代码调用图与原始条件表。

### 适用性与局限

DeepSeek/Kimi/GLM PD可先测GPU-NIC矩阵与多sender incast，再决定是否启用；没有这些模型实测。与[[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|Classic PXN]]不同，本项TENT不新增GPU staging；与[[agent/research/inference/传输通讯/Mooncake EFA拓扑本地NIC注册与PD启动|EFA注册选择]]也不同，本项改正常RDMA选路，而非注册资源。

### 待验证

- 在真实跨节点目标模型PD测NIC饱和、PFC/CNP、公平性、P50/P99、TTFT，并保留源端/远端单独启用的对照。
- 覆盖多NIC同tier、最近NIC忙但健康、down/masked、affinity pin、custom topology及GDR不可达。
- 核在线更新是否重建Workers/selector，明确何时生效及在飞slice影响。
- 固定重复测量和网络负载，不能把一次incast数据变成普适带宽提升。

### 可追溯证据
- [code_verified] smart候选只在首合格tier，QoS失败在同范围放宽；probe不越tier，baseline源端原本如此。：[证据](https://github.com/kvcache-ai/Mooncake/blob/a135e91ad1d78e0a7ac3ba19a166723a4cf25cae/mooncake-transfer-engine/tent/src/transport/rdma/quota.cpp)，锚点：allocate L97、candidateRankEnd L225、buildCandidates L238；完整7文件diff
- [code_verified] 远端检查首非空tier，后续rail/GDR失败仍可跨tier；显式同名affinity优先，不能视为严格永不跨tier。：[证据](https://github.com/kvcache-ai/Mooncake/blob/a135e91ad1d78e0a7ac3ba19a166723a4cf25cae/mooncake-transfer-engine/tent/src/transport/rdma/workers.cpp)，锚点：selectOptimalDevice、selectFallbackDevice、generatePostPath固定上下文
- [author_reported] RR aggregate52.4→48.7GB/s而份额更公平，PFC消失；Qwen PD RR TTFT几乎不变，无三目标推理实测。：[证据](https://github.com/kvcache-ai/Mooncake/pull/5726)，锚点：Results / Tests，8H20、4x400G CX7，64KiB write incast

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-ef1c8019afc2a86b0a:end -->
