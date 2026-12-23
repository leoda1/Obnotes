# MegaMoE的Graph重放代际与combine完成语义

<!-- fetch-tech:evidence-a1b5e715239269c3de:begin -->
## 2026-11-14 · [Bugfix] Reset MegaMoE combine readiness for CUDA graph replay

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/451) | 原始日期：2026-09-17T11:20:44Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-14|2026-11-14]]

### 问题与结论

2026-11-14补读DeepGEMM #451（原始2026-09-17、11月7日更新，当前open）。head `7e924a8c4be7458d5f18175bf00da8644be17c04`，base `78b69000794d0937b47ae3387eff7663410264d1`。完整三文件diff、同SHA FP8/FP4及BF16 kernel的dispatch/reset、epilogue通知、combine wait，以及comm/barrier.cuh全文和signals布局已读。

MegaMoE把`%gridid+1`当作combine-ready的代际标识。CUDA Graph replay可能复用grid ID，上一轮ready值恰好等于本轮期望时，consumer会提前读旧的或只写完一部分的expert结果。修复在dispatch的既有pull barrier之前清零本地每peer readiness，之后只有本轮producer能重新发布ready。

这是Graph重复执行的正确性补丁，没有新增量化格式或测得吞吐优化。不要把L2理解成GPU硬件二级cache：这里的`Linear2`/combine工作区语境是第二个expert线性层的结果。

### 技术实现

#### 为什么release/acquire仍可能读旧数据

rank r保有`combine_ready_grid_idx[p]`，标识peer p已把r需要的Linear2结果写完。r在dispatch把自己的`g_r=gridid_r+1`写到其他peer的`peer_grid_idx[r]`。producer p完成结果后，把接收方r之前给它的g_r写回r的ready[p]。所以不同rank不要求gridid相同，等待的是**接收方自己的tag**。

旧逻辑默认每次launch的tag都不同，便无需清ready。Graph再次使用g_r时，旧ready[p]==g_r立即成立；即使读是acquire，也不能把上一轮发布变成本轮完成。这是代际判别失败，不是简单缺一个fence。

#### reset必须位于跨rank通知之前

FP8/FP4 kernel L390-398、BF16 L349-356在`sm_idx==0`且`thread_idx<kNumRanks`时，以`st_rel_sys`将本地每peer ready置0，同时广播本轮grid tag。随后执行既有dispatch线程同步、跨NVLink barrier及其后grid sync。

barrier.cuh里NVLink barrier由SM0向各rank发布system-release加减计数，接收端system-acquire等待目标；两个signal槽位与符号交替管理轮次。pull barrier后还有dispatch/epilogue同步，保证本轮epilogue发布ready不能越过reset阶段。不能把reset随意移到combine开始，否则慢rank的清零可能擦掉快peer已经发布的新ready。

#### producer完成与consumer读取

第二个线性层的epilogue将结果写入各目标rank的combine buffer后，先做本地epilogue grid sync，再由SM0使用system-release store发布每个目标期待的tag。consumer为选中expert所属rank做system-acquire轮询，非路由lane不等待；满足后才用TMA取combine数据，逐top-k以FP32寄存器累加，再写输出。

workspace cleanup仍经原dispatch/epilogue同步及跨rankbarrier。本次不改数据layout、计数空间和barrier数量。只在SM0每rank槽位多一次清零store，而不是host memset整片工作区，也不是新增CPU同步。

### 调用逻辑

```text
CUDA Graph replay → sm100_{fp8_fp4,bf16}_mega_moe_impl
  ├─ dispatch计算route/count并写source index
  ├─ grid_sync → SM0每peer线程
  │    ├─ 本地 combine_ready_grid_idx[peer] = 0（system release）
  │    └─ 向peer公布 own_gridid+1
  ├─ 原nvlink_barrier(kBeforeDispatchPullBarrierTag)
  │    └─ 跨rank release/acquire + 本地grid sync
  └─ dispatch/epilogue rendezvous → pull → Linear1/activation/Linear2
       └─ epilogue写目标rank combine buffer
            ├─ 本地epilogue grid_sync，等待所有结果写入
            ├─ system release发布目标rank的tag
            └─ consumer按route所属rank等待ready == own_gridid+1
                 └─ system acquire → TMA读结果 → FP32 top-k累加 → 输出
```

### 证据与实验

代码锚点：`impls/sm100_fp8_fp4_mega_moe.cuh` L390-425、969、1364-1437；BF16对应L349-385、1185-1225；`comm/barrier.cuh` L34-93；`layout/mega_moe.cuh` L54-76。当前diff没有新增测试源码。

| 作者报告 | 可得结论与缺口 |
| --- | --- |
| FP8 | vLLM adapter、8×B300 ranks，input staging、不均匀/空source ranks和changed-input graph replay；每rank3测试通过 |
| BF16 | 2×B300 standalone，balanced/unequal/empty；eager前后通过，修前graph失败，修后每case12次changing-input replay与eager精确相同 |
| FP4 | 与FP8共享被修改kernel，但描述没有独立FP4权重完整测试矩阵；不能把FP8报告当FP4已测 |
| 尚缺 | 模型名、hidden/expert/top-k/token shape、CUDA/driver版本、互连拓扑、测试脚本固定SHA、长时间replay和性能回归 |

读到的是代码和作者测试摘要，没有本机GPU复现，也没有独立质量benchmark。没有原始技术图片可下载，本条使用调用图说明已核路径。

### 适用性与局限

直接适用条件是调用这两份SM100 MegaMoE实现、复用其workspace并做CUDA Graph replay。DeepSeek以及共享MegaMoE路径的Kimi/GLM可能受益，但模型名称本身不证明会选中此kernel；必须跟踪dispatch。它不直接改变P→D KV传输，也不能外推到RDMA跨节点DeepEP或其他SM90实现。

与 [[agent/research/inference/kernel计算/稀疏MLA共享内存复用与跨warp同步|MLA scratch同步]] 的联系在于复用前必须结束旧生命周期，但本条发生在多rank全局工作区的轮次tag，而非warp间共享内存。与 [[agent/research/inference/传输通讯/NIXL barrier 的 PUT 完成语义与状态复用|NIXL状态复用]] 同样需要分清“观察到值”与“本轮完成”。

### 待验证

- 使用改变输入、route和token count的replay而不是同输入重复，加入空rank与未被路由peer，检查是否误读上一轮结果。
- 在固定SHA上补FP4、长循环、不同rank数、graph capture/replay和eager交错测试；记录输出误差及正确失败行为。
- 核对workspace是否被多个并发graph/stream共享；本patch不建立并发复用隔离，不能把顺序replay修复当通用并发安全。
- 固定目标模型引擎版本确认实际kernel选择，量出多出的reset stores和barrier协议的性能影响，避免宣称免费加速。

### 可追溯证据
- [code_verified] reset在旧pull barrier前；producer写回接收方tag，consumer acquire后才读combine结果。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/7e924a8c4be7458d5f18175bf00da8644be17c04/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh#L390)，锚点：L390-425 reset/pull barrier；L969 epilogue rendezvous；L1364-1437 ready/wait/TMA
- [code_verified] BF16同步修复，原system release/acquire和交替barrier计数保留，不新增host同步。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/7e924a8c4be7458d5f18175bf00da8644be17c04/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe.cuh#L349)，锚点：L349-385及L1185-1225；comm/barrier.cuh全文；layout/mega_moe.cuh L54-76
- [author_reported] FP8 8B300每rank3测试；BF16 2B300 changing-input 12replay/case匹配eager；FP4独立矩阵、完整shape/software和性能缺失。：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/451)，锚点：Validation完整描述

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-a1b5e715239269c3de:end -->
