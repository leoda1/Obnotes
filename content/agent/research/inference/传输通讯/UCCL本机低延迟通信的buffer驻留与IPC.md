# UCCL本机低延迟通信的buffer驻留与IPC

<!-- fetch-tech:evidence-bc739566814cbf0d0a:begin -->
## 2026-11-19 · [EP] Keep the intranode low-latency RDMA buffer on the device

来源：[原文](https://github.com/uccl-project/uccl/pull/1163) | 原始日期：2026-11-15T10:52:54Z | 状态：merged | 日报：[[agent/research/weekly/2026-Q4#2026-11-19|2026-11-19]]

### 问题与结论

2026-11-19完成归档，接续17日至18日阅读。UCCL #1163原始日期2026-11-15，已合入，固定head `0f8e056f13c6ac2d08aeb8417d7f16448abbadcf`。本机low-latency EP在GPU内存注册探测失败时，scratch可能降级为`cudaMallocHost`。本机路径不启动proxy线程，peer依赖CUDA IPC访问scratch；host buffer没有相应IPC handle，首次dispatch/combine可挂起。

修复在本机、多rank、正数RDMA buffer容量且LL模式下强制device分配，恢复原有IPC可达性。它没有修复NIC注册能力，也没有把所有host staging禁掉：跨机GB10仍保留原fallback。作者提供4卡B300正确性/超时对照，但没有跨机GB10测试和吞吐加速数据。

### 技术实现

Python `Buffer.__init__`在`ep.get_rdma_buffer`存在时先确定`force_device_alloc`。触发条件为`low_latency_mode && num_rdma_bytes>0 && group.size()>1`，若`is_intranode is None`则调用`detect_group_topology(group)`，最终仅intranode设置True。未提供新原生接口的旧extension兼容分支保持原样。

原生`allocate_rdma_buffer_dlpack`在标准CUDA路径上，仅在未强制device、buffer非零、存在NIC且GPU注册探测失败时使用host分配；EFA/DMABUF原本走device，HIP另有分支。scratch通过DLPack交给tensor持有，避开可能分段映射的PyTorch caching allocator，以获得原始分配适用的注册/IPC地址。

`initialize_uccl`仍再次检测实际拓扑并拒绝显式`is_intranode=True`但实际多节点的配置。因此新增判断会多一次`all_gather_object`，不能把整个初始化写成“仅探测一次”。拓扑检查基于OOB IP或hostname和物理GPU映射，不等于已证明NVLink peer可达；`check_nvlink_connections`是另一层检查。

本机也会创建proxy对象，只是不启动其线程。host buffer可通过`set_rdma_buffer`得到本地GPU映射，**本地可访问不等于另一进程可IPC映射**；没有RDMA IPC handle时，`sync`不会建立相应peer地址。强制device分配解决的正是这条远端地址获取链。

分配修复不修改LL完成协议。固定原生dispatch将current compute stream显式传入：非hook模式comm stream先等compute，提交SEND+RECV；同步接口再让compute等comm，异步接口返回event。hook模式在compute stream先发SEND，返回之后可调用的RECV hook；hook与async不能同时启用。Python `EventOverlap`在异步路径保留相关tensor，消费者仍需遵守等待规则。

### 调用逻辑

```text
Buffer.__init__(LL, num_rdma_bytes, group, is_intranode)
  ├─ 新get_rdma_buffer接口存在
  │    ├─ LL + 多rank + 正容量 → 必要时detect_group_topology
  │    └─ ep.get_rdma_buffer(..., force_device_alloc=intranode)
  │         └─ allocate_rdma_buffer_dlpack()
  │              ├─ 本机LL强制device → raw CUDA分配 → DLPack tensor持有
  │              └─ 其他情况 → 保留既有GPU注册探测/host fallback
  ├─ initialize_uccl() → 再校验拓扑 → 创建proxy对象
  │    ├─ intranode → 不启动proxy线程
  │    └─ internode → 配置指针/atomic buffer → start_dual()
  └─ set_rdma_buffer() + sync()
       └─ 交换device IPC handles → cudaIpcOpenMemHandle → peer pointers

low_latency_dispatch(...)
  ├─ 普通模式 → comm等待compute → SEND + RECV
  │    ├─ 同步 → compute等待comm
  │    └─ async → 返回event + 保活tensor → 使用方按约定等待
  └─ recv_hook模式 → compute上SEND → 返回hook
       └─ 调用hook → RECV阶段完成；不能同时开启async
```

### 证据与实验

完整两个文件diff已读，并沿固定SHA读取`ep/bench/buffer.py`、`ep/bench/utils.py`和`ep/src/uccl_ep.cc`。Python入口为[buffer.py L138](https://github.com/uccl-project/uccl/blob/0f8e056f13c6ac2d08aeb8417d7f16448abbadcf/ep/bench/buffer.py#L138)；原生分配L293起，LL dispatch L1323起，IPC sync L1969起，`set_rdma_buffer` L2018起。拓扑与proxy启动在utils.py L599起。

作者手工对照：单节点4张B300 SXM/NVLink，main `46ee660a`，未启用`USE_DMABUF`、未加载`nvidia-peermem`。旧路径scratch在CPU，单次LL dispatch+combine超过120s未返回；包装分配入口强制device后，256/512/1024 tokens/rank各3轮，hidden7168、top8/256 experts、default/dedup、BF16/FP8，recv_count匹配且combine输出`calc_diff=0`。这是EP微测，没有全模型prompt/response长度或P/D集群实验。

同机分支的CI形状测试为32 tokens、hidden7168、top8/16 experts、4 ranks、不显式传is_intranode，4 ranks均通过；main超时。CPU stub核7种gate场景、两项wrapper兼容测试。atomic buffer仍可host fallback，不能把scratch结论推广到所有buffer。跨机/GB10未测；本Mac未执行这些外部测试。该PR无适合下载的关键原图，以调用图表达地址和完成关系。

### 适用性与局限

面向NVIDIA多GPU MoE decode的LL EP；DeepSeek/Kimi/GLM若通过此UCCL wrapper使用该路径，可将它列为集成前置检查，尚不是三模型实测。对PD系统，EP token交换与P到D的KV复制是不同通路，不能直接说“修好KV传输”。HT、单rank、零容量和旧extension分支不能据此保证全部覆盖。

已额外核读后续UCCL #1168七文件diff，19日采集确认已合入：它从CXI和verbs proxy退出路径删除对借用scratch的释放，让DLPack tensor保持单一释放所有权。#1163解决驻留位置，#1168解决生命周期；二者不能互相替代。#1168作者报告GH200/CXI验证，仍不覆盖其他GPU/NIC、HIP和pinned-host NIC流量，本轮未复现。关联[[agent/research/inference/传输通讯/MoE预填充的缓冲复用与TMA通信|MoE预填充缓冲复用]]和[[agent/research/inference/调度与系统/MoE通信缓冲区的SP容量与Graph分桶|SP容量与Graph分桶]]。

### 待验证

- 在相同B300配置固定版本重跑default/dedup、BF16/FP8、sync/async/hook，检测超时、数据正确性与退出清理。
- 补GB10跨机host-staged、GPU可注册/不可注册、DMABUF及拓扑误配置矩阵，保留NIC/驱动/库版本。
- 核对初始化重复探测成本与所有rank参数一致性；把本地映射、IPC peer地址、NIC注册三种可达性分别记录。
- 组合#1168验证多次创建/销毁、CXI/verbs退出无double free；监测完成事件之前tensor是否仍被持有。

### 可追溯证据
- [code_verified] 仅新接口的本机LL、多rank、正容量分支强制device分配，旧extension兼容分支不改。：[证据](https://github.com/uccl-project/uccl/blob/0f8e056f13c6ac2d08aeb8417d7f16448abbadcf/ep/bench/buffer.py)，锚点：Buffer.__init__ L138-158，initialize_uccl及set_rdma_buffer接线
- [code_verified] device分配恢复IPC，未更改sync/async/recv hook完成协议；本地host映射不等于peer IPC可达。：[证据](https://github.com/uccl-project/uccl/blob/0f8e056f13c6ac2d08aeb8417d7f16448abbadcf/ep/src/uccl_ep.cc)，锚点：allocate_rdma_buffer_dlpack L293起；dispatch L1323起；IPC sync L1969起
- [author_reported] 作者无DMABUF/peermem环境下旧路径超120秒、新device路径正确性通过；没有跨机/GB10实验。：[证据](https://github.com/uccl-project/uccl/pull/1163)，锚点：How Has This Been Tested；4 B300 SXM，main46ee660a
- [code_verified] 后续已合入修复移除proxy对borrowed scratch的free，放置类型与单一所有权是独立约束。：[证据](https://github.com/uccl-project/uccl/blob/271ff6e82ab6c22196b1df25f36e867d429aaa96/ep/src/proxy.cpp)，锚点：Proxy::destroy，PR1168完整7文件diff

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-bc739566814cbf0d0a:end -->
