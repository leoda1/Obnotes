# HybridEP combine的全局token分组与元数据预取

<!-- fetch-tech:evidence-6b364ad8627fd6c5d9:begin -->
## 2026-12-13 · [HybridEP] Assign combine token groups to blocks by their global id

来源：[原文](https://github.com/deepseek-ai/DeepEP/pull/855) | 原始日期：2026-12-10T23:05:55Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-13|2026-12-13]]

### 问题与结论

2026-12-13 补读 DeepEP #855，原始 2026-12-10，状态 open。head `35f25e39af9862ede0bb4d5fd7824e9faec1ae9c`，base `95acda3a8d3c8a278fdfca293473a7f1887f593b`。阅读实际 diff、性能表及固定 backend 上下文，包含 combine 两类 warp group 与 unpermute G2S。

每 chunk 默认 64 tokens、每 group 4 tokens，得到 G=16 组。旧分配每个 chunk 从 blockIdx.x 开始以 N 为步长，默认 N=24 时后八个 blocks 始终没有工作。补丁按全局 group ID 对 N 取模分配，使额外 blocks 能处理后续 chunk。第二个提交将下一目的 token 的元数据加载与当前 token 的 TMA/mbarrier 工作重叠。

### 技术实现

令 c 为 chunk ID，b 为 block ID，G 为每 chunk 的 token groups，N 为 combine blocks。计算 offset=(c×G) mod N，局部分组起点 j0=(b-offset+N) mod N，随后 j=j0+kN 且 j<G。由此 (c×G+j) mod N=b。G2S producer 和 reduction consumer 使用同一规则与顺序，保持已有 stage 配对及 FP32 reduction 路径。

unpermute_G2S_warp_group_device_function 使用寄存器 next_dense_to_expert_map 缓存下一 token 的 map row，在当前行处理之前发起下一行读取，边界由 j+warp_size<num_tokens 保护。对于16字节、四个 int32 均为 -1 的 map unit，使用一次空组判断跳过逐元素扫描。较小 load 类型继续原有处理。

有效 expert row 的载入仍需等待 consumer mbarrier，再发起 cp_async_bulk 到 shared stage，以 transaction barrier 跟踪完成。token-drop 的全空行保留零填 dummy 与 arrive 协议，避免 reduction 消费陈旧 shared 数据。该优化可能改变寄存器占用与 occupancy，需要按 hidden、local experts 和 blocks 联合调参。

### 调用逻辑

```text
combine_with_unpermute(fuse_unpermute_combine=True)
  ├─ combine 的 inter_node_G2S_warp_group_device_function
  │    └─ global-group modulo N → 等待 stage 可写 → 搬运 token
  ├─ inter_node_red_warp_group_device_function
  │    └─ 同一 group 顺序 → 等待数据就绪 → FP32 reduction
  └─ unpermute_G2S_warp_group_device_function
       ├─ 预读首个 map row，循环中预取下一 row
       ├─ 跳过全 -1 的16字节单元
       ├─ 有效 expert → 等 consumer mbarrier → cp_async_bulk → producer 完成通知
       └─ 全 token-drop → 写零 dummy → barrier arrive → reduction 消费
```

### 证据与实验

backend 固定版本的 G2S 约3147行、reduction 约3494行体现一致分配，3848–3884行体现首行与下一行预取，3931–3948行体现空组判断、consumer wait 与异步搬运。已核对 token-drop dummy 的零填及 barrier 分支。

作者数据为一台8×B200、BF16、384 experts、top-8、每 rank 48 local experts、均匀随机路由。hidden=2304、每 rank 16384 tokens，默认24 combine blocks 时 fused wall median 1.558→1.128 ms，减少约27.6%。同条件 hidden=4608、8192 tokens 为0.934→0.713 ms。表中非默认 block 行还设置 num_blocks_unpermute=108，不能仅归因 block 数变化。

前两张表针对第一个提交。两个提交共同作用下，默认24 blocks、hidden2304、16384 tokens 的独立表报告 forward 1.61→1.15 ms，dispatch backward 的 combine 1.94→1.46 ms。FP8 默认测试 hidden7168、4096 tokens、8 local experts、8 ranks，第一提交 fused call 570.2→533.4 us。不同精度、shape、表格不能拼成同一收益。

作者报告三套测试在8进程通过，相关结果逐行检查零 mismatch。多节点 inter-node RDMA warps 没有运行，端到端模型服务也未测量。函数名含 inter_node 并不构成跨机性能证据。Mac 上仅核验代码与表格。PR 提供文本表与字符示意，无需下载的原始位图。

### 适用性与局限

DeepSeek/Kimi/GLM 的 MoE 路径若采用 HybridEP combine，可评估该分配与预取方案，实际模型集成尚未确认。P/D 都可能执行 MoE，收益受 token 数及 EP routing 分布影响，低 batch decode 和偏斜路由需独立测试。KV handoff 的传输仍是另一条路径。相关完成语义可参阅 [[agent/research/inference/传输通讯/Hybrid EP低负载通道的完成信号|Hybrid EP低负载完成信号]]。

### 待验证

对照 chunk 数、G/N、长尾专家负载和 token-drop 组合，验证 producer/consumer 顺序与 stage parity。使用目标 serving 的真实 token 分布采集寄存器、occupancy、HBM 与 barrier stall，补多节点 RDMA、通信计算重叠、TTFT/TPOT 的端到端结果。

### 可追溯证据
- [code_verified] producer/consumer 共享全局 token-group 分配：[证据](https://github.com/deepseek-ai/DeepEP/blob/35f25e39af9862ede0bb4d5fd7824e9faec1ae9c/csrc/hybrid_ep/backend/hybrid_ep_backend.cuh)，锚点：inter_node_G2S / inter_node_red, L3147/L3494
- [code_verified] 元数据预取、空单元跳过、barrier 与 cp_async_bulk：[证据](https://github.com/deepseek-ai/DeepEP/blob/35f25e39af9862ede0bb4d5fd7824e9faec1ae9c/csrc/hybrid_ep/backend/hybrid_ep_backend.cuh)，锚点：L3848-L3948
- [author_reported] 8×B200 单节点表格，默认24 blocks 1.558→1.128ms，跨节点未测：[证据](https://github.com/deepseek-ai/DeepEP/pull/855)，锚点：Performance / Testing

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-6b364ad8627fd6c5d9:end -->
