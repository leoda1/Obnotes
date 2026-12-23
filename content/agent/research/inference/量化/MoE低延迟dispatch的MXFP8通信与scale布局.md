# MoE低延迟dispatch的MXFP8通信与scale布局

<!-- fetch-tech:evidence-5db619b459387e6728:begin -->
## 2026-11-12 · [HybridEP] Support MXFP8 low latency mode dispatch

来源：[原文](https://github.com/deepseek-ai/DeepEP/pull/823) | 原始日期：2026-11-10T16:09:36Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-12|2026-11-12]]

### 问题与结论

DeepEP #823（2026-11-10创建）当前open，固定head `129a46e74b48070ef825b44e437437e46bda3ac9`，base `4e890fd19a3a52f23cc7bd38a0d9b0b1276f70d6`。已读6文件完整diff、固定Python/C++ binding和dispatch kernel上下文及255行新测试。

低延迟dispatch将BF16 activations在发送端直接编码为MXFP8，接收后形成grouped GEMM可用的values/UE8M0 scale布局，省掉“先传BF16再量化”的一次遍历。**这是expert-parallel token dispatch，不是P→D KV cache量化。** combine仍使用BF16，报告计时不包含expert GEMMs，没有DeepSeek/Kimi/GLM完整模型质量或服务吞吐实测。

与 [[agent/research/inference/传输通讯/MoE预填充的缓冲复用与TMA通信|MoE prefill通信]] 对照：本条针对low-latency dispatch的payload和scale，不能把两种协议及数据类型收益相加。

### 技术实现

#### 32值块与特殊值

`cvt_warp_bf16_to_mxfp8`每lane读8个BF16，四邻lane用xor1/xor2求32值amax。由`amax / 448`通过UE8M0向上舍入获得二次幂scale，无global scale。将值乘逆scale并clamp到[-448,448]再转E4M3。正常有限值可概念化为`q=E4M3(x/s)`，`s=2^ceil(log2(amax/448))`；零/非正规/NaN/inf必须看编码分支，不能盲套公式。

源码以`fmaxf`忽略混合block中的NaN；全NaN block scale byte=255。clamp会把NaN以及inf×0编码成+448；有infinity的block中其他有限值变零。这里描述编码行为，不宣称非有限输入被“修复”。本次测试oracle是FlashInfer grouped quantizer相同contract，不是原始BF16模型输出无损。

#### wire和接收layout

hidden为H时，量化payload为`H+H/32`字节，BF16为2H，忽略header的比例33/64≈51.56%。每条实际message还包含16B source/reserved header，因此“网络字节减半”只是近似，不包括协议、fan-out、count消息等。

values保持连续`[E_local, capacity, H]` E4M3；capacity=`num_ranks * num_max_dispatch_tokens_per_rank`。scale物理`[E_local,ceil(capacity/128),H/128,32,4,4]`，返回permute view为`[32,4,ceil(capacity/128),4,H/128,E_local]`、uint8 UE8M0。该布局复用NVFP4 scale swizzle，但MXFP8 values没有NVFP4的permute，分组为32而不是16。只有received rows初始化，消费必须使用GPU recv_count。

kernel先每token编码发送buffer、线程barrier后按expert目标发IBGDA PUT或P2P拷贝。发送计数通过既有finish counter和release store/AMO发布；receiver acquire等待count，再pack values和swizzled scales。原provider的ordering依赖仍存在，本PR未重写RDMA完成协议。

#### API、stream和兼容性

需显式`use_fp8=False,use_mxfp8=True`，因为use_fp8默认True；禁止与NVFP4、round_scale、旧UE8M0选项、x_global_scale组合。host guard要求SM100+，但只有少数编译hidden规格，不能从major>=10推出任意shape都支持；capacity仍需4对齐。

当前Python签名没有keyword-only `*`：`use_mxfp8`插在旧`async_finish/return_recv_hook`之前，使用尾部位置参数的旧调用会错位。此前摘要中的“keyword-only”不适用于这份head。

普通模式先让comm stream等待compute；同步模式返回前再令compute等待comm。async返回EventOverlap并持有相关tensor，调用方消费前需wait；hook模式在当前compute stream只先launch SEND，必须调用hook执行RECV，且不能同时async。两套low-latency内部buffer轮换的既有约束不变，不能无限保留在飞结果。

### 调用逻辑

```text
Buffer.low_latency_dispatch(use_fp8=False, use_mxfp8=True)
  └─ C++ Buffer::low_latency_dispatch
       ├─ 校验mode/device/shape -> 选择双buffer -> 配stream依赖
       ├─ 分配E4M3 values与UE8M0 scale view
       └─ internode_ll::dispatch SEND
            ├─ cvt_warp_bf16_to_mxfp8（四lane/32值）
            ├─ block barrier -> P2P copy / IBGDA PUT
            └─ 计数发布 -> RECV acquire等待 -> pack values/scales
                 ├─ sync: compute等待comm
                 ├─ async: event.current_stream_wait()后消费
                 └─ hook: 调用recv hook才执行接收
                      └─ 下游MXFP8 GEMM（本PR计时未含）-> BF16 combine
```

固定源码：`buffer.py` L640-752；`deep_ep.cpp` L1245-1409；`internode_ll.cu` L196-239量化、L278-296消息、L390-435发送、L481-627接收。测试中没有运行expert GEMM，反量化后combine仅验证数据契约。

### 证据与实验

作者测试涵盖单SM100、同机2×GB200 NVLink、跨2节点各1rank的GB200 RDMA且disable NVLink；hidden2048/7168/8192、uneven/skewed/empty/特殊值、sync/async/hook/graph。比较前根据global token id排序，防止到达顺序差异误判；values/scale bytes及反量化combine与“BF16 dispatch + FlashInfer mxfp8_grouped_quantize”逐位对照。topk_weights测试只在P2P路径，kernel明确拒绝RDMA non-P2P携带它。

性能均作者报告：2rank、128expert、top8、GB200，locked clocks，7组交错baseline/fused进程对取median，最慢rank计时；baseline先BF16 dispatch再量化，combine BF16，不含expert GEMM。未列NIC型号、链路速率、完整软件版本和业务prompt，保留未知。

| 链路 / H / tokens每rank | dispatch+quantize us | 加BF16 combine us |
| --- | --- | --- |
| NVLink / 7168 / 64 | 34.1→25.1，1.36x | 58.9→50.0，1.18x |
| NVLink / 8192 / 128 | 50.5→31.7，1.59x | 85.6→67.0，1.28x |
| RDMA / 7168 / 64 | 498.6→356.3，1.40x | 1248.2→852.2，1.46x |
| RDMA / 8192 / 128 | 1442.2→706.2，2.04x | 2958.8→2121.2，1.40x |

各ratio是每对ratio的median，未必等于表中两median相除。已有200个kernel指令序列不变（assert行号/地址immediate例外）为作者SASS报告，本次未编译核实。SM90能编译文件但MXFP8实例会assert，不是Hopper支持。

### 适用性与局限

可供目标MoE模型的D侧EP研究，但实际router/hidden/expert布局、接收GEMM是否能消费该swizzle以及量化质量需要单独核验。payload减少不会自动压缩attention KV、KDA状态或PD handoff。H3不是此API的直接模型目标。

两个rank的microbenchmark不能代表wide EP规模。异步输出生命周期、topk_weights的P2P限制以及参数插入的兼容风险都应先处理。本Mac没有运行GPU或外部仓库代码。PR无可用关键技术图片，使用真实源码图和作者原表，不生成性能图。

### 待验证

- 固定目标模型在更多EP ranks验证实际MXFP8 expert GEMM接线、质量和TPOT/P99，按dispatch/quantize/GEMM/combine分账。
- 列出尾部位置参数调用并改用显式关键字；覆盖默认use_fp8、hook忘记接收、stream跨越和双buffer复用。
- 明确非有限值容忍策略，验证zero/tiny/NaN/inf block与未初始化padding不会泄入GEMM。
- 补网络型号/driver/NVSHMEM版本、rank拓扑与真实GPU复现；追踪合入和正式发布状态。

### 可追溯证据
- [code_verified] 四lane编码32值E4M3/UE8M0；message仍有16B header，receiver使用swizzle；non-P2P topk_weights不支持。：[证据](https://github.com/deepseek-ai/DeepEP/blob/129a46e74b48070ef825b44e437437e46bda3ac9/csrc/kernels/internode_ll.cu#L196)，锚点：L196-239量化；L278-296消息；L390-435发送；L481-627计数/接收scale
- [code_verified] SM100+/mode检查与capacity限制；async持tensor，hook只先发送；Python新增非keyword-only参数可能使旧位置调用错位。：[证据](https://github.com/deepseek-ai/DeepEP/blob/129a46e74b48070ef825b44e437437e46bda3ac9/csrc/deep_ep.cpp#L1245)，锚点：L1245-1409 binding与stream/hook；buffer.py L640-752
- [code_verified] 按有效received rows比较相同量化reference，不等于原BF16模型无损；topk_weights只测P2P。：[证据](https://github.com/deepseek-ai/DeepEP/blob/129a46e74b48070ef825b44e437437e46bda3ac9/tests/test_low_latency_mxfp8.py)，锚点：完整255行reference quantizer、global-id排序、特殊值、graph/hook测试
- [author_reported] 作者RDMA/NVLink计时不含expert GEMMs，combine BF16；缺完整网络型号/软件栈/模型质量，未本机复现。：[证据](https://github.com/deepseek-ai/DeepEP/pull/823)，锚点：Tests / Performance，2 ranks GB200/128 experts/top8/7 alternating pairs

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-5db619b459387e6728:end -->
