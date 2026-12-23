# GLM-5.3-Flash NVFP4 TP4 step program

<!-- fetch-tech:evidence-81945dab0c6d232cd6:begin -->
## 2026-11-02 · [None][feat] ModelingV2: GLM-5.3-Flash-NVFP4 on sm_10x (B200, GB300), tp4 with MTP

来源：[原文](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) | 原始日期：2026-10-26T11:04:30Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-02|2026-11-02]]

### 问题与结论

TensorRT-LLM PR #21019 的固定 head `72beecd79beef51622bc00e5066013b1adebc920` 增加了 GLM-5.3-Flash-NVFP4 的 ModelingV2 目标，面向 NVIDIA sm_100a/sm_103a、TP4 单节点。它把 45 层混合 KDA + DSA/MLA、mHC、NVFP4 MoE、BF16 sparse cache、MTP-Eagle 和通信/调度逻辑集中到一个 C++ step program 中；这是模型结构、kernel 计算、量化和调度的联合实现，不是只换一个 GEMM dtype。

PR 在增量采集后移动过 head，本次已重新登记并重新 inspect；下文只引用固定 head `72be...` 的上下文。该目标明确不支持 KV pool rebalancing 和 disaggregated serving，因此它是单节点 TP4 的高性能目标，不能写成已完成 P/D 分离支持。

### 技术实现

路由先检查 `Glm5NextForConditionalGeneration` 的文本配置形状 `(45, 4096, 288, 1536)`、NVFP4 权重、sm_100/103、world size=TP=4、PP=1、CP=1、attention DP 关闭，以及 MoE `tp4` 或 `ep4` 两种布局。KV cache 被目标重解释为 BF16 latent pool；稀疏层 INDEX_KEY 采用 288 values/token 的页面布局，128-token page 中包含 pool keys 与两组 `[k | gate]` 行。KDA recurrent state、conv window 和 MTP 的 replay records 由 V2 cache manager 提供。

GLM 结构在固定 `modeling.py`/`step.h` 中写得很清楚：34 个 KDA linear-attention 层，11 个 pool-compressed DSA/MLA 层；routed experts 为 288 个、top-8、共享 expert；主 MLP/MoE 使用 NVFP4，attention/router/shared expert/MTP 使用 BF16。注意力和 sparse index 仍是 BF16，并不是把 KV cache 全部 NVFP4 化。

通信有两级：小消息使用 IPC 映射的 peer memory + device epoch 的 Lamport all-reduce，超过容量或其他大 collective 走 NCCL；大 prefill 还通过 sequence-parallel peer buffers 做 reduce-scatter/all-gather。C++ step 为 decode 建立 side stream 跑 MLA indexer，并用 event 与主 stream fork/join；第三条 prefetch stream 做 MoE 权重 L2 prefetch。CUDA extension 按内容、架构、CUTLASS、Torch/CUDA 版本做 cache，首次真正读取 launcher/constant 时编译，import 路由本身不编译。

MTP 是目标内部的一次 step-program 调用：head 在 vocabulary shard 上采样，严格接受或按 force 参数接受 draft，写 accepted/drafts/next tokens，再沿 MTP layer 做最多三步链式 draft。MTP 的 KDA replay records 保存在 runtime slot 中，挂起请求恢复时按 `S = decay * S + k u^T` 重放并推进 conv window。

### 调用逻辑

```text
TensorRT-LLM executor admission
  └─ glm5_next.routing.route()
       ├─ 校验 shape/NVFP4/sm_10x/tp4/MoE layout/KV dtype
       └─ ModelingV2Glm53FlashNvfp4Sm10xTp4
            ├─ V2 cache manager → BF16 latent pages + 288-value INDEX_KEY + KDA slots
            ├─ PrefillTarget → host-built KDA/index/attention work lists
            │    ├─ step_meta() → device StepIn
            │    ├─ GlmStep.forward(current stream)
            │    │    ├─ KDA or sparse MLA layers
            │    │    ├─ NVFP4 MLP/MoE grouped GEMM
            │    │    ├─ side stream → MLA indexer/selection → event join
            │    │    └─ Lamport peer-memory all-reduce；大消息 → NCCL
            │    └─ sequence-parallel prefill 的 peer-buffer exchange
            └─ DecodeTarget → 每 batch size 捕获 CUDA Graph
                 └─ MTPStepWorker（可选）
                      ├─ step program 计算 head + verify
                      ├─ KDA replay / accepted bookkeeping
                      └─ MTP pass 2/3 → drafts → sampler
```

上图中的函数名、streams 和 buffer 角色均来自固定 `modeling.py`、`kernels/comm.py`、`kernels/_lib.py`、`kernels/csrc/step.h/.cpp`。图中“host-built work lists”只适用于 eager/prefill；decode 由设备 buffer 和 CUDA Graph replay 保持稳定输入。

### 证据与实验

固定代码证据：`routing.py` 约 24-137 行；`modeling.py` 固定 head 的模块说明、`_Pools`、`PrefillTarget`、`DecodeTarget`、`MTPStepWorker`；`kernels/comm.py` 约 3-75 行；`kernels/_lib.py` 约 3-161 行；`kernels/csrc/step.h` 的 `ModelConfig`/`StepIn`/`GlmStep` 声明；`step.cpp` 的缓冲分配、side/prefetch stream 和 MTP pass 实现。

作者报告的测试条件：4x B200 与单个 4-GPU GB300 tray，源码构建，分别使用 sm_100-real/sm_103-real；固定 head 的 CPU 单元测试组为 385 通过但有两个 claims 测试失败，GLM contracts 64 通过，cache manager/MLA 相关 859 通过。准确率 gate 在 B200 TP4/TP4-EP4 为 92.42/92.19，GB300 为 93.03/92.99，参考 93.52、阈值 90.32。报告还给出 160K context、8192 output、MTP3 的 0.857 ms/token（B200）和 0.819 ms/token（GB300），以及 64 并发 GSM8K；这些均为作者报告，不是 Mac 复现。

量化与性能必须一起看：主 NVFP4 是 W4A4 routed experts/dense MLP，latent cache 仍 BF16；稀疏 attention 选择最多 512 个 pool、每 pool 4 token。step program 的自定义 all-reduce 有 1024-token 级容量，超过容量转 NCCL。代码还记录 32-bit epoch wrap、Gumbel sampling、短 context over long cache 等曾经的 bug 与修复，说明长期服务的状态计数和边界条件与单步 kernel 同样重要。

### 适用性与局限

对 GLM 目标模型，这是今日最直接的固定代码证据。对 DeepSeek/Kimi，mHC、MLA/DSA、NVFP4 GEMM 和 Lamport peer-memory 机制有可迁移部分，但 KDA replay、INDEX_KEY 288-row layout、45-layer shape、MTP contract 都是 GLM-specific，不能复制配置就宣称兼容。

对 P/D 分离，当前明确的负面证据是 target `routing.py`/PR 描述拒绝 disaggregated serving 和 KV pool rebalancing；即使 runtime 有 NIXL/Mooncake，也不能把单节点 TP4 的 step graph 当作 P/D worker。要做 P/D，至少要定义 BF16 latent、INDEX_KEY、KDA recurrent/conv/replay state 的跨 worker 一致性和生命周期。

sm_100a/sm_103a 的 tcgen05/TMA 与 JIT toolchain 限制很强，Mac 只能读代码。真实生产还需核对 CUDA graph 下 side stream event、IPC peer-memory 生命周期、NCCL fallback、动态 batch 与 prefix reuse 的组合。

### 待验证

- 在 B200/GB300 固定环境跑 prefill/decode 分阶段 trace，拆出 KDA、indexer、sparse MLA、NVFP4 MoE、Lamport/NCCL 和 MTP 的时间。
- 读取 GLM-5.3 checkpoint 的实际 config/weight manifest，逐层确认 34/11 attention 分布、NVFP4 scales 和 BF16 cache layout。
- 为 P/D 分离单独设计 state handoff：latent page、INDEX_KEY page、KDA state、conv window、replay records 需要分别定义版本和完成语义。
- 核对 tokenization cache 的特殊 token fallback、epoch wrap 和请求 admission 错误在长时间服务中的可观测性；不要只看 GSM8K gate。

### 可追溯证据
- [code_verified] Target routing requires GLM shape, NVFP4, sm_100/103, TP4 one-node layouts, BF16 KV cache and bounded batch/speculation settings.：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/72beecd79beef51622bc00e5066013b1adebc920/tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/routing.py)，锚点：route(), lines 24-137
- [code_verified] IPC peer buffers, Lamport epochs, sequence-parallel flags and NCCL fallback are wired into the target communication state.：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/72beecd79beef51622bc00e5066013b1adebc920/tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/kernels/comm.py)，锚点：Collectives.__init__, lines 3-75
- [code_verified] The step program declares mixed KDA/MLA layers, BF16/NVFP4 weight formats, runtime pools, MTP and multiple CUDA communication streams.：[证据](https://github.com/NVIDIA/TensorRT-LLM/blob/72beecd79beef51622bc00e5066013b1adebc920/tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/kernels/csrc/step.h)，锚点：ModelConfig, StepIn, GlmStep declarations

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-81945dab0c6d232cd6:end -->
