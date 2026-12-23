# MoE通信缓冲区的SP容量与Graph分桶

<!-- fetch-tech:evidence-35858c4494891a9682:begin -->
## 2026-11-13 · [Bugfix][DeepEPv2] Fix ElasticBuffer over-allocated by sp_size× under sequence parallelism

来源：[原文](https://github.com/vllm-project/vllm/pull/59687) | 原始日期：2026-10-01T20:45:49Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-13|2026-11-13]]

### 问题与结论

2026-11-13补读vLLM #59687，原始2026-10-01、11月5日更新，当前open。固定head `66fcba8701cac91aba1b0fcb3b960c3d1cac4fc4`，base `14d3ec2b89385a80829b964dec8d387b0448d6f7`。完整两文件diff、同SHA prepare/finalize全文及all2all构造/manager上下文已核读。

启用sequence parallel时，每个EP rank实际只发本DP batch的一片，但ElasticBuffer仍按完整batch预留。修复把创建容量与运行时dispatch上界统一为每rank口径，同时修复2次幂取整超过真实容量的情况。它提高的是**可供KV使用的内存容量**，没有实测吞吐收益；仅减buffer尺寸而不修dispatch bound会触发DeepEP断言。

### 技术实现

#### 两个容量必须共享同一单位

令M=`moe.max_num_tokens`，s=`moe.moe_parallel_config.sp_size`，每EP rank容量 `C=ceil(M/s)`。`maybe_make_prepare_finalize`同时把C传给manager的`num_max_tokens_per_rank`和`DeepEPV2PrepareAndFinalize.max_tokens_per_rank`。manager把前者保留进ElasticBuffer构造参数与handle cache key。

旧容量M对SP重复预留；在容量主导且线性项占主时，节约比例约为`1-1/s`。固定工作区及其他backend不能直接套这个比例。本次仅DeepEP v2分支改变，既不压缩token数据，也不缩小模型KV cache格式。

#### Graph容量桶与越界检查

固定head用`use_cudagraph = not enforce_eager`决定`do_expand/do_cpu_sync`，所以“graph路径”并不只等于decode：未强制eager时prefill也可能使用该容量规则。类注释的prefill/decode简称不能替代实际条件。

在`do_expand=False`下，有DP metadata时先取CPU已存在的`max(num_tokens_across_dp_cpu)`，再除以SP向上取整得到n；没有metadata则用本地`tokens.shape[0]`。接着取 `B=2^ceil(log2(max(n,1)))`，减少DeepEP JIT形状数。新逻辑先检查`n>C`并报错，再用`min(B,C)`，维持 `n≤bound≤C`。这里没有新增GPU到CPU拷贝，但依赖已有DP metadata准确且各rank一致。

例：M=10240、s=4，C=2560，n=2560的2次幂桶是4096。直接把4096交给按2560分配的buffer会越界；新bound为2560。不能通过clamp掩盖实际n>C，所以检查必须先发生。n=0仍取1的桶，保持参与通信的既有行为。

`max_tokens_per_rank`可选默认None，因此绕过工厂直接实例化的调用不自动获得该保护。`do_expand=True`的eager dispatch不进入新bound检查；它仍使用缩小后的物理buffer，具体输入约束需继续验证。不能概括为所有调用都已有Python越界检查。

#### 异步完成和padding仍按原契约

dispatch保持`async_with_compute_stream=False`并保存每microbatch的handle；receiver如有event先`current_stream_wait()`，再处理真实接收行。未写入的尾行必须按设备端prefix count将topk标为-1，缩小buffer不等于消除了padding。

combine仍要求BF16。非DBO的`finalize_async`在comm stream发起combine，可与shared-expert计算重叠，返回receiver在消费/拷回前等待event；DBO使用原同步combine安排。此PR不改变这些同步点，也不改变expert数学或路由。与 [[agent/research/inference/量化/MoE低延迟dispatch的MXFP8通信与scale布局|低延迟MXFP8通信]] 属于不同DeepEP版本/路径，不能按名称直接混用。

### 调用逻辑

```text
maybe_make_prepare_finalize(moe.use_deepep_v2_kernels)
  ├─ C = ceil(moe.max_num_tokens / sp_size)
  ├─ DeepEPV2All2AllManager.get_handle(num_max_tokens_per_rank=C)
  │    ├─ 首次NCCL group初始化/GIN能力检查
  │    └─ cache.get_or_create(..., ElasticBuffer)  ← 物理容量C
  └─ DeepEPV2PrepareAndFinalize(..., max_tokens_per_rank=C)
       └─ prepare_async() → _do_dispatch()
            ├─ graph模式: DP max → SP分片n → 2次幂桶B
            │    ├─ n>C: ValueError
            │    └─ bound=min(B,C)
            ├─ buffer.dispatch(..., bound) → 保存handle
            └─ receiver()
                 ├─ event.current_stream_wait()（有event时）
                 └─ 屏蔽padding/恢复scale → expert GEMM
                      └─ finalize_async() → buffer.combine()
                           ├─ 非DBO: comm stream异步，可重叠shared expert
                           └─ 返回receiver: wait event → copy output
```

### 证据与实验

代码锚点：`all2all_utils.py` L285-320；`prepare_finalize/deepep_v2.py` L107-131、171-258、261-383、467-522；`distributed/device_communicators/all2all.py` L1202-1294。PR没有新增测试文件，下面硬件/正确性均为作者描述，未在本机运行。

| 项目 | 条件与结论 |
| --- | --- |
| 目标部署 | Kimi-K3，2×a4-highgpu-8g/16×B200，TP4×DP4×EP16，SP4，max model len32768，FP8 KV，无prefix cache；nightly-ac9126e5、DeepEP d4f41e4 |
| 已测mode | `ALLOW_MULTIPLE_REDUCTION=1`、`ALLOW_HYBRID_MODE=0`；不冒充hybrid mode验证 |
| 大buffer，dummy权重 | M16384/gmu0.895/maxseq32：3.56→0.89GiB/GPU，KV338602→493704 tokens；这组约2.67GiB节约不能称真实权重实测 |
| 真实权重 | M4096/gmu0.88/maxseq32：0.89→0.22GiB/GPU，KV581085→620407 tokens，约0.67GiB节约 |
| 正确性样本 | 12 greedy prompts×128 tokens，包含两条约3.3-3.8K输入；token IDs、top20 logprobs相同；1536位置teacher-forced max差0 |
| 必须联合修复 | M10240仅缩buffer触发combine buffer断言；联合cap后graph capture通过 |
| 未解决场景 | M16384/gmu0.88/maxseq256仍超预算；gmu0.895得到KV后仍撞Mamba-block检查；M10240部分配置KV低于模型长度最低需求 |

没有速度、并发稳定性或大规模精度评测；不同配置的KV token数量不要与单纯字节节约混同。2节点的NIC型号/速率、驱动、完整CUDA软件信息和重复运行数未完整给出。没有可用原始技术图片，保留调用图，不绘制伪性能图。

### 适用性与局限

Kimi-K3是直接证据。DeepSeek/GLM若经过同样DeepEP-v2+SP构造链，可检查这类过量预留，但不可把Kimi数值外推。P/D中它可释放P或D rank的通信buffer预算，D侧可能容纳更多KV；不会减少P→D网络字节，也不保证服务吞吐按KV容量增长。

当前生态另有expanded-dispatch移除、EPBuffer API变化等候选，本条只描述固定head的ElasticBuffer实现。较新DeepEP删去公开capacity属性也是显式向adapter传C的动机；升级时必须检查工厂、backend和runtime metadata三方一致，不能只cherry-pick一个文件。

### 待验证

- 覆盖M不能被SP整除、非2次幂C、n=0/1/C/C+1、DP不均衡、MTP/EAGLE/DFlash及graph padding，逐rank核对bound相同。
- 在真实模型hybrid/direct、multiple reduction不同组合下验证容量、显存峰值和graph replay；不能仅依赖“内部分channel向上取整”的描述。
- 检查绕过工厂的直接构造调用以及eager路径，确认容量检查的遗漏边界和DeepEP自身防护。
- 分开测启动可用性、真实权重节约、KV容量、TTFT/ITL/吞吐；记录Mamba状态或其他固定池成为新瓶颈的配置。

### 可追溯证据
- [code_verified] 创建buffer与adapter共享C=ceil(M/SP)，manager缓存使用同容量。：[证据](https://github.com/vllm-project/vllm/blob/66fcba8701cac91aba1b0fcb3b960c3d1cac4fc4/vllm/model_executor/layers/fused_moe/all2all_utils.py#L285)，锚点：L285-320；同SHA distributed/device_communicators/all2all.py L1202-1294
- [code_verified] n>C先报错再cap 2次幂桶；有event时receiver等待；eager/直接构造边界保留。：[证据](https://github.com/vllm-project/vllm/blob/66fcba8701cac91aba1b0fcb3b960c3d1cac4fc4/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_v2.py#L171)，锚点：L171-258 dispatch；L261-383 receiver；L467-522 combine
- [author_reported] 16B200 Kimi TP4-DP4-EP16，2.67GiB是dummy；真实权重M4096约0.67GiB，12prompt正确性，未报告吞吐。：[证据](https://github.com/vllm-project/vllm/pull/59687)，锚点：Validation / All arms / Details

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-35858c4494891a9682:end -->
