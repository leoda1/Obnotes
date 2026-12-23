# Dense MLA的NVFP4 KV cache与FlashInfer Cake decode

<!-- fetch-tech:evidence-9fe71fb26474c5651d:begin -->
## 2026-11-10 · [Attention][MLA] Add NVFP4 KV cache for dense MLA with FlashInfer Cake decode

来源：[原文](https://github.com/vllm-project/vllm/pull/63203) | 原始日期：2026-10-22T20:56:46Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-10|2026-11-10]]

### 问题与结论

vLLM #63203 当前为 open，固定 head `b7f24bccf992ebe90edd61c578be578580ee1f34`，原始创建时间 2026-10-22。它增加 `--kv-cache-dtype nvfp4` 的 dense MLA 路径，目标为 DeepSeek-V3.x 和 Kimi-K3，接入 FlashInfer Cake NVFP4 MLA decode。

该 cache 每 token 每层 352 B：512 latent/NoPE 维为 NVFP4，64 RoPE 维为 FP8，另带 32 B E4M3 NoPE block scales；相对 FP8 MLA 的 576 B/token，容量降为约 61.1%。但这是一个有明确依赖和负面结果的 open feature：要求 FlashInfer 0.7.4+、Cake experimental sources、CUDA 13.4+ JIT toolkit、SM100/SM103、BF16 activation 与 dense MLA geometry。小 batch/短 context 的 Cake decode 可能慢于 FP8，长 context 才更容易得到收益；DeepSeek 长上下文结果有 GraphWalks/MRCR 下降，不能只引用容量和吞吐数字。

### 技术实现

写入路径在 `concat_and_cache_mla` 中将 latent 与 RoPE 送入专用 NVFP4 cache writer。dense `nvfp4` 与原 `nvfp4_ds_mla` 共用 352 B/token 的物理布局，但 dense 路径额外使用全局 `k_scale`：写入前用 `x/k_scale`，NoPE 每 16 个值再计算 E4M3 block scale，RoPE 直接写 E4M3。dense scale bytes 按 plain order 存储；DSA 的 `nvfp4_ds_mla` scale permutation 仍保留。

读取/Prefill 路径通过 `cp_gather_and_upconvert_nvfp4_kv_cache` 把 paged cache 解码到 BF16 workspace，dense `nvfp4` 读取 NoPE scale 和 RoPE 后统一乘回 `k_scale`。Kimi-K3 的 NVFP4 RoPE layer 不能直接复用 fused fp8 epilogue：`_insert_nvfp4_latent` 先用 FP32 cos/sin 对 q_pe/k_pe 做 rotary，再调用 `concat_and_cache_mla(..., "nvfp4", self._k_scale)`。

Decode 的 `cake_nvfp4_mla_decode` 先按行把 BF16 query 量化为 NVFP4 NoPE、FP8 RoPE 和 query scales；从 cache zero-copy 拆出 `ckv`、`kpe`、`ckv_sf`，再调用 Cake paged decode。DCP 传 `cp_world/cp_rank/kv_len_global`，spec decode 使用 packed `cum_seq_lens_q`，CUDA Graph capture 复用计划的 max sequence length。vLLM 在支持检查阶段拒绝旧 FlashInfer、缺少 source、旧 CUDA toolkit、非 SM100/103 或错误 head geometry，而不是等到 kernel 首次失败。

### 调用逻辑

```text
KimiK3 / DeepSeek dense MLA prefill or decode
  ├─ kv_c_normed, k_pe, q_pe
  ├─ kv_cache_dtype == nvfp4
  │    ├─ _insert_nvfp4_latent()
  │    │    ├─ rotary_embedding(q_pe, k_pe, FP32 cos/sin) on RoPE layers
  │    │    └─ concat_and_cache_mla(..., "nvfp4", k_scale)
  │    │         └─ NVFP4 NoPE + FP8 RoPE + E4M3 scale bytes
  │    └─ prefill: fp8/bf16 query path or decode query concat
  └─ FlashInferMLAImpl.forward_mqa()
       └─ cake_nvfp4_mla_decode()
            ├─ quantize_mla_nvfp4_query(BF16 Q → Q4/Qscale/RoPE)
            ├─ split NVFP4 paged cache into ckv/kpe/ckv_sf views
            ├─ plan_mla_nvfp4_paged_decode()
            ├─ Cake QK/PV + optional DCP / packed spec decode
            └─ BF16 output + natural-log LSE
```

这是固定 vLLM/FlashInfer integration 的代码调用图；它不是 P→D KV transfer 图。PD 中 Prefill/Decode worker 仍需共享相同 cache format、k_scale、page table 和 CUDA/FlashInfer source 依赖。

### 证据与实验

固定代码证据：vLLM `csrc/cache_kernels.cu`、`csrc/nvfp4_ds_mla_cache_kernels.cu`、`vllm/v1/attention/backends/mla/flashinfer_mla.py`、`vllm/models/kimi_k3/nvidia/mla.py`，固定 head `b7f24bccf992ebe90edd61c578be578580ee1f34`。新增测试覆盖 cache writer/reader、non-unit k_scale=0.25、Cake wide route、small V magnitude、spec decode、DCP=2、CUDA Graph replay、Kimi-K3 RoPE insert 和 config refusal。

作者报告容量和准确性：Kimi-K3 TP8 NVFP4 与 FP8 在 5 项任务的差异绝对值不超过 0.72 point；DeepSeek-V3.1 TP4 相对 BF16 在 GPQA/AA-LCR/LiveCodeBench 接近噪声，但 MRCR 128K `-2.02`、GraphWalks ≤128K `-3.32`。GB300 DeepSeek-V3.1 TP4 相对 FP8 output tok/s 为 1.52x（8K/8K×256 users）、1.18x（32K/1K×128）、0.98x（1K/1K×64）；Kimi-K3 + DSpark 短 prompt spec decode 为 0.92x，作者归因 host overhead。

Cake decode 单层 B200 Kimi-K3 TP8 shape 相对 FP8 trtllm-gen：缓存达到 ≥256K 时约 1.31x，4 query tokens 时约 2.15x；≤16K 小调用为 0.65–0.86x，按 full CUDA graph 的 max_model_len 规划可为 0.52–1.03x。B200 CUDA 13.4 测试报告 cache/MLA/backend suites 通过，FlashInfer 0.7.3 或缺 CUDA 13.4 时测试跳过或启动拒绝。所有数字为作者报告，本 Mac 未执行。

### 适用性与局限

对 DeepSeek-V3.x 和 Kimi-K3 dense MLA，cache layout、writer/reader 和 Cake dispatch 有直接代码路径。对 GLM DSA、DeepSeek sparse MLA、Kimi-K3 latency-specialized decode、ROCm 或 SM120 不适用；config 明确拒绝 sparse MLA 的 plain nvfp4 和 Kimi latency-specialized decode。

PD 部署需要 Prefill 与 Decode 端同时理解 352 B/token layout、plain-order scale bytes、全局 `k_scale`、RoPE rotation 和 DCP local/global lengths。它减少 cache bytes，不等于网络 KV transfer 自动获得同样比例收益；Cake query quantization、host source packaging、JIT compile 和 workspace 也会改变 TTFT/first-token latency。

### 待验证

- 在 B200/GB300 上分别测 1K/8K/32K/256K context、batch、query length、DCP 和 spec decode，拆出 query quantization、cache gather、Cake kernel、LSE merge 与 host/JIT overhead。
- 固定 DeepSeek-V3.1、Kimi-K3 checkpoint 和 k_scale，覆盖 GraphWalks/MRCR 长上下文及真实 prompt；记录质量与 acceptance length，不只看容量。
- 在真实 1P1D 部署检查 P/D worker 的 vLLM/FlashInfer version、Cake source、CUDA_HOME、cache page layout、scale buffer device/lifetime 一致性。
- 继续跟进 FlashInfer Cake #8837 的 wide-route small-scale fix；本 PR依赖它，旧 wide route 在小 V scale 下可能输出接近零。

### 可追溯证据
- [code_verified] Dense nvfp4 uses plain-order E4M3 scales, stores x/k_scale, and multiplies k_scale back on gather; the DS-MLA permutation remains separate.：[证据](https://github.com/vllm-project/vllm/blob/b7f24bccf992ebe90edd61c578be578580ee1f34/csrc/nvfp4_ds_mla_cache_kernels.cu)，锚点：dense nvfp4 template path, k_scale-aware writer and reader
- [code_verified] Cake path quantizes BF16 query per row, plans paged decode, supports packed/spec/DCP metadata and rejects unsupported FlashInfer/toolkit/device combinations before launch.：[证据](https://github.com/vllm-project/vllm/blob/b7f24bccf992ebe90edd61c578be578580ee1f34/vllm/v1/attention/backends/mla/flashinfer_mla.py)，锚点：_cake_nvfp4_mla_decode, supports_combination and forward_mqa
- [code_verified] Kimi-K3 rotates RoPE before dense nvfp4 cache insertion and uses BF16 dequant workspace for chunked context.：[证据](https://github.com/vllm-project/vllm/blob/b7f24bccf992ebe90edd61c578be578580ee1f34/vllm/models/kimi_k3/nvidia/mla.py)，锚点：_insert_nvfp4_latent, _gather_context_latent and _forward_prefill_fused
- [code_verified] Tests cover non-unit k_scale, small KV magnitude/wide route, spec decode, DCP=2, CUDA Graph replay and round-trip reference.：[证据](https://github.com/vllm-project/vllm/blob/b7f24bccf992ebe90edd61c578be578580ee1f34/tests/kernels/attention/test_flashinfer_mla_decode.py)，锚点：test_flashinfer_mla_nvfp4_cake_decode
- [author_reported] Capacity, accuracy, serving and B200/GB300 timing figures are author reported; PR remains open and no local reproduction was performed.：[证据](https://github.com/vllm-project/vllm/pull/63203)，锚点：Claims, Accuracy, Serving, Decode kernel, Validation

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-9fe71fb26474c5651d:end -->

<!-- fetch-tech:evidence-00d247b24216d57d4c:begin -->
## 2026-11-20 · NVFP4-MLA: Unified FP4 KV-Cache Storage and Attention Computation for Multi-Head Latent Attention

来源：[原文](https://arxiv.org/abs/2611.18972) | 原始日期：2026-11-13T22:00:49Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-20|2026-11-20]]

### 问题与结论

2026-11-20全文补读 NVIDIA 的 NVFP4-MLA，固定 arXiv `2611.18972v1`，首次提交2026-11-13，当前证据为预印本，未核实顶会接收。PDF页眉写September 2026，不能用它替代arXiv提交日期。已读正文与附录A-C共13页，并视觉核对图1、图5/6、表1及表2/3。

核心是让MLA压缩latent同时作为两次FP4 BMM的持久化操作数：NoPE采用16 token × 16 channel的二维块；64维解耦通道加第二份NVFP4残差；query与softmax分数也在线量化。它同时优化缓存容量与计算吞吐，不能仅理解为存储FP4、计算仍FP8。

论文直接覆盖DeepSeek-R1和Kimi-K3，性能来自Rubin。Kimi只在24个MLA层中的22层用NVFP4，最后两层仍FP8，且3.05倍压缩**不含69层KDA recurrent state**。九任务均分接近BF16不代表每任务无损，GLM和Hopper/Blackwell收益也没有在这篇论文中建立。

### 技术实现

#### 共享latent与二维scale

每token缓存512维NoPE和64维解耦通道。QK沿channel归约，PV沿token归约，同一NoPE cache必须满足两个方向的block scaling。普通1×16量化只适合QK，PV需展开、转置、重新量化。16×16块共享scale后，行列两个方向的16元素段都使用兼容scale，省掉PV前的重新量化。不是省掉所有数据重排，也不说明任意已有FP4 cache可直接复用。

残差只用于64维解耦通道：缓存其FP4主值和FP4量化误差，分别有scale；BMM1逻辑拼接两份通道并复制对应query通道，一次归约形成补偿后的logit，不先还原高精度张量。Kimi-K3在论文中沿用RoPE命名，但该模型两条路径都不施加位置旋转，不能看到变量名就推断执行rotary。

附录A的tensor scale是按operand、per-layer离线校准的常数，带大于1的margin；它并非完全无需校准。FP4值为E2M1，scale为E4M3，BMM累加及softmax的最大值、分母、最终归一化仍用FP32。

#### 在线softmax与FP4 score构造

对16元素score块，令`m_b=max(S_i)`、`m`为当前online-softmax行最大值、`a=log2(e)/sqrt(d_QK)`。论文式3将score拆成：

```text
x_i = round_E2M1(6 * 2^(a*(S_i-m_b)))
s_b = round_E4M3(448 * 2^(a*(m_b-m)))
P_hat_i = x_i * s_b / (6*448)
```

`x_i`不依赖跨块归约后的m，可以提前打包；m就绪后只补s_b。warp groups分别构造部分score并缩放互补部分的BMM2 accumulator；Tensor Core operand reuse保留P片段，复用于多个输出tile。MTP时把同request的多个query打包进CTA cluster，跨CTA经distributed shared memory共享score；长KV再split到空闲SM，末尾额外reduction合并。

分母l仍从**未量化**的softmax分数累加，最后再除l，不能声称FP4舍入后概率严格归一。附录C指出scale会下溢，小于块最大值1/24的score也可能因E2M1舍入为0。`|F|*tau`仅是被flush块softmax质量的上界，不是模型输出或推理正确性的统一误差保证。

#### PD尾块与投机回滚

Prefill融合quantize/scatter，将完整块写成不可变NVFP4 pages。P到D传values、scales和不足16个token的BF16尾块；并非全部网络payload都变FP4。Decode每request持有稳定slot的16-token BF16 ring，每步从原BF16值更新active量化块，满块后finalize，避免反量化旧块再追加产生误差累积。

投机写之前snapshot BF16 ring，接受候选则保留，拒绝则恢复被覆盖位置；论文说已完成NVFP4 pages不因rollback改变。跨16-token边界时如何协调page table与提交点需要实现核验，不能仅靠示意图证明任意MTP长度下安全。

### 调用逻辑

以下为论文算法数据流，尚未核对其TensorRT-LLM具体实现SHA或API：

```text
P worker处理prefix命中与新增token
  └─ fused quantize + scatter
       ├─ 完整16-token块 → NVFP4 pages + scales
       └─ 不足16-token尾部 → BF16保留
            └─ PD传输完整pages/scales + BF16 tail → D worker
D每request稳定slot
  ├─ 投机前snapshot BF16 ring
  ├─ fused pre-attention
  │    ├─ 需要时RoPE → 更新BF16 ring
  │    ├─ 量化query与active cache block
  │    └─ 满块后finalize → immutable pages
  ├─ attention
  │    ├─ FP4 QK（解耦通道主值+残差）→ FP32 logits
  │    ├─ online softmax + FP4 score构造；FP32分母
  │    ├─ FP4 PV → FP32 accumulator；复用P operand
  │    └─ 可选split-KV reduction → 归一化输出
  └─ 验证投机token → keep / restore BF16 ring
```

论文未给具体传输完成事件、CUDA stream fork/join和失败重试接口；这些仍需从真实运行时核对。

### 证据与实验

原文：[NVFP4-MLA v1](https://arxiv.org/pdf/2611.18972v1)。方法§3、图1/2、附录A/C；准确性表1；容量表2；AgentX表3；kernel图5；PD serving图6。所有性能数字为作者报告，本Mac未执行外部代码或GPU测试。

| 对照项 | 论文条件与结果 | 不应外推的边界 |
| --- | --- | --- |
| 九任务均分 | R1 BF16 59.80→59.82；Kimi 80.27→80.28 | R1 IFBench39.53→38.07、AIME87.14→85.94；Kimi MRCR85.02→84.10，非逐项无损 |
| MLA缓存字节/token，跨层求和 | R1 70272 BF16 /35136 FP8 /21960 NVFP4；Kimi27648 /13824 /9072 | 排除KDA、BF16 ring、allocator及其他状态；不是总HBM压缩倍数 |
| attention kernel | 单Rubin、CUDA Graph、包括split-KV reduction；每模型39形状，KV2K–128K，batch8–1024；R1 MTP3、Kimi MTP7 | 相对FP8几何平均1.87×/1.99×，最大2.82×/2.71×；不是全模型平均加速 |
| AgentX prefix复用 | 重放393个多轮会话；R1 context每GPU43GiB KV预算，48并发p90 TTFT108→30.9s；Kimi47.4GiB且128并发11.0→5.24s | Kimi KV预算含KDA；固定trace和容量压力下结果，非所有并发均3.5× |
| R1 PD serving | Rubin、TRT-LLM、MTP3；MLPerf及约8K输入/16K输出，闭环并发扫描，DEP/TEP布局取各自Pareto最优 | 平均GPU吞吐提升26.7%/39.9%，最大2.30×/2.25×；同用户速率下比较，不是固定并发布局对照 |

质量测试的RULER/MRCR上下文128K；重复次数为GPQA/AIME/AA-LCR各64，LCB/SciCode/tau2各8，IFBench5，MRCR3，RULER1。没有完整置信区间，不能把0.01或0.02均分差称显著提升。

两精度最高吞吐约250 tok/s/user以下由DEP16达到，更高用户速率由TEP8达到。论文没有给每点完整P/D资源比例、网络配置、commit、驱动/CUDA/TRT-LLM精确版本、权重精度和校准样本/margin取值，复现仍缺参数。Roofline假定cache在heads和MTP queries间充分复用；“仅FP4存储不能更快”的讨论限定其计算受限测量条件，不能推广所有batch、硬件或cache miss情形。

### 适用性与局限

与本主题11月10日的vLLM/Cake记录要分开：此前布局是352B/token、FP4 NoPE+FP8 RoPE及1D scales；论文引入二维NoPE和RoPE FP4残差，还需ring/snapshot协议。不能把已有`--kv-cache-dtype nvfp4`开关当成本论文实现或认定P/D可互通。原有代码证据保留，本次新增论文证据，不覆写旧结论。

DeepSeek-R1和Kimi-K3有直接模型数据；GLM仅可作为迁移假设。量化shared latent也不同于稀疏选token，不能把稀疏MLA或KDA recurrent-state压缩比例混入。与[[agent/research/inference/量化/线性attention的窗口状态量化与补偿向量|KDA窗口状态量化]]及[[agent/research/inference/量化/NVFP4 MLA wide route 小 V scale 数值契约|小scale数值契约]]相关，但算法/布局各自独立。

### 待验证

- 找到论文对应TRT-LLM固定实现与公开checkpoint，核cache schema、scale顺序、ring slot复用和跨块MTP接受/拒绝时的提交边界。
- 补P/D传输失败、抢占迁移、prefix复用与取消请求测试，量化实际网络payload，包含BF16 tail及metadata。
- 固定单一DEP/TEP布局与P/D比例后测TTFT、TPOT、总GPU计费吞吐，补Blackwell/Hopper的支持与回退策略。
- 检查每任务质量、长上下文与真实投机acceptance；补校准分布外outlier、scale下溢和跨设备数值差异。
- 分别统计MLA pages、KDA states、ring和workspace的峰值显存，避免把表2比例当作可提高并发的直接比例。

### 可追溯证据
- [author_reported] 二维NoPE块、RoPE残差、score量化和BF16尾块/ring支持共同存储计算；尚未核对应TRT-LLM源码SHA。：[证据](https://arxiv.org/pdf/2611.18972v1)，锚点：§3.1-3.5，图1/2，附录A/C
- [author_reported] 九任务均分接近BF16但单项有下降；Kimi22/24 MLA层用FP4，容量统计排除69层KDA。：[证据](https://arxiv.org/pdf/2611.18972v1)，锚点：§4.1-4.3，表1/2；已渲染核对
- [author_reported] Rubin39形状kernel几何平均1.87/1.99倍；AgentX固定缓存压力和PD多布局Pareto条件独立，不外推固定配置。：[证据](https://arxiv.org/pdf/2611.18972v1)，锚点：§4.4，表3，图5/6，附录B；已视觉核图表

### 本地图片
![[agent/research/assets/images/bc2d577d10a21214/68d44da5d6ff884c14da.png]]

Figure 1, p2：NVFP4-MLA图1：二维块、解耦通道残差、FP4计算，以及PD尾块与投机ring流程；作者原图裁取。（[原始来源](https://arxiv.org/pdf/2611.18972v1)）

![[agent/research/assets/images/bc2d577d10a21214/d6bcfbd4191a31e3484c.png]]

Figures 5-6, p9：图5/6：Rubin单attention kernel形状扫描与R1 PD serving的Pareto曲线；不是固定部署全模型普适加速。（[原始来源](https://arxiv.org/pdf/2611.18972v1)）
<!-- fetch-tech:evidence-00d247b24216d57d4c:end -->

<!-- fetch-tech:evidence-7065dd4171cf4f122a:begin -->
## 2026-11-22 · AscMLA: Unlocking FP4 Efficiency for Long-Context MLA Decoding through Asymmetric Scaling

来源：[原文](https://arxiv.org/abs/2611.26106) | 原始日期：2026-11-19T13:37:28Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-22|2026-11-22]]

### 问题与结论

2026-11-22全文补读AscMLA，arXiv `2611.26106v1`，原始提交2026-11-19，作者来自中国科学技术大学与快手。当前为预印本，未核实会议接收。已读完整7页及图表，重点核对图2/3、表I-IV和端到端实验设置。

AscMLA让K/V共享一份FP4 codes，但保留两种scale视图：K按16个channel一组拟合，V每token一个FP32 scale并吸收到softmax分数。QK用NVFP4 MMA，PV用MXFP8×MXFP4 MMA，省去V展开到FP8的共享内存写入。它不是前次NVFP4-MLA的二维块/双FP4 BMM方案，两种缓存格式不能混用。

论文报告缓存356B/token，相比576B的FP8减少38.2%；40种单GPU形状相对TRT-MLA FP8几何平均1.35倍，Kimi-K2.6的4P+4D最高测试负载吞吐提高18.8%。代价也明确：相对FP8 CuTe-MLA的attention输出平均相对L2为13.37%，高于Cake的11.88%。下游只给GPQA与官方成绩对照，不能称无损或同环境A/B证明。

### 技术实现

#### 一份codes，两种重建

设token t的512维latent为X，FP4 payload为Z，16-channel分块索引c；另有64维K侧RoPE，以E4M3独立保存。先为V选择每token scale a，以整行amax量化得到`Z[t,j]=Q4(X[t,j]/a[t])`。固定Z后，K每块拟合最小二乘scale：

```text
k[t,c] = round_nonnegative_E4M3(sum_j(X[t,j]*Z[t,j]) / sum_j Z[t,j]^2)
K_hat[t,j] = k[t,c(j)] * Z[t,j]
V_hat[t,j] = a[t] * Z[t,j]
```

零行使用a=1，零能量块k=0。K/V都是对原latent的近似，但不必相等；这是刻意放松“同值同scale”的数值表示。先量化V是因为一个token只有一个V scale，无法补回各channel块独立缩放丢失的相对幅度；再拟合K可改善QK误差，且不改变Z/V视图。

布局按每层每token计：256B E2M1 codes、32B E4M3 K scales、4B FP32 V scale、64B E4M3 RoPE，共356B。只有4B比Cake的352B更多，但绝非只在原布局后追加一个标量就可直接运行，还要writer、decoder和PD传输共同理解新视图。逐token独立编码，不需要为追加token重写历史条目；本论文未建立投机回滚协议。

#### V scale折入概率，分母不变

因为a只随token变化，`P diag(a) Z = (P diag(a)) Z`。每个KV tile在FP32 online softmax后形成未归一化p，令`p_tilde=round_E4M3(p*a)`，交给PV的FP8×FP4 MMA；分母l仍累加p，不能累加p*a，否则改变attention定义。累加器按running max变化缩放，最后输出BF16 `O/l`。

RoPE独立E4M3乘积加入FP32 logits，content query则量化到NVFP4。共享的是HBM中的codes，TMA仍将其载入不同的K/V SMEM布局，不是整个kernel只加载一次，也不是没有内部搬运。论文提到PV固定channel scale占4列TMEM，不能与每token的a混淆。

#### scale的消费者寿命决定流水

两CTA cluster中每CTA有12个warp：4 compute、4 correction、1 MMA、2 payload loader、1 scale producer。QK每tile分四个128-channel段，K scale用4个互不覆盖的TMEM slot，避免前一段MMA未完成就复用同一slot造成等待；Q scales跨KV tiles保留。V scale用独立四级SMEM队列，producer lane以128-bit cp.async取4个相邻scale；compute先装入寄存器、释放SMEM slot，再等待对应scores，腾出槽给后续预取。

这改变的是scale供给与计算重叠，而不是删除完成依赖。小batch用split-KV和dependent launch协调partial reduction。未审对应公开kernel源码，不把论文操作名当成已核实API或barrier实现。

### 调用逻辑

```text
Prefill/cache writer（论文算法）
  ├─ X逐token PV-first量化 → Z + a
  ├─ 固定Z拟合K block scales k
  └─ 存Z/k/a/R → PD两端采用同一格式传输
每次decode，query length=1的已测路径
  ├─ TMA加载codes到K/V布局，K尺度到独立TMEM slots
  ├─ V尺度四级cp.async队列 → 寄存器 → 提前释放SMEM slot
  ├─ NVFP4 QK + E4M3 RoPE → FP32 logits
  ├─ online softmax：p、l；p乘a后转E4M3
  ├─ MXFP8×MXFP4 PV → TMEM累加，correction warp缩放
  └─ 必要时split-KV合并 → O/l → BF16输出
```

这里未补造Mooncake transfer completion或CUDA stream接口；论文只说明已适配cache allocation/writes/transfers。

### 证据与实验

来源：[AscMLA v1](https://arxiv.org/pdf/2611.26106v1)。§III式3-7及图2/3给算法和流水；§IV-A软件环境，表I/II速度与误差，表III scale消融，图6/表IV服务条件。所有数据为作者报告，本Mac未运行外部代码。

实验平台只明确8张compute capability 10.3 GPU，没有写具体SKU/网络/NIC型号。CUDA13.0、CUTLASS DSL4.6.2、Triton3.7.1、Torch2.13.0、FlashInfer0.6.18、SGLang0.5.21；Cake单独用CUDA13.4编译以启用QMUL4。不能假称所有baseline在同一编译器版本下测试。

单卡微测：B=16/32/64/128、KV=16K/32K/64K/128K/256K、H=64/128，共40形状，query长度1，latent512、RoPE64、page64、BF16输出。cold-L2 CUDA Graph+CUPTI，L2 flush不计时，query/KV预先准备；计attention、split reduction及需要时的外部dequant，取5轮median的median。相对CuTe FP8/TRT FP8/Cake分别几何平均1.24/1.35/1.26倍；不含cache写入和query预准备的全部服务开销。

精度测试为5类合成FP8 latent分布、3 seeds、KV1K/4K/16K和H64/128，共90组，以FP8 CuTe输出为基准，不是BF16真值。平均相对L2：TRT1.55%、Dequant+CuTe6.69%、Cake11.88%、Sage12.66%、AscMLA13.37%。整token amax使其对少量outliers敏感。Kimi-K2.6 NVFP4权重、Kimi-K3 MXFP4权重的GPQA各8轮均值89.4/92.8，对官方90.5/93.5，评测栈未作同环境基线控制，不将差值全归量化或称统计等价。

| 服务对照 | 条件和结果 |
| --- | --- |
| 部署 | Kimi-K2.6 ModelOpt-NVFP4，4P+4D，双方TP4，D四路attention DP+Graph，无spec，Mooncake KV传输 |
| 负载 | 64K ShareGPT派生输入、4K输出；0.9/1.2/1.5/1.8请求每秒，各相同120s开环schedule，吞吐含drain，时延排除前30s到达 |
| 缓存 | P/D memory fraction0.7/0.9，D并发上限288；P预热测试prompt缓存，D radix cache关闭 |
| SLO | p90 TTFT≤20s、mean TPOT≤50ms；最高负载AscMLA为1.11s/44.05ms，3139输出tok/s，相对TRT+18.8%、Cake+11.7% |
| 对照限制 | TRT最高负载82.79s/40.82ms，违反TTFT；Cake0.77s/52.66ms，违反TPOT。FP8池约140并发装满，等待P侧，因此吞吐差含容量准入效应 |

不把+18.8%写成全负载普适收益或单纯kernel收益。Prefill预热、D禁缓存与无投机均会改变迁移到真实agentic多轮流量后的结果。

### 适用性与局限

此更新合并到本主题既有Cake/NVFP4-MLA材料。352B Cake、NVFP4-MLA的残差/二维块机制、356B AscMLA分别有不同scale与误差契约；这里不以论文之间不同硬件、MTP和baseline直接排速度名次。AscMLA直接服务证据限Kimi-K2.6，Kimi-K3只GPQA；DeepSeek/GLM需要适配验证，尤其稀疏index-K、KDA状态、TP/DCP和MTP不能凭MLA名称自动兼容。

论文未给开源实现固定SHA、复现脚本或完整checkpoint revision，本轮未验证公开代码/许可。相关[[agent/research/inference/量化/NVFP4 MLA wide route 小 V scale 数值契约|小V scale边界]]可作为数值核验背景，但不是同一scale方案。

### 待验证

- 固定同硬件、软件和权重，对比新旧cache writer、scale拟合、query准备、attention及PD端到端完整成本。
- 补真实长推理/代码/多轮评测和同环境BF16/FP8基线，核p*a的FP8溢出/下溢与outlier分布。
- 核P/D量化格式握手、page/scale原子发布、取消与buffer生命周期，补MTP、DCP和变长batch支持。
- 取得公开实现、实际GPU/NIC及版本配置后再判断复用；不把合成FP8输入误差等同模型输出误差。

### 可追溯证据
- [author_reported] 356B/token共享E2M1 payload，K block16 E4M3与V per-token FP32尺度；PV用FP8×FP4，分母不乘V尺度。：[证据](https://arxiv.org/pdf/2611.26106v1)，锚点：§III式3-7、图2/3；7页全文，方法图视觉检查
- [author_reported] 40形状cold-L2 query1微测相对TRT/Cake几何平均1.35/1.26倍；90合成精度case相对FP8输出L2为13.37%，高于Cake。：[证据](https://arxiv.org/pdf/2611.26106v1)，锚点：§IV-A-D、表I-III、图5；误差表视觉核对
- [author_reported] 4P4D TP4、D attention-DP4、Mooncake、无spec、P缓存预热/D radix关闭；1.8请求每秒吞吐+18.8%包含容量准入收益。：[证据](https://arxiv.org/pdf/2611.26106v1)，锚点：§IV-E、图6/表IV；服务表视觉核对

### 本地图片
![[agent/research/assets/images/6a5117da0d3892af/00a1b054aeb28d41a3d8.png]]

Figure 2：AscMLA图2：PV-first量化、K尺度拟合及共享FP4 payload的QK/PV数据流；原PDF第3页裁取。（[原始来源](https://arxiv.org/pdf/2611.26106v1)）

![[agent/research/assets/images/6a5117da0d3892af/b88839e150396e8c1dcd.png]]

Figure 6 / Table IV：AscMLA图6/表IV：Kimi-K2.6 4P4D、64K输入/4K输出、最高1.8请求每秒；叉号为SLO违例，非无条件速度对照。（[原始来源](https://arxiv.org/pdf/2611.26106v1)）
<!-- fetch-tech:evidence-7065dd4171cf4f122a:end -->
