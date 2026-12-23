# 分层KV驻留与逐层前瞻预取

<!-- fetch-tech:evidence-f8333739b876130846:begin -->
## 2026-10-30 · OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching

来源：[原文](https://arxiv.org/abs/2608.08097) | 原始日期：未核实 | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-10-30|2026-10-30]]

### 问题与结论

2026-10-30 从未读队列补读 [OasisKV 全文](https://arxiv.org/html/2608.08097v2)，以缓存 HTML 明确标注的 **v2，2026-10-25** 为准。原始 v1 提交日期未核实；10 月 27 日是 RSS 通告时间。当前只能确认 arXiv preprint，未确认顶会录用。已读设计、方法、主实验与附录消融，没有取得可核对的公开实现。

研究的问题是：仅把 GPU KV 压缩成一个小 working set，仍可能在 decode 主机内存中保留全量 prompt KV，导致并发先被 CPU 内存卡住。OasisKV 用 draft token 提前一拍预测各层需要的块，配合 **HBM 按 head 小集合、decode-host 全 head 块缓存、远端全量 prompt KV** 三层驻留，把一次性交接改成 decode 期间按需取回。

这里只研究通用 PD/KV 方法及大模型实验的可迁移边界。论文没有 DeepSeek/Kimi/GLM 实测；小 Qwen 不是本系统跟踪目标，其 PD 实验只作为判断实验设计边界的依据，不列为目标模型优化成果。不能将摘要的最高倍数直接套到三类目标模型。

### 技术实现

#### 先预测下一步的需求，再搬数据

draft 模型提供下一 token，但不直接提供 target 每层的 query。OasisKV 把普通 token 和 draft token 一起沿 target 传播，让两份 query 共用当前 sparse KV 与权重读取。draft 使用的是给普通 token 选择的驻留集合，因此预测本身含误差。

为覆盖未驻留块，HBM 保留每块各坐标的 key 最小/最大值，记中心 `c_b=(k_min+k_max)/2`、半径 `r_b=(k_max-k_min)/2`。对共享一个 KV head 的 query heads h，块评分为：

$$s_b(\alpha)=\sum_h\left(q_h^T c_b+\alpha |q_h|^T r_b\right).$$

其中 b 是逻辑块，q 是 draft query。默认 alpha=0.5 来自经验消融，**不是严格上界**；alpha=1 才对应文中用于比较的上界评分。每 KV head 独立选择 K 块，不同 head 可以保留不同 token 范围。

默认块大小 B=16，K=128，即 2048 个选择 token，另保留 active block，总 attention 范围为 2064 token。对 BF16、K/V 同维度布局，两条 key summary 占完整 KV 的约 1/B；这依赖布局，不是 MLA/DSA 的通用比例。

#### 三层的传输粒度不同

HBM 存每 head 的 K 块。decode-host 存所有 head 选择的 union，并按完整块、所有 head 缓存。一个 head 缺块也会从远端取回整块，用较大的连续 CPU gather/network/scatter 降低细碎操作成本，并允许其他 head 或后续步骤复用。GPU 侧 UVA gather 再经 PCIe 直接读 pinned host 中选定 head slice，写入 HBM。

远端持有完整 prompt KV，新增生成 KV 在请求全生命周期留在 decode-host。这里会出现容量下限：即使 prompt 缓存再小，长输出和当前受保护集合仍占 host 内存。每请求 host 预算为 `fHost * P + F` 块，其中 P 为 prompt 块数，F 必须覆盖最大生成块数并容纳受保护集合。LRU 驱逐的是可重新从远端取得的 prompt 块；单独的 host 驱逐不近似 attention。

逻辑映射分两级：union mapping 把远端逻辑块映射到 host 逻辑块，head-wise mapping 把各 head 的 host 切片映射到 GPU 逻辑位置；各层既有逻辑→物理页表不变。一个 GPU page 不同 head 的 token 身份可以不同，但物理张量 layout 仍可交给原 attention kernel。TP 下只更新本 rank 的 head 映射；这不是证明任意 MLA/压缩状态也无需通信。

#### 分层异步流水与两种预算

prediction、selection、remote fetch、local fetch 四阶段跨层重叠。常驻 C++ worker 在后台 CUDA streams 调度，event 保护每层依赖。下一步 foreground 到达某层 attention 时，只等待该层 local fetch 完成；其他层仍可继续预取。远端 miss 先整块进入 host，之后一次 UVA gather 处理被选中的 head slices。

`fHBM*K` 限制每 head 每步最多换入多少块，默认 fHBM=0.05。若预测新块多于预算，部分 top-K 不进 HBM，旧块继续参与 attention，**会改变近似质量**。fHost 主要交换 host 容量和网络流量，fHBM 交换 PCIe 流量和精度，两者不能混为一种无损 eviction。

PD 启动还需传 initial selected KV、compressed-key cache 和 draft KV state，不是仅传 2048 token 就完成所有状态。一次 sparse 初始化之后，远端读成为 decode 的持续负载。

### 调用逻辑

以下是论文算法/数据流，未提供已核实的源码函数名：

```text
P 完成 prompt prefill
  ├─ 全量 prompt KV → P-host / remote registered pool
  └─ initial sparse KV + key summaries + draft state → D
       └─ decode step t，逐层 l
            ├─ foreground：普通 query + draft query 共读当前 sparse KV
            │    └─ draft query 扫描 summaries → 下一步每 head 排名
            └─ background prefetch task(l, t+1)
                 ├─ selection：HBM hit / host hit / remote miss，应用换入预算
                 ├─ remote miss → union 全块 gather → NIXL/UCX → host cache
                 └─ local fetch：UVA gather 选中 head slice → HBM → ready event
                      └─ step t+1 的 layer l attention 等自己的 ready
                           └─ 其他层流水继续，不做全层统一等待
```

### 证据与实验

实现描述在 §3.1/图6/式3、§3.2/图7、§3.3/图8；§4.1 给出实验栈：vLLM v0.12.0 V1、C++/CUDA 扩展、NIXL 1.3.0 + UCX 1.21.0。两个节点，每节点 8×H100 80GB，NVLink/NVSwitch、PCIe Gen5×16，双 Xeon 8480C/112 cores/2 NUMA/2TB RAM，跨节点 ConnectX-7 400GbE RoCE。

dense 基线是 vLLM + FlashAttention3 + full CUDA graphs；OasisKV 用 piecewise graphs。默认 weights/KV 为 BF16，LServe 另有 8bit KV，不能把各 serving stack 的差异都归因于同一项算法。评测模型是 Qwen3-8B、Qwen3-235B-A22B、Llama-3.1-8B，没有目标三模型。

保留的大模型参照是 §4.2.1/4.2.3 的 235B TP8：低 batch 时 TPOT 比 dense 更差；16K/32K context、2048 输出的 synthetic sweep 分别到 batch32/batch16 才超过 dense TPS。AIME24、默认 K128 时作者报告 1856 对 1283 tok/s；叠加 speculative acceptance 为 2088 tok/s。AIME 允许最多 38,912 输出 token，Qwen thinking 温度0.6/top_p0.95/top_k20。这里的数字只能说明大 MoE 在容量压力下的可能收益，不是 DeepSeek/Kimi/GLM 可获得的倍数。

PD 评估 §4.2.2 的关键局限：使用 Qwen3-8B，P/D 各 1×H100，32K prompt，2K/4K/8K 输出，共享前缀50%/90%，每端 host KV 预算125GiB。480GiB remote 由 **P 机器另一个 NUMA 的 DRAM 模拟**，D 访问仍经过真实 RoCE。作者有意把 host 预算设得远小于实际2TB RAM，以暴露 admission 瓶颈。它不是独立第三台 memory server 的部署结果，不应以最高 2.29×声称大模型 PD 已验证。

附录 E 把每端预算加倍为250GiB 后，full-transfer sparse 基线不再明显受 host admission 限制，平均吞吐趋近按需版本；TTFT 和 host 驻留差异仍存在。这说明收益取决于瓶颈是否真在 host 容量，不能仅凭“减少 handoff 字节”预测 TPS。

精度依据还需逐任务阅读：K 减小、draft 预测误差和 fHBM 限流都可能遗漏重要块。摘要的平均0.61分不能解读成逐任务、逐模型或无限长生成都无损。§4.3 表1和附录 A/B 展示了更大的单项偏差。Mac 没有复现实验。

图5–8 URL 已从原 HTML 提取，图7 两次下载均因 SSL 超时失败。本次没有本地图，不把图注当作已经视觉检查过的图；网络恢复后再下载原图并归入统一图片目录。

### 适用性与局限

对 DeepSeek/GLM 的 DSA，模型已有训练的 selector 和 index-K 状态；OasisKV 的 min/max summary + draft query 不能直接替换其精度契约。对 MLA，latent/RoPE 的缓存布局、head 共享关系和反量化成本不同，必须重新核算 summary 与 head-wise gather 的内存收益。对 Kimi 的混合线性注意力层，固定 recurrent state 与可分页 KV 的生命周期也不同，不能把所有层都套成 K 个块。

可迁移假设是“让真正需要的数据在其消费层前到达，并分别控制网络与 PCIe 预算”；需要目标模型精度和多卡端到端验证。对于长输出，generated KV 永不从 decode-host 驱逐会逐步吃掉预算，不能只按 prompt 长度 sizing。

与 [[agent/research/inference/传输通讯/MLA上下文并行的低精度通信与延后展开|MLA DCP 延后展开]] 的关系：后者保留数据语义并减少组内通信字节，本方法改变驻留和可见 attention 集合，两者的误差来源与测量对象不同。与 [[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|NIXL batch 与完成轮询]] 的关系：更细的按需取回可能增加 descriptor/CPU poll 压力，节省线上字节不保证缩短关键路径。

### 待验证

- 核实原始提交日期、代码发布位置、许可证和固定版本；全文提及的软件栈不等于代码已经开源。
- 用目标模型原生 selector/latent/KDA 状态设计 handoff 契约，分别核验 first token、prefill prefix reuse、draft acceptance 和长上下文质量。
- 在真实多节点 NVIDIA PD 对比等 host 内存、等 GPU 数、等并发和自然 speculative acceptance，记录 D 每层等待、PCIe、网络峰值与均值、post/check CPU、TTFT/TPOT。
- 对比125/250GiB及接近真实容量的预算，覆盖低batch退化、长输出host增长和跨节点缺页风暴；不得仅保留容量受限点。
- 补下载图5–8并视觉核对映射和event依赖；本次图获取失败的记录保留在运行状态。

### 可追溯证据
- [author_reported] draft与normal query共读residentKV，min/max summaries评分每head块，alpha0.5为经验设定。：[证据](https://arxiv.org/html/2608.08097v2#S3.SS1)，锚点：§3.1，式3，图6；缓存HTML明确v2/25Oct2026
- [author_reported] 远端存全prompt，host缓存所有head的整块并保护generatedKV，HBM按head驻留，通过UVA读取slice。：[证据](https://arxiv.org/html/2608.08097v2#S3.SS2)，锚点：§3.2，图7，union/head-wise mapping与fHost预算
- [author_reported] 四阶段按层重叠，foreground等本层local-fetch；换入预算可能遗漏预测块并影响精度。：[证据](https://arxiv.org/html/2608.08097v2#S3.SS3)，锚点：§3.3，图8，per-layer events与fHBM cap
- [author_reported] H100/NVSwitch/400GbRoCE、BF16/piecewise graph，235B低batch退化；PD只测8B且remote以P另一NUMA模拟，250GiB预算使吞吐趋近FT基线。：[证据](https://arxiv.org/html/2608.08097v2#S4)，锚点：§4.1–4.4，图9–13；附录E图16

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-f8333739b876130846:end -->

<!-- fetch-tech:evidence-f0e2fa54e19a6f1fe9:begin -->
## 2026-11-04 · Strata: Hierarchical Context Caching for Long Context Language Model Serving

来源：[原文](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf) | 原始日期：未核实 | 状态：published_osdi26 | 日报：[[agent/research/weekly/2026-Q4#2026-11-04|2026-11-04]]

### 问题与结论

2026-11-04 从未读队列补读 **Strata，OSDI 2026正式论文**，非今日新论文。官方BibTeX记2026年7月，PDF封面为7月13-15日会议；未核实精确首发日，因此不编造日期。作者来自Stanford、NVIDIA、上海交大、CMU、CU Boulder与Michigan。已读17页PDF中的16页正文/参考文献，逐页核对关键图，并读官方论文页。

它补充本主题已有的OasisKV：OasisKV关注decode时稀疏工作集前瞻，Strata关注**可复用长前缀的分层加载、布局和request scheduling**，不是同一机制。小页提升缓存命中却让搬运碎片化，光加带宽或逐层overlap仍会stall；Strata把GPU计算布局与host/storage搬运布局解耦，并处理delay hit、batch loading balance与bubble filling。

主要实验使用P/D共卡的SGLang，不能写成“PD分离系统已获得5倍收益”。与目标模型直接相关的是§5.3.5的DeepSeek-V3、8×H20、page-first host/disk实验；Kimi/GLM和真实跨节点PD迁移仅有可迁移假设，不在已验证模型列表内。

### 技术实现

#### 小页I/O与跨层布局解耦

GPU仍保持layer-first：同层token KV便于attention读取；host与SSD可采用page-first：同一个逻辑页的各层KV连续放置，SSD一次读写更大块。自定义GPU I/O kernel从registered pinned host memory或GPU global memory读到寄存器，再写目标地址，顺带做layout offset转换。论文把这项地址运算称为negligible overhead，不是零成本，也不是减少了必需线上字节。

可用Little's law理解瓶颈：若并发I/O数为C、平均每次大小S、延迟L，则稳态吞吐约`X=C·S/L`。CPU逐次cudaMemcpyAsync的小页受提交/driver队列限制；GPU用大量thread处理128B级细片段，避免仅为带宽把逻辑页做大。与本主题邻接的 [[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|descriptor/完成轮询]] 一样，粒度是系统开销的一部分，但这里是host-GPU数据面kernel，不能把两种性能表混用。

SM参与I/O也会干扰计算。作者选少量大CTA，并用绕cache的低层指令减少pollution；H200微测loading默认2个1024-thread blocks，backup默认1个。大CTA只是鼓励硬件调度把I/O限制在少数SM，并非论文证明可精确锁定任意SM。

#### 三阶段cache-aware scheduler

**Delay hit deferral**：HiRadixTree除ready节点外增加`in-queue`与`in-flight` transient节点。后续请求匹配到尚在计算的长前缀时暂缓，不重复prefill；完成后transient转为带真实地址的ready节点。默认匹配阈值100 tokens，避免短公共前缀触发无益等待。推迟请求放在下一轮队首；这减少重复工作，不代表所有请求TTFT/SLO都会改善。

**Balanced batch**：每轮先放队首请求，并优先加共享host context的bundle hits；随后用累计load/compute需求评估新请求，可能loading-bound的先放deprioritized列表，最后若有容量再补回。论文用cached-load tokens/new-prefill tokens比值，默认阈值100，硬件/模型相关，应另profile；不能直接把100当时间比例或所有MLA部署的常量。保持队首与deferred顺序降低饥饿风险，但§6明确公平性仍未完全解决。

**Bubble filling**：若当前prefill加载仍遮不住，在cache加载窗口插入decode，因为前者主要占PCIe，后者主要占HBM。executor每层仍通过CUDA event等待该层KV ready，不能仅靠host请求已发出就开算。论文也提出PD分离时可插入另一个prefill batch，这是设计上的延展，不是其共卡主实验已验证的PD收益。

#### 存储预取与写回策略

storage hit后在排队期间best-effort预取到host；一旦请求被选中，默认终止尚未完成的prefetch，用已在host/GPU的数据继续执行。也提供wait-complete/timeout策略，不保证SSD读一定被全隐藏。写回有write-back、write-through及默认selective-write-through；后者节点计数超过配置阈值才备份，默认阈值2，内存层默认LRU。阈值/容量/写带宽改变会影响reuse和critical path，应与scheduler一起报告。

### 调用逻辑

以下是论文§4/Fig4、6、7和Algorithm1的数据流，**不是已核实的源码API调用名**：

```text
请求进入等待队列
  ├─ HiRadixTree查GPU/host/storage前缀
  │    ├─ storage命中 → 排队期间best-effort预取至host
  │    └─ 匹配长transient前缀 → defer，等待首个请求完成
  └─ 下一batch形成
       ├─ 队首先入，收集bundle hits，共享加载context
       ├─ 估load/compute → loading-bound请求暂缓
       ├─ 不满时按原顺序补入，避免持续跳过
       └─ scheduler启动cache controller加载 + GPU executor
            ├─ host/page-first → GPU I/O kernel → GPU/layer-first
            │    └─ layer-ready CUDA event
            ├─ GPU每层等待该层event → attention/后续计算
            ├─ 若加载bubble仍大：共卡可先执行decode batch
            └─ prefill结束 → transient转ready → 后续共享请求可命中
                 └─ 按write policy异步备份/按LRU回收
```

### 证据与实验

主要证据为官方PDF§3-6、Algorithm1、Fig5-15；图已按PDF实际页码核对：PDF第7页是正文第6页，Fig6布局与Fig7调度；PDF第13页是正文第12页，Fig13为DeepSeek-V3实验。图片来自原PDF裁图，保留图号、条件与出处。

**DeepSeek直接实验（§5.3.5/Fig13）**：8×H20，Intel P5510 NVMe最高读带宽7GB/s，page size32、arrival rate12 req/s，比较原layout与page-first host/disk layout。平均TTFT **5.03→2.42s**，generation throughput **27.43→36.41 token/s**。这是约2.1倍TTFT改善和1.3倍吞吐，来自论文作者报告，非本机复现。按§5.3的“除另有说明”默认使用LooGLE，但该子实验未单独列请求长度分布；权重/KV精度、TP/EP/PP分解也未明确。不能从“8GPUs”自行填写TP8，或把其他模型的tokenizer/请求长度视为完全相同。

**主实验边界（§5.1-5.2）**：H200节点8卡NVLink、PCIe5×16，每GPU至CPU峰值64GB/s，1.6TB DRAM；GH200单H100+Grace、464GB LPDDR5X。模型Llama3.1-8B、Qwen2.5-14B-1M为单GPU，Llama3.1-70B用4GPU TP。Qwen只属于论文对照背景，本研究保留它是因为同一方法另有DeepSeek实验，不以小Qwen速度作为目标模型证据。

基线版本vLLM0.8.5/LMCache0.2.1/chunk256、TRT-LLM0.17.0、SGLang0.4.5。vLLM/TRT/传统SGLang-HiCache page32，Strata page1；这体现系统联合设计收益，不是同一page下纯kernel A/B。多用1TB pinned DRAM，GH200为400GB；Poisson arrivals、最多128 in-flight是并发上限，非固定batch。NarrativeQA先warm CPU cache再清GPU，TRT不支持同样warm流程，因此不在那组warm对照内。主实验权重/KV精度未在所读方法节明确列出。

主报告的up-to5×相对LMCache、3.75×相对TRT出现在特定Llama70B/LooGLE/TTFT-吞吐曲线，不能挪给DeepSeek、Kimi或GLM。H200 I/O微测2个1024-thread blocks达到约48GB/s，同时prefill下降<5%、decode约10%；§6中CUDA12.8 batch-copy约38GB/s且不占SM，适合backup。这些是选择/干扰权衡，不能只写“48GB/s且计算完全无影响”。

### 适用性与局限

DeepSeek的host/disk layout有直接实验证据；但近期DeepSeek/Kimi/GLM可能混用MLA、sparse/linear attention及非KV状态，必须按真实state layout调整。论文§6明确主要针对标准dense KV，hybrid扩展仍是future work。Kimi/GLM没有本论文模型收益证据，带宽balance/duplicate-work抑制只是待验证机制。

Strata管理单compute instance内部的分层缓存与调度，Mooncake等处理跨实例缓存池/传输，二者可以互补但本次未检查固定SGLang源码或integration版本。论文说已集成/production部署，当前生产和release状态未独立复核。长输出decode主导、低前缀复用、SSD高延迟或SLO紧的场景不一定受益；prefer batching/delay-hit waiting可能牺牲个别请求公平性。

### 待验证

- 固定SGLang版本追踪HiRadixTree transient lifecycle、event记录/等待、storage cancel与page-first拷贝kernel，不能把论文伪代码改写成虚构函数。
- 在DeepSeek/Kimi/GLM真实P池记录bytes/load、新tokens、I/O时长与compute时长，重新标定阈值；D池缺少decode bubble-filling同池条件时另设计可重叠任务。
- 补齐DeepSeek实验精度、parallel topology、dataset、request length和SLO；分别测试同layout kernel、layout变换、delay-hit、balanced batching的消融。
- 同时看P50/P99 TTFT、TPOT、goodput、SM干扰、pinned memory和SSD读放大，验证fairness与storage延迟尾部。

### 可追溯证据
- [author_reported] GPU-assisted I/O布局解耦、transient nodes抑制delay hit、load/compute batch balance、共卡decode bubble填充。：[证据](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)，锚点：§4.1-4.4，Fig4/6/7，Algorithm1，正文5-8页
- [author_reported] DeepSeek-V3 8H20/page32/12req/s：TTFT5.03→2.42s，吞吐27.43→36.41tok/s，不能声称TP8或PD收益。：[证据](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)，锚点：§5.3.5/Fig13，正文第12页，PDF第13页
- [author_reported] 主基线版本和page配置不同，NarrativeQA warm条件有边界；SM干扰、公平性及hybrid model coverage是局限。：[证据](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)，锚点：§5.1-5.2、§4.2/Fig5、§6
- [author_reported] 正式会议论文而非新preprint，精确首发日未核实，今天是历史补读。：[证据](https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang)，锚点：官方作者列表/BibTeX，July2026 OSDI26

### 本地图片
![[agent/research/assets/images/403b4897edab7160/47736fe758abea72a4f0.png]]

Fig6，PDF第7页/正文第6页：Strata Fig6：GPU layer-first与host page-first布局解耦；GPU I/O时做offset转换。原图裁切，非重绘。（[原始来源](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)）

![[agent/research/assets/images/403b4897edab7160/a5578535be766a6295ed.png]]

Fig7，PDF第7页/正文第6页：Strata Fig7：delay hit、balanced batch、stall hiding调度示意，非GPU实测timeline。（[原始来源](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)）

![[agent/research/assets/images/403b4897edab7160/14c90dac324ab70dee53.png]]

Fig13，PDF第13页/正文第12页：Strata Fig13：DeepSeek-V3，8×H20，page32，12req/s；原layout与page-first的TTFT/throughput，作者报告非本机复现。（[原始来源](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)）
<!-- fetch-tech:evidence-f0e2fa54e19a6f1fe9:end -->

<!-- fetch-tech:evidence-94fecd2c0e2140d474:begin -->
## 2026-11-07 · ECHO: Efficient KV Cache Offloading with Lossless Prefetching for Serving Native Sparse Attention LLMs

来源：[原文](https://www.usenix.org/system/files/osdi26-liu-guangda.pdf) | 原始日期：未核实 | 状态：published_osdi26 | 日报：[[agent/research/weekly/2026-Q4#2026-11-07|2026-11-07]]

### 问题与结论

2026-11-07 补读 ECHO 的 OSDI26 正式论文（会议 2026-07-13 至 15；精确首次公开日未核实）。已读正文、全部实验、讨论和 artifact appendix，并核对原图。研究对象是 DeepSeek-V3.2-Exp 的原生 DSA，不是给 dense 模型额外套一层有损稀疏近似。

ECHO 把全量 MLA KV 备份在 host，只在 GPU 留动态工作集；indexer K 仍常驻 GPU。收益主要来自扩大并发和改善利用率，预取本身的端到端消融收益最多约 4%。**EMA 阈值可以预测错；最终 exact top-k 后仍会补回所有缺失项，所以“无损”指不再改变原模型的选择集合。**这不证明量化 checkpoint 相对原始 FP8 权重无损。

与本主题已有结论衔接：Strata 主要管理请求级 context cache；ECHO 则在每层、每个 decode step 内换入换出。OasisKV 的 HBM 换入预算可能改变注意力近似；ECHO 的预取上限只限制提前搬运，未提前取到的真 top-k 仍必须在 attention 前补齐。两者的质量契约不同。

### 技术实现

#### 驻留与图内元数据

每个 attention DP worker 有 host 和 GPU pool。host 按模型管理全量 KV，GPU 按层管理不同的稀疏工作集。五个固定长度 tensor 是 `GPUTokenFree`、`GPUTokenPriority`、`GPUIndicesBuffer`、`GPUTokenToHost`、`HostTokenToGPU`。固定分配消除了 CPU 动态 slicing/concat，使管理操作可纳入完整 decode CUDA Graph。

记 host/GPU token 容量分别为 N_H/N_G，元数据为 `4*N_H + 13*N_G` 字节/层：host→GPU 映射长度 N_H，另外三个 int32 数组和一个布尔数组长度 N_G。论文示例 N_H=2M、N_G=200K 约 10MB/层，DeepSeek-V3.2 约 610MB；这不是零成本元数据。

- Allocate：GPU 并行扫描 free bitmap，以 atomicAdd 返回的旧计数分配槽，输出到预分配 indices buffer，并建立双向映射。
- Free：保护当前选中项，提高其 priority；并行 argtopk 取最低优先级槽，再 scatter 更新位图/映射。KV 已备份到 host，驱逐本身不用再搬回数据。
- Recall：exact selected host IDs 查 host→GPU 表，找缺失项；free/allocate 后，通过 GPU kernel 直接访问 host 映射地址搬回数据。host 槽在请求结束才释放。论文用 unified virtual memory 描述直接寻址，本次不将它推断成任意 pageable memory 或无显式拷贝。

#### Decode：预测边界只用于预取

DSA 对所有历史 indexer K 打分，最终选 k=2048。用上一步第 k 高分 s_t 更新预测：`hat_s_(t+1) = alpha*hat_s_t + (1-alpha)*s_t`，图示 alpha=0.5。indexer GEMM 刚产出某段分数，prefetch warp 就把分数超过预测阈值、且不驻留 GPU 的 token 提前换入。全局计数器限制预取数量，其上限与 context length 成比例，以免额外搬运拖慢扫描。

最终 exact top-k 完成后，再执行 guaranteed recall。阈值低会多取，阈值高会晚取，二者改变带宽和等待时间；不能以预测命中率替代最终集合完整性检查。

#### Prefill 与软件流水

Prefill 按 Q block 处理：块 i 的 indexer 分数完成后，预取其候选，同时计算块 i+1。候选生成采用 256-bin coarse radix histogram，只选累计计数不超过 k 的最高 bins，跳过跨越 k 的 threshold bin，得到 top-k 的子集。用 EMA 估计的边界平移分数，使 threshold bin 更细。完整选择之后仍补回遗漏项。

DeepGEMM indexer 原有 TMA→GEMM 两级流水扩成 TMA→GEMM→prefetch 三类 warp；共享内存中的分数与异步 barrier 连接生产者和消费者。Decode 按 K 分片、Q 常驻；prefill 外层遍历 Q、内层遍历 K。论文给出算法与结构，未逐行核对仓库实现的 barrier/event API。

#### PD 部署边界

论文建议 P/D 分离，原因是 prefill 的选择集合 union 很大，且 prefill 的 D2H 备份会干扰 decode H2D recall。**分离部署时关闭 P 侧 offload，D 收到 KV 后存 host，再把 decode 选中的项搬到 GPU。**不是把所有 KV 先放入 D-HBM，也不是声明论文已测试跨机传输库的性能。

### 调用逻辑

以下为论文算法/数据流，不虚构源码函数名：

```text
P instance（PD 模式：关闭动态 offload）
  └─ 计算 prompt KV -> 交接到 D 的 host KV pool
       └─ D 每 step / 每 layer
            ├─ indexer K 常驻 GPU，TMA load K blocks
            │    └─ GEMM 产出 scores -> prefetch warps 读取
            │         └─ score > EMA threshold 且 GPU miss -> 限额提前 recall
            ├─ exact top-k 完成
            │    └─ guaranteed recall 所有剩余 miss
            │         ├─ 保护 selected slots -> free / allocate
            │         └─ host KV -> GPU slots，等待数据可用
            └─ sparse MLA 使用完整 selected KV -> 更新 priority / 生成 KV 备份
                 └─ 下一个 layer / step（管理与计算在 decode graph 内）
```

### 证据与实验

证据定位：§3 PD 部署；§4/Fig6 管理；§5/Fig7–11 预取；§6/Fig12–20 实验；§7 适用性；Appendix A 复现环境。论文/图表为作者结果，本 Mac 未运行外部代码。

| 项目 | 实验条件与实际结论 |
| --- | --- |
| 硬件 | 单节点 8×H20 96GB，host 链路标为 PCIe Gen5 64GB/s；224-core Xeon 8480+，1.5TB DRAM |
| 软件/并行 | CUDA12.9、PyTorch2.8；SGLang0.5.4、vLLM0.11.1；ECHO/SGLang attention DP8 + MoE TP8，vLLM TP8；chunked prefill2048，各自开启 decode graph |
| 精度/容量 | DeepSeek-V3.2-Exp W4 AWQ，indexer 和层0/1/2/60不量化；host KV pool1.8M tokens，约1000GB |
| 吞吐 | InfiniteBench318请求、80K–100K输入，输出固定256，Inf一次性入队：相对SGLang2.15×、vLLM4.1×；这是不同部署并行/容量基线，不能只归因给kernel |
| 关键限制 | D 使用预计算 KV；SGLang有伪P实例；未测真实在线P→D RDMA pipeline、网络拥塞或传输叠加 |
| 延迟/负面 | ShareGPT100请求混合PD：ITL增加2.7%–27.8%；低请求率0.1–0.2下端到端增加15.9%–19.2%；Code.Run任务吞吐比SGLang低1.74% |
| 预取消融 | hit0.9时indexer+recall微测最多1.51×；端到端启用decode预取最多+4%；prefill微测最多1.1×，没有独立在线PD端到端消融 |

### 适用性与局限

DeepSeek-V3.2-Exp AWQ 有直接实验；GLM-5 的 DSA 可作为迁移候选，但没有该论文的 GLM serving 数据。Kimi 的 MoBA/KDA/混合 attention 不能默认套用 DSA 的预测边界。GQA/block sparse 需要改元数据粒度和 KV-head 维。没有视频模型实验。

计算瓶颈转移也要计入：论文中 MoE 约占 decode kernel 时间70%，多数层 hit率0.97–0.99，使预取收益受限；更高并发还带来跨DP同步开销。完整 graph 不等于 host总开销为零。若系统已经量化KV或大幅压缩context，offload额外时延可能不值得。

### 待验证

- 用同版DeepSeek/GLM比较graph-friendly管理、host容量、预取三部分收益，固定attention/MoE并行度和SLO。
- 在线P→D传输后直接落D-host，测注册内存、NUMA、PCIe竞争和首个decode step等待。
- 用极端EMA失准、全miss和并发请求测试guaranteed recall、保护槽及跨层映射，不以平均hit率掩盖漏取。
- 下一次读公开ECHO源码时固定SHA，追踪host映射、kernel completion和实际barrier；当前不把论文算法当已核源码。

### 可追溯证据
- [author_reported] 按层GPU缓存、固定元数据和图内管理；EMA/coarse histogram预取之后exact top-k guaranteed recall，PD建议P关闭offload。：[证据](https://www.usenix.org/system/files/osdi26-liu-guangda.pdf)，锚点：§3–5，Fig6–11，PDF7–11页
- [author_reported] 8H20/AWQ、DP8 attention+TP8 MoE；预计算KV吞吐与混合PD延迟实验分开，保留ITL回退、Code.Run负收益和预取最多4%。：[证据](https://www.usenix.org/system/files/osdi26-liu-guangda.pdf)，锚点：§6.1–6.4，Fig12–20，PDF11–15页；Appendix A

### 本地图片
![[agent/research/assets/images/8aef8256bbca6130/250a63e2637e928ddde0.png]]

Fig10–11，PDF11页/正文26页：ECHO原图：decode的TMA/GEMM/prefetch流水与prefill跨Q-block预取，预测不替代最终补回。（[原始来源](https://www.usenix.org/system/files/osdi26-liu-guangda.pdf)）

![[agent/research/assets/images/8aef8256bbca6130/157b31bc6c70fbd2b886.png]]

Fig12，PDF12页/正文27页：ECHO原图：80K–100K输入、8H20、预计算KV；不同并行/容量基线，数字标有效batch。（[原始来源](https://www.usenix.org/system/files/osdi26-liu-guangda.pdf)）
<!-- fetch-tech:evidence-94fecd2c0e2140d474:end -->
