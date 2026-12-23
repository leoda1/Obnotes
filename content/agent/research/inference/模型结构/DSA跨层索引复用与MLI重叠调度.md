# DSA跨层索引复用与MLI重叠调度

<!-- fetch-tech:evidence-d01839a9dc4b4da90a:begin -->
## 2026-11-11 · Multi-layer Indexer: Overlapping Selection and Attention in DeepSeek Sparse Attention

来源：[原文](https://arxiv.org/abs/2611.03768) | 原始日期：2026-11-02T15:46:01Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-11|2026-11-11]]

### 问题与结论

2026-11-11 补读 Writer AI Research 的 Multi-layer Indexer（MLI），arXiv `2611.03768v1`，首次提交 2026-11-02。已读取全文及附录 A-K，下载 PDF 核对图2、表1/5并裁切原图。arXiv 作者备注称已获 NeurIPS 2026 LCFM workshop 接收；不是 NeurIPS 主会论文，今天没有独立核实 workshop 日程。

DSA 的 sparse attention 只读取 top-2048 KV，但 lightning indexer 仍扫描整个 prefix。MLI 让当前层使用同一 decode step 中较早 full layer 的 selection，将自己的 indexer 放到 side stream，供后续 full layer消费。**保留 indexer 算法不等于模型输出无损：消费 selection 的层变了。** 它与 IndexCache 的减少 indexer 层数互补，收益主要出现在长上下文、低并发；不是 P→D 网络迁移优化。

本条新增“索引计算与消费解耦”的主题，与 [[agent/research/inference/调度与系统/分层KV驻留与逐层前瞻预取|分层KV预取]] 和 [[agent/research/inference/kernel计算/DeepSeek与GLM DSA的D576稀疏MLA与E4M3 KV|DSA底层attention]] 分别对应调度、数据驻留和计算三个层次，不把收益相加。

### 技术实现

#### 索引依赖如何移开

记 F 为仍运行 indexer 的 full layers，保留率为 `1/r`；p(l) 是不晚于层 l 的最近 full layer，pi_d(f) 沿 F 向前回退 d 个 full layers。论文式(2)定义层 l 消费 `S[pi_d(p(l))]`。这里 d 是 lag 深度，top-k 的 k 固定2048，两者不要混淆。d=0 对应原 DSA/IndexCache；d>=1 时当前 full layer的 attention不再等自己的扫描。开头没有前驱的 d 个 full layers按原顺序运行，每个 decode step至少留下首个串行扫描。

各 full layer仍根据自己的 hidden state计算当前 token的索引；不跨 decode token复用旧 selection。邻层 top-k 的 Jaccard相似度只是经验动机：GovReport上 DeepSeek-V3.2约0.42、GLM-5约0.26，不能由这个值推导无损保证。

#### Stream、Graph与生命周期

按正文 §3.2/图2：h_l ready后在第二条CUDA stream发起该层 indexer projections、paged index-key扫描、top-k；main stream以已有selection完成 sparse MLA、输出投影和MoE。在首个消费者层 join side stream，保留indexer输入及输出引用直到join，防止allocator提前复用。每层registry保存selection；整个依赖图一次capture后replay。论文没有给出这里实际event/API函数名，本次也未逐行阅读仓库实现，下面仅画论文数据流。

默认deferred-stream方案保留production kernels；另有将attention和indexer scan放进同一launch的融合实现。表1在DeepSeek上使用更快的融合版、GLM上使用更快的stream版，**不能把表1全部数字归因于双stream**。融合版在64请求时比stream约慢20%，表5改用stream。

#### 可选蒸馏及文档歧义

只训练保留层indexer，约0.5%参数；损失为消费者teacher分布的`0.5 KL + 0.5 ListMLE(top-2048排名)`，backbone冻结。附录K报告GovReport、每步512 query rows、8条token stream、DeepSeek32768/GLM16384长度、300步AdamW、lr=1e-3、无weight decay、clip1、seed0，两台H200节点；这些是训练成本，不是免费推理优化。

v1有需回到源码核实的歧义：§3.1/图2描述当前层indexer读取h_l并将selection交给下一full layer；附图3的说明却写下一层indexer与当前attention读同一hidden state。附录K的消费者区间`l+1...l'-1`也与式(2)和§3.3“下一full layer开始消费”不完全对应。本文以正文式(2)/图2解释核心方法，蒸馏跨度不当作已核实实现。

### 调用逻辑

```text
论文数据流：一个decode token，lag d=1
  ├─ 第一个full layer：indexer -> top-2048 -> attention（串行）
  └─ 后续full layer l，h_l ready
       ├─ main stream：使用前一个full layer的selection
       │    └─ sparse MLA -> output projection -> MoE
       └─ side stream：本层indexer projections -> 扫L行index cache -> top-k S_l
            ├─ 保留输入/selection引用，registry携带结果
            └─ 下一full layer首次消费S_l前join
                 └─ CUDA Graph capture记录跨stream依赖 -> 后续step replay
```

图2为上述机制原图。不是从函数名反推的源码调用图，也没有表示跨节点KV已传输完成。

### 证据与实验

§4/附录A：FP8 checkpoint的DeepSeek-V3.2（61层、attention heads128/index heads64）和GLM-5（78层、64/32）；单节点8×H200 141GB，SGLang0.5.16 overlay、TP8、FP8 KV、CUDA Graph，全臂同节点同job。单请求输入10K/60K/120K及DeepSeek128K、GLM195K（199680tokens），输出128tokens。满KV实验先warm radix prefix，再按KV容量选择并发、输出1024tokens，测第二轮decode；没有跨节点PD网络、SLO或混合到达过程实测。

| 条件 | 基线 | 方法与结果（作者报告） |
| --- | --- | --- |
| DeepSeek128K，单请求 | 原模型85.5 tok/s | IC1/4为+22.7%，IC1/4+MLI融合为+32.3%，同保留率相对约+7.82% |
| GLM195K，单请求 | 原模型65.0 tok/s | IC1/4为+17.7%，IC1/4+MLI stream为+23.7%，相对约+5.10% |
| DeepSeek10K，满KV64请求 | 原模型1760.5 tok/s | MLI单独-2.2%；IC1/4为+6.1%，叠MLI仅+2.7% |
| DeepSeek128K，满KV6请求 | 原模型314.2 tok/s | MLI单独+9.8%；IC1/4+MLI为+23.6%，IC1/4为+21.4% |
| Attention DP8，单请求 | DeepSeek128K / GLM195K | MLI单独仅+3.9% / +5.8%，不能沿用TP8 headline |

“HBM竞争限制重叠”是作者由并发/lag/priority消融作出的解释，§5.2明确未直接profile带宽。overlay的IndexCache基线比stock慢0.4%-1.1%，轻微收益需要扣除此偏差。首尾base drift gate阈值2%，报告观测0.4%内；重复测量及paired bootstrap见附录I/J。

质量表的数值是**相对原模型score的百分比变化，不全是绝对百分点**。例如DeepSeek MLI的RULER由0.975到0.954，约-2.1%相对、约-2.1pp绝对，其他行不能混用。GLM IC1/16的RULER0.941到0.365，为-61.3%相对，而非下降61.3pp。Table10中DeepSeek MLI的RULER相对区间[-4.1,-0.2]%排除0，不能宣称所有质量差异都在噪声内。轻度保留率蒸馏也可能更差；极端1/32仍有召回坍塌。

LongBench为11任务×100样本；RULER234样本；LBv2为503题、non-thinking、128token答案预算，base DeepSeek约6%因解析/截断计错。自己的greedy continuation PPL只是漂移指标，下降也不能直接叫质量提高。论文前文“1/r比1/(2r)保留更少”的一句与定义相反：1/r实际保留两倍indexers，以定义和表为准。

### 适用性与局限

有直接实证的是DeepSeek-V3.2与GLM-5，GLM-5.1为作者架构迁移判断，GLM-5.2明确未评估，Kimi未测。MLI仅改变decode，prefill不额外加速。附录E/H对IndexCache prefill配置的措辞也需结合代码和配置确认，不把此论文当线上TTFT改善证据。

P/D系统可在D侧试验，但index-key/latent cache完整到达、graph地址稳定及请求取消时side stream排空仍是额外集成工作。保持selection计算一致只说明同一indexer相对串行实现的数值，不保证每层attention仍看到原来那组KV。本Mac未运行论文代码/GPU测试。

### 待验证

- 冻结作者仓库SHA，追registry的请求身份、side-stream事件、引用持有和取消排空，澄清附图3/附录K跨度歧义。
- 分开复测TP8/attention-DP8、单请求/满KV、stream/fused，报告D侧TPOT/P99与真实PD的TTFT。
- 实测HBM和SM占用，不能只用并发消融确认带宽归因；高优先级stream和更深lag目前无稳定收益。
- 按相对百分比与绝对pp两种单位报告质量，覆盖LongBench/RULER/LBv2及不同seed；核验蒸馏是否真的改善选定保留率。

### 可追溯证据
- [author_reported] MLI通过改消费层移动索引依赖，跨stream引用需持有到join；图/蒸馏跨度歧义已标记，未虚构代码函数。：[证据](https://arxiv.org/html/2611.03768v1#S3)，锚点：§3.1式2、§3.2、图2；附图3/附录K的不同表述
- [author_reported] 单节点8H200/TP8/FP8 KV；stream与fused按模型和并发区分，满KV先warm prefix，无在线PD实测。：[证据](https://arxiv.org/pdf/2611.03768v1)，锚点：§4/5，表1/5/6/7，附录A/C/D/F
- [author_reported] 质量表是相对score变化；RULER有显著下降、蒸馏不总有益，LBv2答案预算/解析和prefill措辞均需保留。：[证据](https://arxiv.org/pdf/2611.03768v1)，锚点：表2/8/10/11、附录H/I/J/K

### 本地图片
![[agent/research/assets/images/01ebc9be23844614/4d44bdab4f48d5ba0d2f.png]]

图2（PDF第4页裁切）：论文图2：主stream消费较早层selection，side stream生产供后续层使用的索引；首次消费前join。按正文数据流解释，非源码函数核实。（[原始来源](https://arxiv.org/pdf/2611.03768v1)）

![[agent/research/assets/images/01ebc9be23844614/3d582cd7d687d7a29ac3.png]]

表1（PDF第6页裁切）：单请求表1：DeepSeek使用融合版，GLM使用stream版；各百分数相对同格base，不是相互之间的speedup。（[原始来源](https://arxiv.org/pdf/2611.03768v1)）

![[agent/research/assets/images/01ebc9be23844614/7ae5a9f14cca0957369c.png]]

表5（PDF第13页裁切）：满KV表5：按context选择并发，先warm prefix再decode；DeepSeek10K/64请求的MLI单独为-2.2%。（[原始来源](https://arxiv.org/pdf/2611.03768v1)）
<!-- fetch-tech:evidence-d01839a9dc4b4da90a:end -->
