# DSA索引器的在线筛选与相邻query的KV复用

<!-- fetch-tech:evidence-2582fe9d8a9acab95c:begin -->
## 2026-11-15 · LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel in Long-Context Sparse Attention

来源：[原文](https://arxiv.org/abs/2607.11976) | 原始日期：2026-07-13T03:53:56Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-15|2026-11-15]]

### 问题与结论

2026-11-15补读LiteTopK，arXiv:2607.11976v5，原始2026-07-13、v5更新2026-11-08，当前为预印本，未核实顶会录用。作者机构为NTU、ETH Zurich、香港中文大学。本条已读PDF全文、附录A/B，并目视核对公式、表1-3和图4。

DSA先计算每query对历史keys的indexer分数，再top-k；完整score矩阵的HBM写回、重读与临时空间成为长上下文瓶颈。LiteTopK仍计算所有可见keys的分数，但把筛选融合进去，只保存候选。LiteDSA则另行复用相邻query重叠的KV，属于attention阶段优化。

**论文表格报告保守阈值实现；当前关联PR主推预测阈值版本，不能混用实验。** 标题摘要的最大1.49x prefill收益属于Hy-4的CP配置；在SGLang TP8/CP8下，GLM-5.2和DeepSeek-V4-Flash的1M上下文均为1.17x。Decode端到端最多1.04x，远小于局部kernel倍率。没有线上P/D网络或Kimi实测。

### 技术实现

#### Sample-filter-select不省略完整score扫描

DSA分数为 `I(t,s)=Σ_h w(t,h)·ReLU(q(t,h)^T k(s))`。ReLU后的各head权重可以为负，所以最终分数也可能为负，不能假设所有indexer输出非负。

采样得到每query的score范围，减去query参考值以缓解大公共偏移造成的数值损失。论文描述过规则间隔/固定位置采样，也讨论随机采样相对前一chunk hot-key采样更有利于persistent预取；不能把这些都概括为同一种独立均匀随机采样保证。

保守方案对采样score范围建立等宽histogram，用采样集合第k大值所在bin的下界作初始门槛。子集第k大不高于全集第k大，这是保守性的直觉，前提是采样数、有限值及边界处理有效。扫描中持续统计候选，空闲warp更新threshold bin；旧门槛较松，只额外收候选。论文称更新不加barrier，仍需实际实现的内存可见性和候选容量管理，不能从算法描述推出任意CUDA实现无竞态。

令δ为bin宽的倒数，保守实现将 `B=(I-s_min)δ` 并入现有加权FFMA：预缩放w并把accumulator初始化为 `-s_min·δ`，减少逐score额外操作。δ>0时精确算术排序不变；浮点rounding、ties、零range、NaN/Inf处理不能由此自动保证。每lane的shared staging批量排入global候选区，减少全局原子计数竞争；满lane还有直接排出路径。

预测方案令可见key数N、有效样本数S、目标数k，`j=kS/N`，采用 `j'=ceil(j+4√(2j))` 对应样本rank的score作门槛。更大的样本rank降低阈值，安全余量系数是经验选取，统计解释依赖独立均匀近似。它通常候选更少，用ballot标记survivors、drain warps压紧写出；但门槛过高会少于k，必须有正确回退。论文没有充分展开容量溢出、ties及每个框架的recovery细节，不能只见“fallback”就认定当前所有代码exact。

Decode实现也不同：query少时主要节省selection，使用score位表示分bin、CTA内histogram和后续汇总，而非直接照搬prefill采样pipeline。

#### LiteDSA复用KV，但保持各query自己的集合

16个相邻query将top-k位置用bitmap/atomicOr去重，得到共享union列表，再建立query-major membership mask。每query对不属于自身集合的key设为负无穷后softmax，因此共享的是加载和部分计算，不是把所有query都改为注意整个union。收益依赖选中集合重叠；重叠低时，union构建与多余计算可能抵消收益。

与 [[agent/research/inference/模型结构/DSA跨层索引复用与MLI重叠调度|MLI跨层索引复用]] 不同：LiteTopK在同一层减少score物化，LiteDSA跨相邻query复用KV，MLI跨层借用selection。三者不能直接叠乘速度或共用精度结论。

### 调用逻辑

以下为论文算法流程，不是已审计的当前PR API。

```text
DSA prefill query块
  ├─ 采样keys → query参考值/score范围
  ├─ 保守histogram下界 或 预测quantile阈值
  └─ 完整扫描所有可见keys
       ├─ Tensor Core score + CUDA Core ReLU/加权
       ├─ 在线筛选 → shared staging → 批量global候选写入
       │    ├─ 保守方案: 空闲warp更新threshold bin
       │    └─ 预测方案: ballot + drain；不足k需recovery
       └─ 候选top-k → 输出每query的选中位置
            └─ 可选LiteDSA
                 ├─ 16相邻query → bitmap去重union
                 ├─ 构建每query membership mask
                 └─ 共享KV加载 → 非成员设-inf → softmax/PV

Decode变体: score扫描同时更新局部histogram
  └─ 汇总CTA histogram → threshold bin → 最终selection
```

### 证据与实验

§3.2/3.3为方法；§4.1/4.2、表1-5与图3/4为实验。E2E使用8×B200、FP8 checkpoints、WikiText prompt、batch1；附录表5列GLM TP8/EP8、DeepSeek-V4-Flash TP8/EP1，另有SGLang TP8/CP8。单GPU实验描述179GB显存、CUDA12.8，时长平均20次；完整framework commit、driver、warmup、网络拓扑与各项计时细节不足。

| 结果 | 条件及限制 |
| --- | --- |
| GLM 1M prefill，表1 | vLLM145.81→113.27s（1.29x）；SGLang148.87→108.56s（1.37x）；Megatron136.29→113.18s（表列1.20x） |
| DeepSeek 1M prefill，表1 | vLLM53.12→48.50s（1.10x）；SGLang73.06→53.12s（1.38x）；Megatron63.89→54.75s（1.17x） |
| TP8/CP8，表2 | GLM24.62→21.11s、DeepSeek13.61→11.60s，均1.17x；1.49x来自Hy-4，不挪给三目标 |
| Indexer微测 | B200、GLM首层真实激活、8192query、1M keys、k2048：37.78ms vs vLLM51.25/SGLang64.85ms；辅助空间约2.84GB vs全矩阵约32GB |
| LiteDSA图4 | B200、8192query、k2048、1M context：attention1.56→0.86ms，排除Indexer-TopK；表1只替换indexer，不能把1.81x乘到E2E |
| Decode表4 | GLM/SGLang/8B200为1.03-1.04x；表没充分说明生成token数等，不能当作ITL或单token秒数 |
| 质量表3 | 两针检索，四长度bucket分别50/20/10/5实例并对位置平均；最大差0.29百分点；不等于代码/推理全任务无损 |

作者报告保守实现所测top-k recall100%；预测实现的样本门槛/recovery和有限精度ties必须分开验证。正文给GLM倍率下限1.21与表1的1.20略有差异，本条依表记录。附录图5的子图layer号与caption不一致，不据该图断言具体层编号。

关联PR元数据中SGLang #47469已merged、vLLM #65920仍open；今日只读它们的描述/候选信息，没有完整审计PR，论文预印本和集成状态分开记录。

### 适用性与局限

DeepSeek/GLM native DSA长上下文P侧直接有实验；释放score workspace可能改变batch容量，但没有并发PD服务或KV传输收益证据。Kimi的MoBA/KDA结构不能仅因有top-k就套用，尤其recurrent state不适用此score矩阵机制。

全扫描仍在，网络KV量不会因只物化候选自动减少。低context、低重叠query或已有更强融合kernel时收益可能缩小；“without compromising capabilities”限于所测检索指标。模型权重、网络协议及原来的sparse集合没有被此论文重新训练。

### 待验证

- 固定两种实现源码SHA，核对采样重复/不足k、histogram重复计数、buffer overflow、ties、极大offset、非有限值与GPU recovery。
- 分别测indexer、候选selection、union和attention；区分warm/cold L2与workspace预留，不把微测最佳配置当生产默认。
- 在目标模型不同层、CP/EP布局、长短混合/并发PD下测TTFT/ITL、KV容量及端到端质量；补Kimi适用性证据。
- 为论文表3之外的代码生成、长推理和prefix复用建立质量对照；勿将近似模式的少数遗漏写成exact ties。

### 可追溯证据
- [author_reported] 保守histogram与预测quantile不同，仍完整扫描keys；LiteDSA union保留每query mask；预测需recovery。：[证据](https://arxiv.org/pdf/2607.11976v5)，锚点：§3.2/3.3、PDF第5-7页；附录A/B
- [author_reported] 8B200/FP8/batch1，表格保守实现；GLM/DeepSeek CP8均1.17x，decode最多1.04x；质量只覆盖所列检索测试。：[证据](https://arxiv.org/pdf/2607.11976v5)，锚点：§4.1/4.2、表1-5、图3/4

### 本地图片
![[agent/research/assets/images/3ee84af76a73b460/47e95353088f3f82e33b.png]]

表1 PDF第7页：论文表1：8B200、FP8、batch1长上下文prefill；模型与framework各有不同收益，保守实现结果。（[原始来源](https://arxiv.org/pdf/2607.11976v5)）

![[agent/research/assets/images/3ee84af76a73b460/6af42173488f5adcb6df.png]]

表2/3 PDF第8页：论文表2/3：CP8下GLM/DeepSeek的1M收益均1.17x；两针检索样本有限，不能当全任务无损保证。（[原始来源](https://arxiv.org/pdf/2607.11976v5)）

![[agent/research/assets/images/3ee84af76a73b460/b7d280135ef5860ee9d7.png]]

图4 PDF第10页：论文图4：LiteDSA单独attention微测，不包含indexer/top-k，不应与prefill倍率相乘。（[原始来源](https://arxiv.org/pdf/2607.11976v5)）
<!-- fetch-tech:evidence-2582fe9d8a9acab95c:end -->
