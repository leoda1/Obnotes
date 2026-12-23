# 线性attention的窗口状态量化与补偿向量

<!-- fetch-tech:evidence-1cd42b8475a3c1e365:begin -->
## 2026-11-16 · LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization

来源：[原文](https://arxiv.org/abs/2609.38166) | 原始日期：2026-09-29T17:59:34Z | 状态：preprint | 日报：[[agent/research/weekly/2026-Q4#2026-11-16|2026-11-16]]

### 问题与结论

2026-11-16补读LeapQuant，arXiv:2609.38166v2，原始2026-09-29、v2更新11月10日，预印本，未核实会议录用。作者来自UC Berkeley、UW、MIT、Perplexity AI和NVIDIA。PDF/HTML全文与附录A-E已读，图4/9及表6已目视核对。

目标是GDN/KDA线性attention的recurrent state，不是普通attention的逐token KV。逐步读写FP32状态耗HBM带宽，逐步低精度重写又积累误差。LeapQuant每16token才重新量化，用低位边界状态、高精度窗口更新、少量低秩补偿项共同计算输出。

**论文的压缩checkpoint容量收益与当前公开vLLM插件不是同一部署状态。** 本轮读取公开仓库固定SHA `61434a9941f88b5ce981278184703c62d43d14f3` 的plugin注册、GLM适配、state.py和serve.sh；压缩表示仍借用原FP32 slot，并分配额外窗口数组，且明确拒绝recurrent-state prefix caching。不能安装后就宣称释放论文所述56%显存。

研究有Kimi-Linear-48B和GLM-5.3-Flash数据，但不是Kimi-K3或DeepSeek的直接验证。主表中“近无损”也不覆盖所有任务：GLM附录USACO/OJBench仍有下降，4bit更明显。

### 技术实现

#### 窗口内不反复量化整个状态

一个head状态S为dk×dv，KDA可写为 `S_i=Diag(alpha_i) S_(i-1)+k_i u_i^T`，其中 `u_i=beta_i(v_i-S_(i-1)^T(alpha_i⊙k_i))`。u依赖先前状态，不能仅保存原始v就当成同一递推。

窗口起点固定量化状态S_hat0，缓冲alpha/k/u。令Gamma(a:b)为区间对角decay连乘，则 `S_l=Gamma(1:l) S_hat0+Σ_j Gamma(j+1:l) k_j u_j^T`。计算读出S_l^T x时，边界状态矩阵乘向量加上各record的内积/向量更新即可，不必每token在HBM物化完整S_l。窗口末重构并量化一次；仍有每步低位state读取，不能理解为16步只读一次state。

附录误差递推在**固定层输入与相同coefficients**的前提下分析。减少量化次数降低误差注入频率，但不证明全模型自回归采样轨迹与FP32相同。

#### Compensator Tokens与smoothing

边界用power iteration拟合少量rank-one项，减去后只量化residual。论文8bit默认p=16、r=4、FP16补偿向量、FP32 smoothing scales；6/4bit用r=6。补偿“token”是内部低秩向量对，不是文本token，不产生输出；在下一窗口的真实更新前加入，并随后续decay一起传播，边界重新拟合。

对residual的key行，c取行绝对值均值的平方根并加正floor，C=Diag(c)，量化C^-1 R；读出时对query/decay侧应用C，value量化scale在另一侧恢复。补偿和真实record已在原坐标中，不能再对它们套residual的C。论文式7是窗口边界表示，附录B.3明确两个scale的作用侧。

128×128状态，INT8 payload16384B，两个FP32 scale向量1024B，r4 FP16低秩向量2048B，合19456B，即1.1875B/element、约3.37x相对FP32。这个数不含active window buffer。正文约8KiB的更新buffer不能统一外推KDA：按附录record size，KDA还含dk维decay；公开state.py确实另分配Gbuf/Pbuf/Wbuf/counters，需按实际布局计费。

#### 公开插件的实际边界

仓库README关联同一论文，GitHub license元数据为Apache-2.0，声明vLLM0.30.0插件；只静态核读，未安装。注册代码patch Qwen GDN和`Glm5NextLinearAttention`，不含独立Kimi-Linear注册路径，不能从论文Kimi结果推断公开插件已覆盖Kimi-K3。

`state_views`在原FP32 [slot,head,V,K] storage中建立INT8/scales/FP16补偿的别名；原slot分配大小没被缩小。K/U窗口数组为BF16、KDA decay为FP16，并为全部NS slots分配。带宽减少与allocator释放是两件事。

GLM适配只支持bounded safe gate。pure decode调用kstep再kflush；mixed batch中decode走量化kernel，prefill slots先dequantize回FP32，经原prefill后再quantize。speculative分支对涉及slots整体round-trip并调用原forward，不等于论文的快速decode一直适用于MTP。替换forward保留`eager_break_during_capture`；不能泛称整个插件都是一个完整CUDA Graph。

`get_state`明确在mamba cache mode非none时报错，serve.sh默认`--no-enable-prefix-caching`。检查到的代码是当前集成现状，论文实验实现commit和发布版本的对应仍未知，底层TileLang kernels本轮未逐函数审计。

### 调用逻辑

```text
论文算法：窗口起点
  ├─ INT8 residual + smoothing scales + r个补偿向量对
  └─ 每token
       ├─ 从边界状态与已有records读出，计算本token correction
       ├─ 缓冲decay/key/correction → 输出
       └─ 到窗口末：重构 → power iteration → 新补偿/residual/scale

公开vLLM插件（已核注册/适配层）
  └─ register → patch GLM bounded-KDA _forward
       ├─ get_state：复用原FP32 storage的低位view + 独立window buffers
       │    └─ recurrent prefix cache开启 → 拒绝
       ├─ pure decode → state.decode → kstep → kflush
       ├─ mixed：decode同上；prefill slots dequantize → 原prefill → quantize
       └─ spec decode：涉及slots dequantize → 原forward → quantize
       （不把未审计kernel内部event/stream协议补成虚构调用）
```

### 证据与实验

论文§3/附录B为方法，§4/附录C-E为实验。所有数字是作者报告，没有本机复现。

| 证据 | 条件及实际边界 |
| --- | --- |
| 单层kernel，图7 | 32heads、dk=dv=128，FP32 FLA对照；KDA batch512在B200/PRO6000/5090分别2.41/3.38/3.64x，非模型整体 |
| Decode，图8 | vLLM CUDA Graph基线、context4K；B200 Kimi48B batch512为1.22x，GLM batch320为1.29x；PRO6000的GLM只用8层 |
| 长context附录C | GLM128K也是8层版本、batch256；不能据此宣称完整GLM128K吞吐验证 |
| Offline E2E，图9 | GSM8K/MMLU-Pro/GPQA；Kimi采用Qwen9B的输入输出长度分布模拟workload；GLM为每GPU吞吐，GPQA并发均值10→23，吞吐2.41x混合了容量与kernel收益 |
| Kimi8bit质量，表6 | FP32→Ours：GSM92.1→92.0、AIME67.5→68.3、GPQA70.3→69.8、LCB41.4→41.3、MMLU72.4→72.1，非逐token相等 |
| GLM8bit质量，表6 | USACO74.0→69.1，OJBench58.9→54.8；这两项单run，其余三seed。主表12pair的近无损口径不能覆盖全部附录 |
| GLM4bit | AIME92.2→85.7、LCB85.2→75.3、USACO74.0→44.6；不推荐概括为4bit无损 |
| sampling | GLM temp1/top-p0.95/reasoning max/output327680，Kimi temp1/top-p1/output65536；并发封顶防preemption，部分模型有重复生成截断规则 |

较长窗口p32较p16 kernel变慢，r16补偿甚至只有FP32的0.74x（消融来自小Qwen，不外推目标默认最佳值）。论文摘要PDF写1.57x而arXiv API摘要是1.47x，本条采用具体模型/图表，不复述无条件平均值。完整模型TP/EP、GPU总数、软件commit、warmup和性能重复数未完整披露。

### 适用性与局限

对GLM bounded-KDA有公开适配代码，Kimi-Linear有论文数据；对Kimi-K3、DeepSeek纯MLA/DSA层、H3视频不直接成立。P/D若迁移非窗口边界状态，需要一并传residual、scales、补偿、窗口records与计数，单传量化state不足；这只是由表示推导出的协议需求，论文未测在线PD。

与 [[agent/research/inference/调度与系统/分层KV驻留与逐层前瞻预取|分层KV驻留]] 的区别是这里改变recurrent state表示，不是逐token KV的驻留策略。与 [[agent/research/inference/量化/MoE低延迟dispatch的MXFP8通信与scale布局|MoE通信量化]] 也有不同误差累积与生命周期。

### 待验证

- 对照论文实验commit和公开插件，补prefix checkpoint压缩、slot复用、MTP rollback与P/D跨窗口传输协议。
- 用实际allocator统计FP32保留slot和所有window arrays，区分checkpoint字节、active工作区、HBM读写量与可用并发。
- 针对完整GLM/Kimi大模型测长推理、代码任务、重复生成和抢占；保留USACO/OJBench下降及统计不确定性。
- 固定CUDA/TileLang/vLLM版本，审计底层kstep/kflush的完成、索引/slot复用与异常恢复后，再判断生产适用性。

### 可追溯证据
- [author_reported] p16窗口、rank-one补偿与residual smoothing；固定输入的递推分析不是自回归全模型无损证明。：[证据](https://arxiv.org/pdf/2609.38166v2)，锚点：§3、式3-7、附录A/B；图2/4
- [author_reported] GLM/Kimi有直接数据但截层、长度分布与并发变化需保留；GLM附录部分任务下降，不能统一称无损。：[证据](https://arxiv.org/pdf/2609.38166v2)，锚点：§4、图7-11、表1/5/6、附录C-E
- [code_verified] 低位view借用原FP32 storage并另分配window arrays；get_state拒绝recurrent prefix caching。：[证据](https://github.com/leapquant/LeapQuant/blob/61434a9941f88b5ce981278184703c62d43d14f3/leapquant/state.py)，锚点：state_views、LeapQuantState.__init__、get_state全文
- [code_verified] 注册GDN与GLM bounded-KDA；prefill/spec round-trip，eager break；serve默认关闭prefix cache，无单独Kimi注册。：[证据](https://github.com/leapquant/LeapQuant/blob/61434a9941f88b5ce981278184703c62d43d14f3/leapquant/vllm/glm.py)，锚点：glm.py、plugin __init__.py和serve.sh全文

### 本地图片
![[agent/research/assets/images/3c50d4e4a45d92b2/19c0f29cb001225e2476.png]]

Per-window quantization原图：作者项目原图：逐token与窗口量化。图上误差百分比为方法示意，不是目标模型统一测量值。（[原始来源](https://github.com/leapquant/LeapQuant/blob/61434a9941f88b5ce981278184703c62d43d14f3/assets/per_window.png)）

![[agent/research/assets/images/3c50d4e4a45d92b2/0a2c9a1b2b6ac9f1135c.png]]

图4 PDF第5页：论文图4：边界低位residual、补偿rank-one项和窗口真实更新共同重构状态。（[原始来源](https://arxiv.org/pdf/2609.38166v2)）

![[agent/research/assets/images/3c50d4e4a45d92b2/125a033ff19b9ba561f2.png]]

图9 PDF第9页：论文图9：offline吞吐包含容量和decode收益；GLM为每GPU，Kimi使用另一模型的长度分布。不能当在线PD结果。（[原始来源](https://arxiv.org/pdf/2609.38166v2)）

![[agent/research/assets/images/3c50d4e4a45d92b2/f5394ef17050f2cb925a.png]]

表6 Kimi部分 PDF第18页：论文表6的Kimi-Linear-48B-A3B部分。列依次为GSM8K、AIME、GPQA、LiveCodeBench、MMLU-Pro；只评8bit，非Kimi-K3。（[原始来源](https://arxiv.org/pdf/2609.38166v2)）
<!-- fetch-tech:evidence-1cd42b8475a3c1e365:end -->
