# 流式视频的SLO批处理与分层流水线

<!-- fetch-tech:evidence-80d39879951ef3b13c:begin -->
## 2026-11-29 · StreamDiffusionV2: A Streaming System for Dynamic and Interactive Video Generation

来源：[原文](https://proceedings.mlsys.org/paper_files/paper/2026/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf) | 原始日期：2025-11-10T18:51:28Z | 状态：published_MLSys2026 | 日报：[[agent/research/weekly/2026-Q4#2026-11-29|2026-11-29]]

### 问题与结论

StreamDiffusionV2 本次是历史补读：首次预印本2025-11-10 18:51:28 UTC，v2为2026-02-22，MLSys2026正式论文日期2026-05-18。已读官方14页正文/参考文献和2页补充材料，核对公开代码固定SHA `6961a5cf2045d1dda05a04ef229698bdc04e873a` 的pipeline调度位置。来源作者包括UT Austin、Berkeley、Stanford、MIT等；会议发表状态由官方proceedings确认，奖项仅README提及，本次不据此评级。

它针对**已有causal/few-step Wan视频模型的交互式video-to-video流**，以小chunk降低首帧等待，把不同去噪阶段组成Stream-Batch，再按DiT层分pipeline，避免短序列时SP通信与权重读占比过大。rolling KV、sink/RoPE刷新和运动相关噪声控制维持长流的风格与时序。training-free指这套运行时方法，不表示将任意双向Wan/H3免训练变成因果模型。

最高58.28 FPS（14B）是4×H100、512×512、一步，不是480p或四步；单H100的P99与miss-rate也不是同一个多GPU实验。当前公开block scheduler是opt-in预热后一次校准，README仍列动态负载scheduler为TODO，不能称论文完整在线自适应机制已公开复现。

### 技术实现

#### 延迟预算改变batch和并行方式

离线长clip等待许多输入帧后才开始生成，TTFF包含采集buffer等待和处理时间。系统把 `1×T×H×W` 改为 `B×T′×H×W`，T′保持很小，例如4帧，B用于摊薄权重读取并填满设备；必须满足 `B*T′` 不超过已经到达的输入帧。

论文用 `L(T,B)≈(A(T,B)+P_model)/(η*BW_HBM)` 描述内存受限短chunk的迭代时间，吞吐为 `B*T/L`；n个去噪阶段作为有效batch乘子，写作 `L(T,nB)`。这只是性能近似，不是能直接证明每帧deadline的调度定理：在线排队、抖动、VAE和网络都需计入，论文未给完整控制器伪代码或admission策略。

多GPU把连续DiT层分到不同rank，latent在rank环上走过各stage和去噪阶段；填充后每个micro-step可产出clean latent。首尾rank额外承担stream VAE，均匀分层会失衡，因此测量每rank的DiT和总时间再重分块。SP在短query下减了每卡算量却仍需交换KV/activation，容易更接近内存带宽限制；此结果不否定长序列、高分辨率时SP的价值。

Stream-VAE每次处理短chunk，在3D卷积缓存历史feature维持时间连续性。原论文结果均BF16、无TensorRT和量化；当前仓库后来增加的TAEHV/fast选项不能反向当成原论文计时配置。

#### rolling cache和噪声控制

固定容量rolling KV保留sink锚点和最近token，避免历史无界增长。论文以新chunk embedding与sink的cosine相似度判断刷新，低于阈值τ则更新；RoPE超过阈值后重置相位以减少位置漂移。具体τ、reset周期、旧cache如何同步重定位仍需看实现和实验，不能只按公式假定没有边界误差。

运动控制在论文中对相邻latent计算RMS差 `d_t=sqrt(mean((v_t-v_(t-1))²))`，取时间窗最大值除σ并clip，再用 `s_t=λ*(s_max−(s_max−s_min)*d_hat)+(1−λ)*s_(t-1)` 平滑noise rate。运动大时降低加噪/改写幅度，减轻快速动作的结构破坏。它不是运行RAFT估计运动；RAFT是质量评估warp error的一部分。

公开 `streamv2v/inference.py:51–57` 的对应函数实际读取原始video tensor的相邻帧RMS，窗口最大值除0.2，`new=(init−0.1*d)*0.9+old*0.1`，`current_step=int(1000*new)−100`，包含 `.item()` host取值。可确认策略形态相似，但输入域和常数并非论文所有符号已一一锁定。这里的 timestep变化也不等同每chunk自动改变denoising step数量。

#### 公开的block重平衡有多动态

`InferencePipelineManager` 设置 `schedule_step=(world_size+len(denoising_step_list))*2`，`--schedule_block`默认关闭。达到预热阈值后 `_handle_block_scheduling` all-gather各rank的DiT/总时间，调用 `compute_balanced_split`，广播新分界、迁移KV、更新block区间；随后把schedule flag关闭。

`compute_balanced_split` 以全局平均每block耗时近似，按 `current_count+(mean_rank_time−rank_time)/time_per_block` 调整，round并保证至少一层，再修正总数，最终产生连续 `[start,end)` 区间。它是一次测时启发式，不是持续自适应batch控制，也不是求解严格最小makespan的完整优化器。

计算和通信分stream；接收后显式 `current_stream().wait_stream(com_stream)`，提交send后保留work objects，队列到上限时 `.wait()`，结束drain。本文只核了该层调用与等待位置，未完整审计底层buffer reuse和send的event生命周期，所以不宣称任意异步重排都安全。

### 调用逻辑

```text
视频流输入（论文数据流）
  └─ 收集小chunk，按SLO选择Stream-Batch
       ├─ Stream-VAE encode + 3D卷积历史feature
       ├─ motion差异 → noise scale / timestep
       └─ causal DiT分层pipeline（不同去噪阶段组成batch）
            ├─ 每rank计算本地block，读取sink + rolling KV
            ├─ 通信stream传latent至下一rank
            ├─ 下游compute在相应接收完成后消费
            └─ 最终clean latent → Stream-VAE decode → 输出帧
公开代码的可选分块校准（固定SHA已核）
  └─ run_rank_0_loop() / worker loop达到预热阈值
       └─ _handle_block_scheduling()
            ├─ all_gather总时间和DiT时间
            ├─ compute_balanced_split() → broadcast分界
            ├─ rebalance_kv_cache() → 更新block_num
            └─ 关闭schedule flag（一次校准，不是每步在线重分）
```

### 证据与实验

论文§4为方法，§5.1声明Wan2.1/CausVid、BF16、4×H100 80GB NVLink和4×RTX4090 24GB PCIe；512×512及832×480，1–4步。4090因显存限制不做stream batching，不宜把两平台差异全归为互连。正文未提供足以精确复现实验的commit、完整软件版本、stream并发数、长流样本量和所有controller参数。

| 实验 | 作者结果 | 配置/限制 |
| --- | --- | --- |
| Fig9，14B、4H100、一步 | 512×512为58.28 FPS；480p为39.24 | 同一个模型的两种分辨率，不能互换 |
| Fig9，14B、4H100、四步 | 512×512为31.62 FPS；480p为20.05 | 增步明显降速，不是14B固定60FPS |
| Fig8，1.3B、4H100 | 512×512一步64.52、四步61.57；480p一步44.38、四步42.26 | 正文§5.2.2把42.26/61.57写作一步，与图冲突，本笔记按图 |
| Table1，单H100、512×512、一步在线V2V | mean357 ms、P99 585 ms、1秒预算miss0.2%；CausVid P99 3896 ms、miss99.9% | baseline为CausVid+StreamVAE；采样时长/样本数未明，非4GPU14B服务保证 |
| Fig10，单H100、1.3B、两步 | 16FPS输入TTFF0.47s；30FPS图为0.36s、正文0.37s | CausVid两步、Wan基线50步；18×/约280×不能当纯系统同算量收益 |

Table2的temporal CLIP 98.48→98.51变化很小，warp error78.71→73.31；Table3双模块消融却写73.13，论文没有解释差异，不能取其中更好一个当统一最终值。motion-only使CLIP 98.38→98.36而warp79.51→75.71，体现质量维度权衡。缺少样本数/置信区间，不能称统计显著普遍胜出。

补充材料的roofline使用实测约1.5TB/s带宽与990TFLOP/s峰值，得到ridge660 FLOP/Byte；1.5TB/s不是H100 SXM标称3.35TB/s。按 `C=2048,Lq=1536,Lkv=1536*6,N=30` 与额外流量项得normalized intensity约0.84。它用理想compute峰值和测得带宽混合建模，不能当实际kernel吞吐测量；通信开销也是分布式时间减去理论无通信时间的估算，非精确NIC事件计时。

公开仓库API显示Apache-2.0，固定README与源码可读；HF `jerryfeng/StreamDiffusionV2` 在SHA `2373eb2b39278b3a1aa174964a724ee78ead96f0` 为公开ungated，模型卡标Apache-2.0，包含1.3B/14B checkpoint路径。仓库说明14B offline demo来自CausVid-Plus，本次未下载大权重或核验训练血缘。原始Wan、附加VAE与新checkpoint应分别管理。所有性能为作者报告，本Mac没有GPU复现。已保存Fig7、Fig9与Table1关键图表。

### 适用性与局限

对开放Wan causal视频流，它给出先满足帧级延迟再扩大batch/流水线的路线。对MiniMax H3，因果性、packed音视频token、模态边界与缓存语义均不同，不能直接替换；对文本DeepSeek/Kimi/GLM，短chunk权重带宽和阶段负载平衡是迁移思路，但论文没有文本PD或跨节点KV验证。

与 [[agent/research/inference/kernel计算/视频attention的稀疏与分级精度融合|视频attention联合优化]] 的侧重点不同：本项主要改变输入等待与执行安排，JetDiffusion/Triage主要改变算子和训练配方。低FPS或高TTFF不一定能靠量化一个kernel解决。长流“小时级稳定”的定量证据和各种负载下的动态scheduler仍需补齐。

### 待验证

- 在固定checkpoint、同step、同decoder、同输入帧率下测TTFF、逐帧端到端延迟、deadline miss和每stream FPS，记录会话时长和样本数。
- 核对动态batch控制器是否公开；分别测默认静态分层、一次block校准、持续自适应，并计入迁移KV/重新分块开销。
- 审计底层send/recv、buffer reuse、sink刷新和RoPE重置的完成依赖；在线prompt切换与多小时运行不能仅凭示意图认定安全。
- 对H3先验证因果/模态与VAE接口，单独测音视频同步；不要把Wan V2V吞吐迁移成H3或文本PD指标。

### 可追溯证据
- [author_reported] Stream-Batch/层pipeline、rolling KV及motion noise联合设计；FPS分辨率、步数、GPU数与单卡尾延迟应分开。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf)，锚点：Sections 4–5; Figures 7–10; Tables 1–3
- [author_reported] roofline使用约1.5TB/s实测有效带宽，非H100标称带宽；双stream与rolling cache为设计图，不能替代完成语义审计。：[证据](https://proceedings.mlsys.org/paper_files/paper/2026/file/698cfaf72a208aef2e78bcac55b74328-Supplemental-Conference.pdf)，锚点：Appendices A–D; Figures 19–22
- [code_verified] 公开opt-in校准在预热后重平衡一次即关闭flag，接收后compute等待communication stream。：[证据](https://github.com/chenfengxu714/StreamDiffusionV2/blob/6961a5cf2045d1dda05a04ef229698bdc04e873a/streamv2v/inference_pipe.py#L202-L215)，锚点：_maybe_schedule_blocks; run_rank_0_loop:614–616; _handle_block_scheduling:802–842
- [code_verified] 按平均每block成本和rank时间差调整连续分块，至少一层并修正总量，是启发式而非持续SLO优化器。：[证据](https://github.com/chenfengxu714/StreamDiffusionV2/blob/6961a5cf2045d1dda05a04ef229698bdc04e873a/streamv2v/communication/utils.py#L141-L229)，锚点：compute_balanced_split
- [code_verified] 实现读取输入video相邻帧RMS并映射noise/timestep，不能直接称论文latent域公式全部原样实现。：[证据](https://github.com/chenfengxu714/StreamDiffusionV2/blob/6961a5cf2045d1dda05a04ef229698bdc04e873a/streamv2v/inference.py#L51-L57)，锚点：compute_noise_scale_and_step
- [code_verified] 公开权重卡和代码仓库标Apache-2.0；仓库仍列动态负载scheduler为TODO，训练血缘/附加VAE需分别核。：[证据](https://huggingface.co/jerryfeng/StreamDiffusionV2/blob/2373eb2b39278b3a1aa174964a724ee78ead96f0/README.md)，锚点：model card license and official GitHub README at 6961a5cf

### 本地图片
![[agent/research/assets/images/9f258f2fe8037b24/ee4970dca80b151524ce.png]]

Figure 7：原论文的层pipeline与Stream-Batch数据流：不同去噪阶段的latent在rank间流动，填充之后每micro-step产出。不是文本PD交接图。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf#page=7)）

![[agent/research/assets/images/9f258f2fe8037b24/15843b03648681ece298.png]]

Figure 9：14B在H100 NVLink的吞吐：58.28FPS只对应512×512、一步、4卡；480p同配置39.24，四步分别31.62/20.05。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf#page=8)）

![[agent/research/assets/images/9f258f2fe8037b24/40eeefd193b09e66afad.png]]

Table 1：单H100、512×512、一步在线V2V的延迟与jitter；baseline为CausVid+StreamVAE。0.2% miss只针对1秒预算下该实验，未给长期生产保证。（[原始来源](https://proceedings.mlsys.org/paper_files/paper/2026/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf#page=10)）
<!-- fetch-tech:evidence-80d39879951ef3b13c:end -->
