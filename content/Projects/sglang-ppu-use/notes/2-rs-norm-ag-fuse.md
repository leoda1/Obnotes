# 纯 TP 的 RS、Norm 与 AG 融合

## 1. fwd per layer:

每层先做 attention，再做 MoE。前一层 MoE 的 residual add 延后到本层 input norm，因此周期起点是“上一层 MoE 的 AR”。表中时间由附件逐行求和生成，不含组间空隙；补入的前序 AR 来自完整报告的匹配位置。

这里列的是中间层周期，不是模型第一层。普通纯 TP 的首层先做词表分片 embedding，汇总 embedding 的 AR 后，令 `residual = embedding`，只做 input norm；若直接传入 input_embeds，则跳过 embedding。后续层先得到上一层 MoE 的完整输出 `m = AR(m_partial)`，再执行 `residual = residual + m`、`hidden = RMSNorm(residual)`。AR 归约的是 MoE 输出，已有 residual 走旁路保留；Memcpy DtoD 只是当前 FlagCX 结果回拷，首层和中间层都可能出现。

| trace 行号     | 阶段                  | 当前 kernel 顺序                                       | 做什么                                                 |    耗时（us） |
| ------------ | ------------------- | -------------------------------------------------- | --------------------------------------------------- | --------: |
| 21377 前，报告补齐 | 上一层 MoE 输出归约        | PCCL AR                                            | 当前截段没包含它，下表第2处通信优化会替换它                              |   359.315 |
| 21377        | 上一层 MoE 收尾          | Memcpy DtoD                                        | 归约结果回拷，下一步才加 residual                               |     7.720 |
| 21378        | attention 前残差与 norm | fused_add_rms_norm                                 | 上一层 MoE 输出 + residual；保存新 residual，规范化后送入 attention |    36.080 |
| 21379–21380  | qkv_a 投影            | quant + DeepGEMM（2624 模板）                          | 从 hidden 产生 q_lora、kv latent 和 k_pe                 |   317.476 |
| 21381–21384  | 投影内部 norm           | copy → rms_norm → copy → rms_norm                  | 分别规范化 q_lora、kv_nope，不做 residual add                |    32.959 |
| 21385–21386  | q_b 投影              | quant + DeepGEMM（1024 模板）                          | 生成本 TP rank 负责的 Q heads                             |    60.839 |
| 21387        | MLA Q 转换            | BF16 BMM                                           | q_nope × w_kc，转到 KV latent 空间                       |    27.520 |
| 21388        | 位置编码                | apply_rotary_pos_emb_inplace                       | 同一 kernel 对 q_pe、k_pe 做 RoPE                        |     4.560 |
| 21389–21391  | attention 输入整理      | set_mla_kv_buffer + concat_mla_absorb_q + copy     | 写 KV cache、拼接 Q、整理/补齐 Q 布局                          |    23.920 |
| 21392        | attention 核心        | flash_sparse_prefill_fwd                           | 根据 Q、KV 和已有 top-k 计算 attention                      | 10859.216 |
| 21393        | MLA 输出转换            | BF16 BMM                                           | attention latent 输出 × w_vc，恢复 value 维度              |    32.560 |
| 21394–21395  | o_proj              | quant + DeepGEMM（6144 模板）                          | 投影回 hidden；各卡持有部分和                                  |   155.798 |
| 21396–21397  | attention 输出归约      | PCCL AR + DtoD                                     | 求和各卡 o_proj 部分和                                     |   345.555 |
| 21398        | MoE 前残差与 norm       | fused_add_rms_norm                                 | 完整 attention 输出 + residual；保存新 residual，规范化后送入 MoE  |    40.120 |
| 21399–21403  | MoE：共享专家 MLP        | quant → gate/up GEMM → SiLU×up → quant → down GEMM | 本段共享专家先执行，得到 shared_output                          |   113.478 |
| 21404–21406  | MoE：路由              | gate GEMM + reduction + grouped_topk               | 计算 router 分数、完成 split-K 归约、选择专家及权重                  |    95.599 |
| 21407–21411  | MoE：专家输入排列          | quant + count + ep_scatter×2 + computeBlockInfo    | 本卡按专家排列 token、生成 grouped GEMM 调度信息                  |   111.518 |
| 21412        | MoE：路由专家第一层         | DeepGEMM grouped GEMM（type 3）                      | 计算各专家 gate/up                                       |   375.235 |
| 21413–21415  | MoE：激活与量化           | FlashInfer SiLU×up + quant + computeBlockInfo      | 准备专家 down GEMM 输入                                   |    24.480 |
| 21416        | MoE：路由专家第二层         | DeepGEMM grouped GEMM（type 3）                      | 专家 down 投影回 hidden                                  |   466.314 |
| 21417–21419  | MoE：合并输出            | ep_gather + mul + add                              | 按路由权重合并专家结果，缩放，再加 shared_output；不是 residual add     |   146.518 |
| 21420        | MoE 输出归约            | PCCL AR                                            | 求和各卡 MoE 部分和，接下一层 add norm                          |   351.435 |

单卡上观察到的**这一层 forward 约 13.642 ms**，已包含 attention、o_proj、两次 norm、MoE 和输出归约；其中 attention 核心 **10.859 ms**，占 **79.6%**。

## 2. 融合

核心是在每次拿完一部分 token 去算自己的 norm（有行输入就行），那么就可以 rs 让大家都同时进行原来的一部分 norm，再 ag 成一样的完整输出。

| 通信位置                       | 原路径与 trace 位置                                                                | 优化后                                                                                                                  | 实现来源与可行性                                                                                                                            |
| -------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **1. o_proj → MoE**        | 21396 AR → 21397 回拷 → 21398 residual add + RMSNorm → MoE                     | o_proj → **[RS + 本地 residual add + RMSNorm + AG]** → MoE                                                             | AR 来自 PCCL，add RMSNorm 来自 FlagGems/Triton。可写成一个通信融合 kernel；每卡只 norm 约 T/16 行，随后 AG 完整 hidden 给原 MoE                                 |
| **2. MoE → 下一层 attention** | 21420 AR → 下一层回拷、input add norm、quant、qkv_a、q/kv norm；截图开头 21377–21384 是同类路径 | MoE → **[RS + 本地 residual add + RMSNorm]** → quant、qkv_a → **[q/kv RMSNorm + K 侧 RoPE + 布局整理 + AG]** → q_b、attention | AR 来自 PCCL，norm/RoPE 来自 FlagGems/Triton，copy 来自 ATen。可做两端融合，中间复用 SGLang quant 和 DeepGEMM，均只处理本地约 T/16 行；需从联合 RoPE 中拆出 K，Q 侧留在 q_b 后 |

方括号表示单个候选融合 kernel。因此两处通信位置合计可对应三个融合 kernel，中间的 qkv_a 不融合。两处 AR 分别变成一组 RS+AG：第一组汇齐 6144 维 hidden 给 MoE，第二组汇齐 q_lora、KV 共 2624 维给原 TP attention。q_b 前已恢复全 token，attention 的 head 分工和 padding 本轮不变。

两处都按相同行范围计算 residual，每卡只保存自己的 residual 行；AG 汇集的是归一化 hidden 或 q_lora/KV，**无需每层额外 AG 完整 residual**。首层初始化、末层 final norm、切换到原路径时另做布局衔接。RoPE 使用原 positions，尾部 token 使用有效行掩码。

MoE 的输入归约和 norm 改动，但共享专家、router、路由专家的 GEMM 与激活保留；它们仍接收完整 token 输入。需要执行 DSA indexer 的层另有 hidden 分支，暂走原路径，切换成本计入下节预算。依赖关系允许上述融合，具体通信协议和数值舍入仍需实现验证。

```text
本层 o_proj 部分和
  -> 第1处：[RS + residual add + norm + AG]
  -> 完整 hidden -> 原 MoE 计算 -> MoE 部分和
  -> 第2处：[RS + 下一层 residual add + input norm]
           -> quant -> qkv_a GEMM（本地 token，现有实现）
    第3处   -> [q/kv norm + K 侧 RoPE + AG]
  -> 完整 q_lora/KV -> q_b -> Q 侧 RoPE -> attention -> o_proj
  -> 下一层第1处
```

![[2-rs-norm-ag-fuse 2026-10-28 11.20.13.excalidraw.svg]]

## 3. 预估收益

2.2%，大头还是在 attn 的计算问题上。

| 项目                                                  | 本次 TP（us） | 小行数参考（us） |    可省预算（us） |
| --------------------------------------------------- | --------: | --------: | ----------: |
| o_proj 后、MoE 前的 add norm                            |    40.120 |     6.239 |      33.881 |
| 两处 AR 回拷，假设新路径直接写目标                                 |    15.400 |     0.000 |      15.400 |
| attention 前 add norm + quant + qkv_a + 两组 copy/norm |   386.515 |    51.920 |     334.595 |
|                                                     |           |           | **383.876** |

# 4. 写法

## fuse rs + nrom + ag


# 5. sglang 接入
