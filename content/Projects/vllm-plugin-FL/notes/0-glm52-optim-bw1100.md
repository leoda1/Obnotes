> 代码基准：`FlagTree-ld` (`fuse_kernel`, `python/tutorials/tle/10-intra-node-rs-norm-ag.py`，PPU 保留原 BF16 `qkv_norm_ag_kernel`，HCU 走 `qkv_norm_fp8_ag_kernel`) + `vllm-fuse-ab` (`fuse_a.py` / `fuse_b.py` / `deepseek_v2.py.diff`)。  
> 模型：GLM-5.2，78 层（3 Dense + 75 MoE，其中 21 层带稀疏 Indexer），TP8，H=6144，T=8192 时每卡本地 `R = T/8 = 1024` 行。

---

## 0. 全局流水线

```mermaid
flowchart TD
    OP["o_proj (reduce_results=False)<br/>partial [T, 6144]"] --> FA["位置 A<br/>rs_norm_ag_kernel<br/>(DO_AG=True, QUANT=True)<br/>+ 本地 gate/topk + 64B/row AG"]
    FA -->|"q_fp8 [T,6144], s [T,1]<br/>tw/ti [T,8]<br/>residual[b:e] 原地更新"| MOE["FusedMoE (reduce_results=False)<br/>shared + routed 复用 FP8<br/>输出 partial [T, 6144]"]
    MOE --> FB1["位置 B 第一段<br/>rs_norm_ag_kernel<br/>(DO_AG=False)"]
    FB1 -->|"y_local [R, 6144] BF16<br/>residual[b:e] 原地更新"| PROJ["本地 R=T/8 行投影<br/>fused_qkv_a_proj<br/>(+ wk_weights_proj 仅 indexer 层)"]
    PROJ -->|"qkv_local [R,2624]<br/>(+ kw_local [R,160])"| FB2["位置 B 第二段<br/>qkv_norm_fp8_ag_kernel<br/>混合精度 int32 AG + 分流写回"]
    FB2 -->|"q_c FP8+s / kv_c / k_pe / kw"| ATTN["下一层 Attention / Indexer<br/>(全量 T 行)"]
```

- **残差分片不变量**：同时开 Fuse A+B 时 `GATHER_RESIDUAL=False`。每卡只原地读写自己负责的 `residual[b:e]`，从 Layer 3 位置 A 串联到 Layer 77 末层 `final norm`，全程零残差 AG。
- **回退条件**：`T <= 128`（`VLLM_HCU_FUSE_A_NATIVE_MAX_TOKENS`）、CUDA Graph capture 或 `residual` 非连续时，回退原生 NCCL AllReduce。

---

## 1. 位置 A（`o_proj` 后 → MoE 前）

- **范围与有无 Indexer**：命中全部 75 个 MoE 层（Layer 3–77，`o_proj` 设 `reduce_results=False`）。Indexer 只在 Attention 内部参与选词，`o_proj` 输出和下游 MoE 完全一致，**无/有 Indexer 层走完全相同的路径**。
- **核心做法（`VLLM_HCU_FUSE_A_QUANT=1`）**：
  1. `rs_norm_ag_kernel(DO_AG=True, QUANT=True)`：先做 RS（HCU 默认 `twoshot`）归约 partial sum，每卡对自己 `R` 行做 `x += residual[b:e]`（原地写回）+ RMSNorm，**本地写 BF16 `y_local [R, 6144]`**（不广播），同时做 per-token FP8 量化打成 `1537 int32/行`（`6148 B/行`，比 BF16 省 50% 通信）做 AG，输出全量 `q [T, 6144]` + `s [T, 1]`。
  2. **本地路由 + 小 AG**：用本地 BF16 `y_local` 算 `moe.gate` + `moe_fused_gate`（算力降为 1/8，保持 BF16 精度），`_gather_rows` 把 `topk_weights/ids`（64 B/行）打包做一次 NCCL AG。
  3. **MoE 复用**：`FusedMoE.gate` 置 `None`，shared 和 routed 共用 `(q, s)`（消除 75 次独立输入量化），传 `empty_like(hidden_states)` 占位（依赖 `enable_fuse_silu_mul_quant=True` 不读原张量）。末层 `final norm` 固定走 `hcu_fuse_a_rs_norm_ag(..., gather_residual=False)`。

```mermaid
flowchart TD
    OP["o_proj (FP8 GEMM, reduce_results=False)<br/>Cijk_Alik_Bljk_F8BS...WGM5_bias_channelwise<br/>→ partial x [T, 6144] BF16"] --> KA["rs_norm_ag_kernel (DO_AG=True, QUANT=True)<br/>① RS: 跨卡归约 partial x (twoshot/ring)<br/>② Owner R=T/8 行: x += residual[b:e] (原地写回) → RMSNorm → y_local [R,6144] BF16<br/>③ Owner R 行: per-token FP8 量化 → 打包 1537 int32/行 (6148 B)<br/>④ FP8 AG: 广播全量 q [T,6144] FP8 + s [T,1] FP32"]

    KA -->|"y_local [R, 6144] BF16 (仅本地)"| GATE["本地路由 (1/8 计算量)<br/>moe.gate(y_local) + moe_fused_gate_kernel_gourp1<br/>→ tw_local [R,8] FP32, ti_local [R,8] INT32"]
    GATE --> GR["_gather_rows (64 B/行)<br/>CatArrayBatchedCopy → nccl AllGather → slice<br/>→ tw [T,8], ti [T,8]"]

    KA -->|"q [T,6144] FP8 + s [T,1] FP32 (复用)"| SHARED["Shared Expert (跳过输入量化)<br/>gate_up FP8 GEMM → fuse_silu_mul_quant → down FP8 GEMM"]
    KA -->|"q [T,6144] FP8 + s [T,1] FP32 (复用)"| ROUTED["Routed Experts (Marlin FP8, 跳过输入量化)"]
    GR -->|"tw [T,8], ti [T,8]"| ROUTED

    SHARED --> ADD["triton_poi_fused_add_mul<br/>shared + 2.5 × routed<br/>→ partial [T, 6144] BF16 (不归约)"]
    ROUTED --> ADD
    ADD --> NEXT["送入下一层 位置 B 第一段<br/>(或末层 final norm)"]
```

---

## 2. 位置 B 第一段（MoE 后 → 本地投影前）

- **范围**：命中 Layer 4–77 共 74 处（56 无 Indexer + 18 有 Indexer），上一层 MoE 设 `reduce_results=False`。
- **核心做法**：复用 `rs_norm_ag_kernel(DO_AG=False, QUANT=False)`，只做 **RS + 本地 `residual[b:e]` 更新 + RMSNorm**，不做 AG 直接退出，每卡只吐自己 `R=T/8` 行 BF16 `y_local [R, 6144]`。把原本全卡重复算的 `fused_qkv_a_proj` / `wk_weights_proj` 算力压到 **1/8**，并把 AG 推迟到维度缩窄后的第二段。
- **有无 Indexer 差异**：第一段 kernel 本身完全相同，分叉在紧接着的本地投影——无 Indexer 层只跑 `fused_qkv_a_proj`（FP8 GEMM）；有 Indexer 层额外跑 `wk_weights_proj`（**BF16 GEMM**，必须消费 BF16 `y_local`）。

```mermaid
flowchart TD
    PREV["上一层 MoE 输出 (reduce_results=False)<br/>partial x [T, 6144] BF16<br/>+ residual[b:e] (来自上一层位置 A)"] --> FB1["位置 B 第一段: rs_norm_ag_kernel (DO_AG=False, QUANT=True)<br/>① RS: 跨卡归约 partial x (twoshot/ring)<br/>② Owner R=T/8 行: x += residual[b:e] (原地写回, 供本层位置 A)<br/>③ Owner R 行: FP32 RMSNorm → y_local [R, 6144] BF16 (无 AG)<br/>④ Owner R 行: 本地 per-token FP8 量化 (_quant_row_min_scale)<br/>s = max(amax/448, 1/(448·512)), q = y·(1/s), 与 vLLM QuantFP8 同口径<br/>→ y_fp8 [R, 6144] FP8 + y_scale [R, 1] FP32 (不打包, 不远端写)"]

    subgraph NoIdx["无 Indexer 层 (56 处, KW=0)"]
        direction TB
        Y1["y_fp8 [R, 6144] + y_scale [R, 1]"] -->|"x_and_scale_quanted<br/>(跳过原输入量化 triton_red_fused__to_copy_abs_clamp_max_mul_reciprocal_unsqueeze_0)"| QKVA1["fused_qkv_a_proj (FP8 GEMM, 1/8 算力)<br/>→ qkv_local [R, 2624] BF16"]
        QKVA1 --> TO2A["送入位置 B 第二段<br/>qkv_norm_fp8_ag_kernel (HAS_KW=False)"]
    end

    subgraph HasIdx["有 Indexer 层 (18 处, KW=160)"]
        direction TB
        Y2["y_fp8 [R, 6144] + y_scale [R, 1]"] -->|"x_and_scale_quanted<br/>(跳过原输入量化 triton_red_fused__to_copy_abs_clamp_max_mul_reciprocal_unsqueeze_0)"| QKVA2["fused_qkv_a_proj (FP8 GEMM, 1/8 算力)<br/>→ qkv_local [R, 2624] BF16"]
        Y2B["y_local [R, 6144] BF16"] -->|"直接吃 BF16"| WK2["indexer.wk_weights_proj (BF16 GEMM, 1/8 算力)<br/>Cijk_Ailk_Bljk_BBH_MT64x64x64...WGM1<br/>→ kw_local [R, 160] BF16"]
        QKVA2 -->|"qkv_ptr"| TO2B["送入位置 B 第二段<br/>qkv_norm_fp8_ag_kernel (HAS_KW=True)"]
        WK2 -->|"kw_ptr"| TO2B
    end

    FB1 --> Y1
    FB1 --> Y2
    FB1 --> Y2B
```

---

## 3. 位置 B 第二段（`qkv_norm_fp8_ag_kernel`）

### 3.1 逐张量精度与通信账

| 子张量 | 宽度 | 下游消费者 | AG 线上格式 | 原因 |
|---|---:|---|---|---|
| `q_c` | 2048 | `q_b_proj` + `indexer.wq_b`（均 FP8 GEMM） | **FP8 + FP32 scale**（2052 B/行） | 下游无人吃 BF16；消 AG 后量化且通信减半 |
| `kv_c_normed` | 512 | `concat_and_cache_mla` | **BF16**（1024 B/行） | 需 BF16 latent 进 KV cache 量化写页 |
| `k_pe` | 64 | `rotary_emb` → KV cache | **BF16**（128 B/行） | 需先做 RoPE |
| `kw`（仅 Indexer） | 128 + 32 | `k_norm` → RoPE / head 权重缩放 | **BF16**（320 B/行） | `k_norm` 仅 ~10.6 us，留在 `Indexer.forward` 零精度风险 |

相比原全 BF16 AG，每行通信量：无 Indexer `5248 B → 3216 B`（**-38.7%**），有 Indexer `5568 B → 3536 B`（**-36.5%**）；同时消除 AG 前 `torch.cat`（~24 us）、AG 后 `q_c` 量化（~64 us）及切片 `.contiguous()`。

### 3.2 Kernel 设计与关键细节

- **双输入 + 多输出**：直接读 `qkv_ptr [R, 2624]` 与可选 `kw_ptr [R, 160]`（`HAS_KW: tl.constexpr`），接收端按偏移直接分流写回 5 个独立连续张量 `(q_fp8, q_scale, kv_c_normed, k_pe, kw)`。
- **16B 对齐 `int32` Wire Layout**（`BLOCK_W = 1024`，`q_scale` 放行尾 + 3 word padding 凑齐 4-word 对齐，复用 `twoshot`/`ring` 通信框架）：
  ```text
  无 Indexer (ROW_W=804, 3216 B): [0..512) q_fp8 | [512..768) kv_bf16 | [768..800) kpe_bf16 | [800] q_scale | [801..804) pad
  有 Indexer (ROW_W=884, 3536 B): [0..512) q_fp8 | [512..768) kv_bf16 | [768..800) kpe_bf16 | [800..880) kw_bf16 | [880] q_scale | [881..884) pad
  ```
- **浮点对齐**：`q_c` 直接拿 FP32 RMSNorm 结果量化（不先转 BF16），`SCALE_MIN = 1.0 / (448.0 * 512.0)`，用 `tl.rsqrt` + 倒数乘，与原生 Inductor 一致。
- **`ScaledMMLinearKernel` dtype 坑**：`q_b_proj` / `wq_b` 在 `out_dtype=None` 时取第一参数 `x.dtype` 作为输出类型，不能把 `q_c_fp8` 直接当 `x` 传，必须传 BF16 占位 `q_dummy = kv_c_normed.new_empty((T, Q))` 配合 `x_and_scale_quanted=(q_c_fp8, q_c_scale)`。

### 3.3 无 Indexer vs 有 Indexer 衔接

#### Case 1：无 Indexer 层（`KW == 0`）

```mermaid
flowchart TD
    subgraph Local["每卡本地 R = T/8 行"]
        Y["y [R, 6144]"] --> QKVA["fused_qkv_a_proj (FP8 GEMM)<br/>Cijk_Alik_Bljk_F8BS...WGM8_bias_channelwise<br/>→ qkv_a [R, 2624] BF16"]
    end

    QKVA --> K2["qkv_norm_ag_kernel (HAS_KW=False)<br/>• q_c: RMSNorm → FP8+scale<br/>• kv_c: RMSNorm (BF16)<br/>• k_pe: 透传 (BF16)<br/>• 单次 int32 AG (3216 B/行) + 分流写回"]

    subgraph Global["全量 T 行（从此与原生 origin-prefill 图完全一致）"]
        K2 -->|"q_c_fp8 [T,2048] + scale [T,1]"| QB["q_b_proj (FP8 GEMM, 跳过量化)<br/>Cijk_Alik_Bljk_F8BS...WGM1_bias_channelwise"]
        K2 -->|"k_pe [T,64] BF16"| KROPE["K 侧 RoPE<br/>triton_poi_fused_4"]
        QB --> QROPE["Q 侧 RoPE、拆分与重排<br/>triton_poi_fused_add_copy_..._view_6"]
        K2 -->|"kv_c_normed [T,512] BF16"| CACHE["写主 MLA KV cache<br/>concat_and_cache_ds_mla_kernel"]
        KROPE --> CACHE
        QROPE --> WUK["吸收式 Q 变换 W_UK + 拼接 Q<br/>Cijk_Alik_Bljk_BBH...WGM8<br/>vllm::ConcatMLAQKernel&lt;...&gt;"]
        CACHE --> ATTN["稀疏 MLA attention + W_UV<br/>gfx93::fwd::sparse_attn_fwd_kernel<br/>Cijk_Ailk_Bljk_BBH...WGM1"]
        WUK --> ATTN
        ATTN --> OPROJ["o_proj (量化 + FP8 GEMM)<br/>triton_red_fused__to_co...unsqueeze_0<br/>Cijk_Alik_Bljk_F8BS...WGM5_bias_channelwise"]
    end
```

#### Case 2：有 Indexer 层（`KW > 0`）

```mermaid
flowchart TD
    subgraph Local["每卡本地 R = T/8 行"]
        Y["y [R, 6144]"] --> QKVA["fused_qkv_a_proj (FP8 GEMM)<br/>Cijk_Alik_Bljk_F8BS...WGM8_bias_channelwise<br/>→ qkv_a [R, 2624] BF16"]
        Y --> WK["wk_weights_proj (BF16 GEMM)<br/>Cijk_Ailk_Bljk_BBH_MT64x64x64...WGM1<br/>→ kw_local [R, 160] BF16"]
    end

    QKVA -->|"qkv_ptr"| K2["qkv_norm_ag_kernel (HAS_KW=True)<br/>• q_c: RMSNorm → FP8+scale<br/>• kv_c: RMSNorm (BF16)<br/>• k_pe / kw: 透传 (BF16)<br/>• 单次 int32 AG (3536 B/行) + 分流写回"]
    WK -->|"kw_ptr"| K2

    subgraph Global["全量 T 行（从此与原生 origin-prefill 图完全一致）"]
        K2 -->|"q_c_fp8 + scale (复用)"| QB["attention q_b_proj (FP8 GEMM)<br/>Cijk_Alik_Bljk_F8BS...WGM1_bias_channelwise"]
        K2 -->|"q_c_fp8 + scale (复用)"| WQB["indexer wq_b (FP8 GEMM)<br/>Cijk_Alik_Bljk_F8BS...WGM1_bias_channelwise"]
        K2 -->|"kw [T,160] BF16"| KN["Indexer K LayerNorm (~10.6 us)<br/>triton_red_fused__to_copy_n...ayer_norm_slice_4"]
        K2 -->|"k_pe [T,64] BF16"| KROPE["K 侧 RoPE 与索引 K 整理<br/>triton_poi_fused_5"]
        KN --> KROPE
        QB --> QROPE["attention Q 与 indexer Q 的 RoPE<br/>triton_poi_fused_7"]
        WQB --> QROPE
        QROPE --> IGQ["Indexer Q 分组 FP8 量化<br/>at::native::per_token_group..._fp8_small_kernel"]
        IGQ --> WMUL["组合 head 权重与 Q scale<br/>triton_poi_fused_mul_slice_..._view_8"]
        K2 -->|"kw[:,128:] BF16"| WMUL
        KROPE --> IKC["量化索引 K 并写分页缓存<br/>vllm::indexer_k_quant_and_cache_kernel"]
        WMUL --> IDX["FP8 MQA 打分 + Top-K 选词<br/>at::native::_mqa_logits_32x..._impl_fp8<br/>at::native::topKPerRowPrefill&lt;1024, false&gt;"]
        IKC --> IDX
        K2 -->|"kv_c_normed [T,512] BF16"| CACHE["写主 MLA KV cache<br/>concat_and_cache_ds_mla_kernel"]
        KROPE --> CACHE
        QROPE --> WUK["吸收式 Q 变换 W_UK + 拼接 Q<br/>Cijk_Alik_Bljk_BBH...WGM8<br/>vllm::ConcatMLAQKernel&lt;...&gt;"]
        CACHE --> ATTN["稀疏 MLA attention + W_UV<br/>gfx93::fwd::sparse_attn_fwd_kernel<br/>Cijk_Ailk_Bljk_BBH...WGM1"]
        IDX --> ATTN
        WUK --> ATTN
        ATTN --> OPROJ["o_proj (量化 + FP8 GEMM)<br/>triton_red_fused__to_co...unsqueeze_0<br/>Cijk_Alik_Bljk_F8BS...WGM5_bias_channelwise"]
    end
```
