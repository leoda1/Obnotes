# DSA Indexer + 吸收式稀疏 MLA Attention

> 对照文件：[[0-glm52-optim-bw1100]] 中“Case 2：有 Indexer 层”流程图，以及 `vllm_hcu/models/deepseek_v2.py`、`vllm_hcu/v1/attention/ops/rocm_aiter_mla_sparse.py`、`inductor-src/ff4_moe_indexer_graph.py`。
>
> 记号约定（以 GLM-5.2 TP8 为例，单卡持有 8 个主 Attention head，全模型 64 个 head）：
> - `T`：当前 batch 总 token 数；`R = T / 8`：TP8 下每张卡本地负责的行数
> - `H = 6144`：`hidden_size`
> - `Q = 2048`：`q_lora_rank`；`KV = 512`：`kv_lora_rank`；`R_pe = 64`：`qk_rope_head_dim`
> - 主 Attention：每卡 `H_local = 8` 个 head，每 head `d_nope = 192`、`d_rope = 64`（合计 `qk_head_dim = 256`），`v_head_dim = 256`（`o_proj` 输入 `8 × 256 = 2048`）
> - Indexer：全模型复制（不做 TP），`H_idx = 32` 个 head，每 head `d_idx = 128`（其中 64 维做 RoPE，64 维不做），选 `Top-K`（如 1024 / 2048）个历史 token

---

## 0. intro

普通 Attention 是“**每个新 token 拿自己的 Q，和历史所有 token 的 K/V 全部算一遍**”，上下文一长就爆显存、爆算力。

GLM-5.2 这一层同时用了两套招数，合在一起叫 **DSA（DeepSeek Sparse Attention）+ 吸收式 MLA（Multi-head Latent Attention）**：

1. **MLA（省 KV cache 显存）**：不直接存又肥又大的多头 K 和 V，而是把每个 token 的 K/V 压缩成一个 **512 维的“压缩包” `kv_c` + 64 维的位置向量 `k_pe`**，整层 KV cache 只存这 `512 + 64 = 576` 个数。
2. **DSA Indexer（省长上下文算力）**：在真正做昂贵的主 Attention 之前，先派一个**轻量级“海选裁判”（Indexer）**，用极低成本（FP8 + 32 个 Q head 共享 1 个 K head 的 MQA）给所有历史 token 快速打个分，挑出分数最高的 **Top-K** 个历史 token；主 Attention 只算这 Top-K 个，剩下的直接扔掉。

你可以把整张流程图看成**两条并行流水线**：
- **海选线（Indexer）**：算 `indexer Q` 和 `indexer K` → MQA 快速打分 → 选出 `Top-K` 索引。
- **正赛线（主 MLA Attention）**：算 `attention Q`、存主 `KV cache` → 拿到海选给的 `Top-K` 名单 → 用“权重吸收”数学技巧在压缩空间直接算完 Attention → 还原输出进 `o_proj`。

---

## 1. 变量花名册（先把这堆名字认全）

| 变量名 | 形状（全量 T 行） | 到底是什么（白话角色） |
|---|---|---|
| `y` | `[R, 6144]` | 上一层残差+RMSNorm 后的 token 隐向量（TP8 每卡只算 `R=T/8` 行） |
| `qkv_a` (`qkv_ptr`) | `[R, 2624]` | `fused_qkv_a_proj(y)` 的输出：把 6144 维一口气切成 3 块：`q_c(2048) \| kv_c(512) \| k_pe(64)` |
| `kw_local` (`kw_ptr`) | `[R, 160]` | `wk_weights_proj(y)` 的输出：专门给 Indexer 用的 2 块：`k_idx(128) \| weights(32)` |
| `q_c` (`q_c_fp8 + scale`) | `[T, 2048]` | **Q 的压缩包**（经 `q_a_layernorm` + FP8 量化）。主 Attention 和 Indexer **共用这一个压缩包** |
| `kv_c` (`kv_c_normed`) | `[T, 512]` | **主 Attention 的 KV 压缩包**（经 `kv_a_layernorm`）。存进主 KV cache 的就是它 |
| `k_pe` | `[T, 64]` | **主 Attention 专门贴位置编码（RoPE）的那一小段 K**，所有主 head 共用这一份 |
| `kw[:, :128]` (`k_idx`) | `[T, 128]` | **Indexer 自己的 K**（单头，32 个 Indexer Q head 共享它），用来做海选打分 |
| `kw[:, 128:]` (`weights`) | `[T, 32]` | **Indexer 32 个 head 的加权投票权重**，决定每个海选评委说话占多大比重 |
| `q_b_proj` | 权重 `[2048, 2048]`（每卡） | 把 Q 压缩包 `q_c` 解压成**主 Attention 的 Q**（`[T, 8, 256]`，其中 `192 nope + 64 rope`） |
| `wq_b` | 权重 `[2048, 4096]` | 把**同一个** Q 压缩包 `q_c` 解压成 **Indexer 的 Q**（`[T, 32, 128]`，其中 `64 rope + 64 nope`） |
| `W_UK` / `W_UV` | 从 `kv_b_proj` 拆出 | 原本用来把 512 维 `kv_c` 解压成多头 K 和 V 的矩阵；吸收模式下**不解压 K/V，而是把它们挪去乘 Q 和输出** |

---

## 2. 沿着流程图走一遍：从 `qkv_ptr` / `kw_ptr` 到四条支线

### 起点：为什么在 `qkv_norm_ag_kernel` 这里汇合？

在 `qkv_norm_ag_kernel` 之前，每张卡只对自己那 `R = T/8` 行算了两个小矩阵乘：
- `qkv_a = fused_qkv_a_proj(y)`：`[R, 6144] -> [R, 2624]`，里面塞着主 Attention 要用的 `q_c (2048)`、`kv_c (512)`、`k_pe (64)`。
- `kw_local = wk_weights_proj(y)`：`[R, 6144] -> [R, 160]`，里面塞着 Indexer 要用的 `k_idx (128)` 和 `weights (32)`。

`qkv_norm_ag_kernel` 干完三件事：
1. 对 `q_c` 做 RMSNorm 并直接量化成 `q_c_fp8 + q_c_scale`；
2. 对 `kv_c` 做 RMSNorm（保持 BF16）；`k_pe` 和 `kw` 原样透传；
3. 做一次跨卡 AllGather，让每张卡都拿到**全部 `T` 行**，并直接分流写进 5 个干净的连续张量：`q_c_fp8`、`q_c_scale`、`kv_c_normed`、`k_pe`、`kw`。

到这里，全量 `T` 行齐活，兵分 **Q 侧** 和 **K 侧** 两条线往下走。

---

### 线 1（Q 侧）：`q_c` → `q_b_proj` & `wq_b` → 两个 Q 的 RoPE

为什么 `q_c_fp8` 出来后一箭双雕，同时喂给 `q_b_proj` 和 `wq_b`？
因为 **MLA 的主 Q 和 Indexer 的 Q 共享同一个低秩瓶颈 `q_c (2048)`**，省参数也省一次上投影前处理：

1. **主 Attention 分支（`q_b_proj`）**：
   - 输入：`q_c_fp8 [T, 2048]`（+ `q_c_scale`）
   - 矩阵乘（FP8 GEMM，ColumnParallel，TP8 每卡负责 8 个 head）：输出 `[T, 8 × 256] = [T, 2048]`
   - reshape 成 `[T, 8, 256]`，拆成两半：
     - `q_nope`：`[T, 8, 192]`（内容部分，**不做 RoPE**）
     - `q_pe`：`[T, 8, 64]`（位置部分，**要做 RoPE**）
2. **Indexer 分支（`wq_b`）**：
   - 输入：**同一份** `q_c_fp8 [T, 2048]`（+ `q_c_scale`）
   - 矩阵乘（FP8 GEMM，Replicated，每卡都算完整的 32 个 head）：输出 `[T, 32 × 128] = [T, 4096]`
   - reshape 成 `[T, 32, 128]`，同样拆成两半：
     - `q_idx_pe`：`[T, 32, 64]`（**要做 RoPE**）
     - `q_idx_nope`：`[T, 32, 64]`（不做 RoPE）
3. **合并做 RoPE（`triton_poi_fused_7`）**：
   - Inductor 把主 Attention 的 `q_pe` 和 Indexer 的 `q_idx_pe` 的 RoPE 旋转、拼接融进了同一个 pointwise kernel：
     - 吐出旋转完的 **Attention Q**（`[T, 8, 256]`）→ 往右走去进 `W_UK`；
     - 吐出旋转完的 **Indexer Q**（`[T, 32, 128]`）→ 往下走去进 `per_token_group_quant_fp8` 做每 128 维一组（正好 1 个 head 一组）的 FP8 量化，得到 `q_idx_fp8 [T, 32, 128]` 和 `q_idx_scale [T, 32, 1]`。

---

### 线 2（K 侧）：`kw` + `k_pe` + `kv_c` → 两条 K 的 RoPE 与写缓存

K 侧看着东西多，其实分得很清楚——**谁给 Indexer 用，谁给主 Attention 用，绝不混用**：

1. **给 Indexer 用的 K（`kw[:, :128]`）**：
   - 先过 `k_norm`（`LayerNorm(128)`，`triton_red_fused__to_copy_native_layer_norm_slice_4`），把数值分布稳住；
   - 拆成 `k_idx_pe (64)` + `k_idx_nope (64)`；
   - 在 `triton_poi_fused_5` 里对 `k_idx_pe` 做 RoPE，再拼回 `[T, 128]`（注意：Indexer 的 K **只有 1 个 head**，不是 32 个！）；
   - 进 `indexer_k_quant_and_cache_kernel`：按 128 维一组量化成 **FP8 + scale**，写入 **Indexer 专属的 KV cache**。
2. **给 Indexer 用的 head 权重（`kw[:, 128:]`）**：
   - 形状 `[T, 32]`，不走 norm 也不走 RoPE；
   - 直接进 `triton_poi_fused_mul_slice_..._view_8`，和刚才 Indexer Q 量化出来的 `q_idx_scale`、缩放常数乘在一起：
     $$\tilde{w}_{t,h} = w_{t,h} \cdot s^{(q)}_{t,h} \cdot \frac{1}{\sqrt{d_{\text{idx}}}} \cdot \frac{1}{\sqrt{H_{\text{idx}}}}$$
   - 顺手把 Q 的反量化 scale 融进权重里，后面 MQA kernel 里少乘一次！
3. **给主 Attention 用的 K 和 V（`kv_c_normed` + `k_pe`）**：
   - `k_pe [T, 64]` 在同一个 `triton_poi_fused_5` 里做完 RoPE（因为和 `k_idx_pe` 都是 `[T, 64]`，Inductor 顺手合在一个 kernel 里算了）；
   - `kv_c_normed [T, 512]` 不做 RoPE；
   - 两者一起进 `concat_and_cache_ds_mla_kernel`，拼成 `[T, 576]` 写进 **主 MLA KV cache**（注意：**主 Attention 全程只存这个 576 维压缩包，根本不展开成 8 头 K 和 V**）。

---

## 3. Q 线和 K 线汇合：为什么它们能算出 MQA 打分和 Top-K？

现在海选现场已经备齐了三样东西（见 `fp8_mqa_logits_torch`）：
- **当前每个 query token $m$ 的 32 个探针**：$Q^{\text{idx}}_{m,h} \in \mathbb{R}^{128}$（FP8，$h=0\dots 31$），以及每个探针的投票权重 $\tilde{w}_{m,h}$。
- **历史上所有 token $n$ 的唯一门牌号**：$K^{\text{idx}}_n \in \mathbb{R}^{128}$（FP8，**只有 1 个 head**，外带一个反量化 scale $s^{(k)}_n$）。

### 为什么叫 MQA（Multi-Query Attention）打分？
因为 **32 个 Q head 共享同 1 个 K head**！这在数学上就是 MQA 的定义。

对第 $m$ 个 query token 和第 $n$ 个历史 token，Indexer 算的总相关性分数非常直接：

$$\text{logit}(m, n) = \sum_{h=0}^{31} \tilde{w}_{m,h} \cdot \text{ReLU}\!\left( \langle Q^{\text{idx}}_{m,h},\; K^{\text{idx}}_n \rangle \cdot s^{(k)}_n \right)$$

大白话解释这个公式：
1. **32 个评委各自打分**：第 $h$ 个评委拿自己的向量 $Q^{\text{idx}}_{m,h}$ 和历史第 $n$ 个词的门牌号 $K^{\text{idx}}_n$ 做内积（FP8 矩阵乘，极快）。
2. **ReLU 砍掉负分**：不相关的直接归零，不让负分互相抵消。
3. **加权投票求和**：每个评委的得分乘上自己这一步的话语权 $\tilde{w}_{m,h}$，32 个评委加起来，得到**一个标量总分** $\text{logit}(m, n)$。
4. **因果遮罩 + Top-K（`topKPerRowPrefill`）**：把未来的 token（$n > m$）设成 $-\infty$，然后在每一行（每个 query token $m$）的几十万历史分数里，挑出分数最高的 **Top-K** 个历史 token 的下标 `topk_indices[m, 0..K-1]`。

### 为什么这一步能跑得飞快？
- 维度小（$d_{\text{idx}}=128$），而且是 **FP8**；
- K 只有 1 个 head（MQA），从显存读一份 $K^{\text{idx}}_n$ 可以同时给 32 个 Q head 复用，访存量缩成 1/32；
- 不需要做 Softmax，也不需要算 V，纯 ReLU 加权和就行。

---

## 4. 核心数学魔法：Attention Q → `W_UK` → 稀疏 Attention → `W_UV` 到底在干嘛？

这是整个 MLA 里最容易让人看懵的地方：**明明 KV cache 里只存了 512 维的压缩包 `kv_c`，怎么没有先把它解压成 K 和 V，反而是拿 Q 去乘了一个 `W_UK`，算完 Attention 后又乘了一个 `W_UV`？**

答案就一句话：**利用矩阵乘法结合律，把“解压 K”吸收到 Q 身上，把“解压 V”推迟到 Attention 输出之后。**

### 4.1 先看“不吸收”的标准做法（长什么样）

如果不玩数学变形，对第 $h$ 个 head，原本 MLA 的定义是把 512 维压缩包 $c_n \in \mathbb{R}^{512}$（即 `kv_c_normed`）通过 `kv_b_proj` 解压出这一头的 K 和 V：

$$k^{\text{nope}}_{n,h} = c_n W_{UK}^{(h)} \in \mathbb{R}^{192}, \qquad v_{n,h} = c_n W_{UV}^{(h)} \in \mathbb{R}^{256}$$

（`kv_b_proj` 的权重本质上就是把所有 head 的 $W_{UK}^{(h)} \in \mathbb{R}^{512 \times 192}$ 和 $W_{UV}^{(h)} \in \mathbb{R}^{512 \times 256}$ 拼在一起的大矩阵。）

那算 Attention 分数时，第 $m$ 个 query 和第 $n$ 个 key 的点积是**内容部分 + 位置部分**：

$$S_{m,n}^{(h)} = \underbrace{q^{\text{nope}}_{m,h} \cdot \left(k^{\text{nope}}_{n,h}\right)^T}_{\text{内容打分}} + \underbrace{q^{\text{pe}}_{m,h} \cdot \left(k^{\text{pe}}_n\right)^T}_{\text{位置打分}}$$

如果老老实实先把历史所有 $c_n$ 都乘 $W_{UK}, W_{UV}$ 解压出来，那么**每个 head 都要读/算一份庞大的 K 和 V**，KV cache 省下来的显存和带宽在算的时候又吐回去了。

---

### 4.2 魔法一：吸收 `W_UK`（把解压 K 挪到 Q 身上）

把 $k^{\text{nope}}_{n,h} = c_n W_{UK}^{(h)}$ 代进内容打分里，**换一下括号的位置**：

$$q^{\text{nope}}_{m,h} \cdot \left(c_n W_{UK}^{(h)}\right)^T = q^{\text{nope}}_{m,h} \cdot \left(W_{UK}^{(h)}\right)^T \cdot c_n^T = \underbrace{\left(q^{\text{nope}}_{m,h} \left(W_{UK}^{(h)}\right)^T\right)}_{\tilde{q}^{\text{nope}}_{m,h} \in \mathbb{R}^{512}} \cdot c_n^T$$

看懂这一步就全通了！
- **吸收前**：$q^{\text{nope}}_{m,h}$ 是 **192 维**，历史每个 token 都要把 512 维的 $c_n$ 解压成 192 维的 $k^{\text{nope}}_{n,h}$。
- **吸收后**：把 $q^{\text{nope}}_{m,h}$（192 维）直接乘上 $(W_{UK}^{(h)})^T$（`[192, 512]`），变成 **512 维的 $\tilde{q}^{\text{nope}}_{m,h}$**！
- 然后再和 64 维的 $q^{\text{pe}}_{m,h}$ 拼在一起（这就是流程图里的 **`vllm::ConcatMLAQKernel`**），拼成 **576 维的吸收后 Query**：

$$\tilde{q}_{m,h} = \Big[\;\tilde{q}^{\text{nope}}_{m,h}\;(512) \;\Big\|\; q^{\text{pe}}_{m,h}\;(64)\;\Big] \in \mathbb{R}^{576}$$

再看一眼主 KV cache 里存的是什么：

$$\tilde{k}_n = \Big[\;c_n\;(512) \;\Big\|\; k^{\text{pe}}_n\;(64)\;\Big] \in \mathbb{R}^{576}$$

两者直接做一次 576 维的点积：

$$\tilde{q}_{m,h} \cdot \tilde{k}_n^T = \tilde{q}^{\text{nope}}_{m,h} \cdot c_n^T + q^{\text{pe}}_{m,h} \cdot (k^{\text{pe}}_n)^T = S_{m,n}^{(h)}$$

**结果一模一样！** 但历史 KV cache 里的 $c_n$ **完全不用解压**，而且所有 8 个 head 共享同一份 576 维缓存 $\tilde{k}_n$（再次变成 MQA 访存模式，极省显存带宽）。

---

### 4.3 魔法二：稀疏 Attention + 吸收 `W_UV`（把解压 V 挪到 Attention 之后）

算完分数后，原本 Attention 输出是拿 Softmax 权重 $p_{m,n}^{(h)}$ 对历史 V 做加权和（这里因为有 DSA Indexer，**只对海选挑出来的 $n \in \text{TopK}(m)$ 求和**）：

$$o_{m,h} = \sum_{n \in \text{TopK}(m)} p_{m,n}^{(h)} \cdot v_{n,h} = \sum_{n \in \text{TopK}(m)} p_{m,n}^{(h)} \cdot \left(c_n W_{UV}^{(h)}\right)$$

把公因子 $W_{UV}^{(h)}$ 提到求和号外面：

$$o_{m,h} = \underbrace{\left(\sum_{n \in \text{TopK}(m)} p_{m,n}^{(h)} \cdot c_n\right)}_{u_{m,h} \in \mathbb{R}^{512}} \cdot W_{UV}^{(h)} \in \mathbb{R}^{256}$$

对照流程图里的 **`gfx93::fwd::sparse_attn_fwd_kernel` + `W_UV`**：
1. **`sparse_attn_fwd_kernel`**：
   - 拿着吸收后的 $\tilde{q}_{m,h}$ (`576` 维)、主 KV cache 里的 $\tilde{k}_n$ (`576` 维)、以及 Indexer 给的 `topk_indices`；
   - 只去主 KV cache 里捞那 Top-K 个历史 token，算点积 + Softmax 权重 $p_{m,n}^{(h)}$；
   - 直接拿权重去加权求和主 KV cache 前 512 维的 $c_n$，得到**还在压缩空间里的输出 $u_{m,h} \in \mathbb{R}^{512}$**（这一步连独立的 V cache 都不需要，K 和 V 复用了同一份 $c_n$！）。
2. **乘 `W_UV`（`Cijk_Ailk_Bljk_BBH...WGM1`）**：
   - 每个 head 把 512 维的 $u_{m,h}$ 乘上 $W_{UV}^{(h)}$（`[512, 256]`），还原成真正的 256 维 head 输出 $o_{m,h}$。
   - 8 个 head 拼成 `[T, 8 × 256] = [T, 2048]`，送进最后一步 **`o_proj`**（`RowParallelLinear(2048 -> 6144)`），再跨卡归约回到 `hidden_size = 6144`。

---

## 5. 一张总账表：把整条链路的维度变化串起来

| 阶段                | Kernel / 算子                                                         | 输入 shape                                      | 输出 shape                                                                  | 一句话干了啥                                                  |
| ----------------- | ------------------------------------------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------- |
| 1. 本地降维           | `fused_qkv_a_proj` + `wk_weights_proj`                              | `y [R, 6144]`                                 | `qkv_a [R, 2624]`<br>`kw_local [R, 160]`                                  | 每卡只算自己 `T/8` 行，把 6144 压成主路压缩包 + Indexer K/权重            |
| 2. 融合通信           | `qkv_norm_ag_kernel`                                                | `qkv_a`, `kw_local`                           | `q_c_fp8 [T,2048]` + scale<br>`kv_c [T,512]`, `k_pe [T,64]`, `kw [T,160]` | `q_c` norm+量化、`kv_c` norm、跨卡 AG 拼齐 `T` 行并拆包             |
| 3a. Q 线解压+RoPE    | `q_b_proj` + `wq_b` → `triton_poi_fused_7`                          | `q_c_fp8 [T, 2048]`                           | 主 Q `[T, 8, 256]`<br>Idx Q `[T, 32, 128]`                                 | 同一个 `q_c` 解压出两套 Q，各自给 64 维做 RoPE                        |
| 3b. K 线 Norm+RoPE | `k_norm` → `triton_poi_fused_5`                                     | `kw[:,:128]`, `k_pe [T,64]`                   | Idx K `[T, 128]`<br>主 `k_pe [T, 64]`                                      | Indexer K 归一化+RoPE；主 `k_pe` RoPE                        |
| 4a. Indexer 海选    | `group_quant` + `WMUL` + `indexer_k_cache` → `_mqa_logits` → `topK` | Idx Q(FP8), Idx K(FP8), `weights [T,32]`      | `topk_indices [T, K]`                                                     | 32 头 Q 对 1 头 K 做 FP8 MQA 打分，ReLU 加权求和选 Top-K            |
| 4b. 主路写 Cache     | `concat_and_cache_ds_mla_kernel`                                    | `kv_c [T,512]`, `k_pe [T,64]`                 | 写入主 KV cache (`576`/token)                                                | 把压缩包和位置编码存进主 KV cache                                   |
| 5. 吸收 `W_UK`      | `W_UK` GEMM + `ConcatMLAQKernel`                                    | 主 Q `[T, 8, 192+64]`                          | 吸收后 Q `[T, 8, 512+64]`                                                    | 把 `q_nope` 乘 $W_{UK}^T$ 映射到 512 维压缩空间，和 `q_pe` 拼成 576 维 |
| 6. 稀疏主 Attention  | `sparse_attn_fwd_kernel`                                            | 吸收后 Q `[T,8,576]`, 主 KV cache, `topk_indices` | 压缩空间输出 `[T, 8, 512]`                                                      | 只按 Top-K 捞历史 `576` 维缓存，算点积+Softmax，对前 512 维加权求和         |
| 7. 还原 `W_UV` + 输出 | `W_UV` GEMM → `o_proj`                                              | `[T, 8, 512]`                                 | `[T, 2048]` → `[T, 6144]`                                                 | 把 512 维解压回每头 256 维，拼好进 `o_proj` 回到 6144                 |

