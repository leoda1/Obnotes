
**四张图共用一个 `rs_mhc_ag_kernel`，每处只启动一次。** 每步 43 处 A、42 处 B，这部分从 340 次启动减到 85 次。

## 1. 一个 kernel 怎么接四张图

```text
RS + mhc_post + GEMM + sqrsum + Sinkhorn + RMSNorm + AG
```

| 被替换的 kernel                                   | 均值 µs/次 | 单 kernel 内的工作                    |
| --------------------------------------------- | ------: | -------------------------------- |
| `ncclDevKernel_AllReduce_Ring_Simple_Sum_b16` |  950.18 | 拆为开头的 RS 和结尾的 AG                 |
| `_mhc_post_fwd_wo_shmem_kernel_kernel`        |  369.42 | 用旧系数更新本卡四路残差                     |
| `mhc_pre_gemm_sqrsum_splitk_stage_0_kernel`   |  241.24 | 在 kernel 内做 Split-K 点积和平方和，不单独启动 |
| `mhc_pre_norm_wave_kernel`                    |  214.08 | 归并部分结果，算新系数、四路加权和与 RMSNorm       |

四处都接收未归约的 BF16 `partial[8192,4096]`，都只 AG 归一化后的 BF16 `x[8192,4096]`。每卡固定负责 1024 行，原地更新自己的 `residual`、`post_mix`、`res_mix`，留给下次调用。

| 调用点      | partial 来自           | 传入的 pre 和 norm 权重                  | 谁读 x                         |
| -------- | -------------------- | ---------------------------------- | ---------------------------- |
| A（图 1、2） | 本层 `wo_b`            | 本层 `hc_ffn_*`、`ffn_norm.weight`    | 门控和两路专家量化                    |
| B（图 3、4） | 本层 `shared + routed` | 下一层 `hc_attn_*`、`attn_norm.weight` | 下一层 Q/KV、按需启用的压缩与 Indexer 投影 |

**不用传 `is_A` 或 `has_indexer`。** 调用方选权重。A 的 Indexer 已经跑完，B 的 Indexer 还没开始。上游不要再做 AR，下游不要重复做 pre_norm；Indexer 的 TopK AG 不动。

## 2. 收益

每步 87 个 AR，去掉 embedding 和末层 MoE，剩 `43 + 42 = 85` 处。TP8 按 token 分行后，每卡从 8192 行变成 1024 行，H 仍是 4096。假设耗时随行数线性缩放，**只有表中后三项能省 7/8**。

```text
每处 mHC 耗时 = 369.42 + 241.24 + 214.08 ≈ 824.74 µs
每步 mHC 耗时 = 824.74 × 85 ÷ 1000 ≈ 70.10 ms
每步预计省时  = 70.10 × 7/8 ≈ 61.34 ms
整步延迟降幅  = 61.34 ÷ 617.22 × 100% ≈ 9.94%
```

## 3. 融合前的四张局部依赖图

橙框是要替换的四次启动。节点标注 Forward 0 的层内序号和单次耗时；虚线表示推断。A 看本层，B 看下一层。

### 图 1　A · 无 Indexer｜L3 Attention → L3 MoE

```mermaid
flowchart TD
    %% BW1101 TP8 Forward 0 GPU0 stream 101 T=8192 单次耗时 虚线为推断
    k0["L3 / 20 · 中间激活量化 · 40.6 µs<br/>_per_token_quant_int8_one_kernel_opt"]
    k1["L3 / 21 · wo_b 投影 · 349.8 µs<br/>scaled_mm_kernel"]
    k2["L3 / 22 · Attention 归约 · 947.4 µs<br/>ncclDevKernel_AllReduce_Ring_Simple_Sum_b16"]
    k3["L3 / 23 · mHC 残差合并 · 368.0 µs<br/>_mhc_post_fwd_wo_shmem_kernel_kernel<br/>residual · BF16 [T,4,H]"]
    k4["L3 / 24 · mHC 投影与平方和 · 239.0 µs<br/>mhc_pre_gemm_sqrsum_splitk_stage_0_kernel"]
    k5["L3 / 25 · mHC 混合与预归一化 · 215.7 µs<br/>mhc_pre_norm_wave_kernel<br/>x · BF16 [T,H]"]
    k6["L3 / 26 · 门控投影 · 121.4 µs<br/>Cijk_Alik_Bljk_BBH_MT128x128x32…<br/>BF16 [T,256]"]
    k7["L3 / 27 · 门控分数转 FP32 · 12.6 µs<br/>at::native::vectorized_elementwise_kernel<br/>bfloat16tofloat32_copy_kernel_cuda"]
    k8["L3 / 28 · 共享专家输入量化 · 96.6 µs<br/>_per_token_quant_int8_one_kernel_opt"]
    k9["L3 / 29 · 共享专家 Gate / Up · 138.7 µs<br/>scaled_mm_kernel"]
    k10["L3 / 43 · 路由专家输入量化 · 95.5 µs<br/>_per_token_quant_int8"]
    k11["L3 / 47 · 专家 Gate / Up · 822.9 µs<br/>MOE_W8A8_I8_PERCHANNEL_MARLIN_<br/>ASM_TN_MT128x256x128_WGM1_UP"]
    kin["L3 Attention 留下的状态<br/>四路残差和两组系数"]
    kout["留给 L3 MoE 后的 post<br/>四路残差和两组新系数"]
    k4 -.->|"分块统计"| k5
    k0 -.->|"INT8 + scale"| k1
    k1 -.->|"partial [T,H]"| k2
    k2 -->|"BF16 [T,H]"| k3
    k3 -->|"residual"| k4
    k3 -->|"residual"| k5
    k5 -.->|"x"| k6
    k6 -.->|"logits"| k7
    k5 -.->|"x"| k8
    k8 -.->|"INT8 + scale"| k9
    k5 -.->|"x"| k10
    k10 -.->|"INT8 + scale"| k11
    kin -->|"旧状态"| k3
    k3 -->|"residual"| kout
    k5 -->|"两组系数"| kout
    classDef win fill:#fff4e8,stroke:#AE510A,stroke-width:3px,color:#192331
    classDef near fill:#eef6ff,stroke:#2365AD,color:#192331
    classDef saved fill:#f4f5f7,stroke:#747b85,color:#192331
    class k2,k3,k4,k5 win
    class k0,k1,k6,k7,k8,k9,k10,k11 near
    class kin,kout saved
```

### 图 2　A · 有 Indexer｜L4 Attention → L4 MoE

```mermaid
flowchart TD
    %% BW1101 TP8 Forward 0 GPU0 stream 101 T=8192 单次耗时 虚线为推断
    k0["L4 / 33 · 中间激活量化 · 40.8 µs<br/>_per_token_quant_int8_one_kernel_opt"]
    k1["L4 / 34 · wo_b 投影 · 349.3 µs<br/>scaled_mm_kernel"]
    k2["L4 / 35 · Attention 归约 · 945.3 µs<br/>ncclDevKernel_AllReduce_Ring_Simple_Sum_b16"]
    k3["L4 / 36 · mHC 残差合并 · 368.8 µs<br/>_mhc_post_fwd_wo_shmem_kernel_kernel<br/>residual · BF16 [T,4,H]"]
    k4["L4 / 37 · mHC 投影与平方和 · 241.1 µs<br/>mhc_pre_gemm_sqrsum_splitk_stage_0_kernel"]
    k5["L4 / 38 · mHC 混合与预归一化 · 214.2 µs<br/>mhc_pre_norm_wave_kernel<br/>x · BF16 [T,H]"]
    k6["L4 / 39 · 门控投影 · 149.4 µs<br/>Cijk_Alik_Bljk_BBH_MT128x128x32…<br/>BF16 [T,256]"]
    k7["L4 / 40 · 门控分数转 FP32 · 9.1 µs<br/>at::native::vectorized_elementwise_kernel<br/>bfloat16tofloat32_copy_kernel_cuda"]
    k8["L4 / 41 · 共享专家输入量化 · 96.5 µs<br/>_per_token_quant_int8_one_kernel_opt"]
    k9["L4 / 42 · 共享专家 Gate / Up · 136.6 µs<br/>scaled_mm_kernel"]
    k10["L4 / 56 · 路由专家输入量化 · 95.7 µs<br/>_per_token_quant_int8"]
    k11["L4 / 60 · 专家 Gate / Up · 823.0 µs<br/>MOE_W8A8_I8_PERCHANNEL_MARLIN_<br/>ASM_TN_MT128x256x128_WGM1_UP"]
    kin["L4 Attention 留下的状态<br/>四路残差和两组系数"]
    kout["留给 L4 MoE 后的 post<br/>四路残差和两组新系数"]
    k4 -.->|"分块统计"| k5
    k0 -.->|"INT8 + scale"| k1
    k1 -.->|"partial [T,H]"| k2
    k2 -->|"BF16 [T,H]"| k3
    k3 -->|"residual"| k4
    k3 -->|"residual"| k5
    k5 -.->|"x"| k6
    k6 -.->|"logits"| k7
    k5 -.->|"x"| k8
    k8 -.->|"INT8 + scale"| k9
    k5 -.->|"x"| k10
    k10 -.->|"INT8 + scale"| k11
    kin -->|"旧状态"| k3
    k3 -->|"residual"| kout
    k5 -->|"两组系数"| kout
    classDef win fill:#fff4e8,stroke:#AE510A,stroke-width:3px,color:#192331
    classDef near fill:#eef6ff,stroke:#2365AD,color:#192331
    classDef saved fill:#f4f5f7,stroke:#747b85,color:#192331
    class k2,k3,k4,k5 win
    class k0,k1,k6,k7,k8,k9,k10,k11 near
    class kin,kout saved
```

### 图 3　B · 下一层无 Indexer｜L2 MoE → L3 Attention

```mermaid
flowchart TD
    %% BW1101 TP8 Forward 0 GPU0 stream 101 T=8192 单次耗时 虚线为推断
    k0["L2 / 45 · 共享专家 Down · 152.2 µs<br/>scaled_mm_kernel"]
    k1["L2 / 62 · 专家 Down · 1857.6 µs<br/>MOE_W8A8_I8_PERCHANNEL_MARLIN_<br/>ASM_TN_MT128x256x128_WGM1_DOWN"]
    k2["L2 / 63 · 合并六路专家 · 255.5 µs<br/>_prefill_moe_sum_kernel"]
    k3["L2 / 64 · 共享 + 路由专家 · 114.9 µs<br/>at::native::vectorized_elementwise_kernel<br/>CUDAFunctor_add"]
    k4["L2 / 65 · MoE 归约 · 948.6 µs<br/>ncclDevKernel_AllReduce_Ring_Simple_Sum_b16"]
    k5["L2 / 66 · mHC 残差合并 · 369.0 µs<br/>_mhc_post_fwd_wo_shmem_kernel_kernel<br/>residual · BF16 [T,4,H]"]
    k6["L3 / 1 · mHC 投影与平方和 · 241.1 µs<br/>mhc_pre_gemm_sqrsum_splitk_stage_0_kernel"]
    k7["L3 / 2 · mHC 混合与预归一化 · 215.2 µs<br/>mhc_pre_norm_wave_kernel<br/>x · BF16 [T,H]"]
    k8["L3 / 3 · 输入量化 · 96.0 µs<br/>_per_token_quant_int8_one_kernel_opt"]
    k9["L3 / 4 · 联合 Q / KV 投影 · 411.7 µs<br/>scaled_mm_kernel"]
    k10["L3 / 5 · 压缩 KV 投影 · 271.0 µs<br/>Custom_Cijk_Alik_Bljk_BSS_…<br/>WGM8_gfx938"]
    k11["L3 / 6 · Q / KV 分别归一化 · 73.6 µs<br/>_fused_q_kv_rmsnorm_kernel<br/>qr [T,1024] · kv [T,512]"]
    k12["L3 / 10 · 暂存主 KV 状态 · 59.4 µs<br/>_save_partial_states_kernel"]
    kin["L2 MoE 留下的状态<br/>四路残差和两组系数"]
    kout["留给 L3 Attention 后的 post<br/>四路残差和两组新系数"]
    k0 -.->|"shared 输出"| k3
    k1 -.->|"专家输出"| k2
    k2 -.->|"routed 输出"| k3
    k3 -.->|"partial [T,H]"| k4
    k4 -->|"BF16 [T,H]"| k5
    k6 -.->|"分块统计"| k7
    k7 -->|"x"| k8
    k8 -.->|"INT8 + scale"| k9
    k9 -->|"BF16 [T,1536]"| k11
    k7 -.->|"x"| k10
    k10 -.->|"FP32 [T,1024]"| k12
    k5 -.->|"跨层 residual"| k6
    k5 -.->|"跨层 residual"| k7
    kin -->|"旧状态"| k5
    k5 -->|"residual"| kout
    k7 -->|"两组系数"| kout
    classDef win fill:#fff4e8,stroke:#AE510A,stroke-width:3px,color:#192331
    classDef near fill:#eef6ff,stroke:#2365AD,color:#192331
    classDef saved fill:#f4f5f7,stroke:#747b85,color:#192331
    class k4,k5,k6,k7 win
    class k0,k1,k2,k3,k8,k9,k10,k11,k12 near
    class kin,kout saved
```

### 图 4　B · 下一层有 Indexer｜L3 MoE → L4 Attention

```mermaid
flowchart TD
    %% BW1101 TP8 Forward 0 GPU0 stream 101 T=8192 单次耗时 虚线为推断
    k0["L3 / 32 · 共享专家 Down · 152.6 µs<br/>scaled_mm_kernel"]
    k1["L3 / 49 · 专家 Down · 1856.6 µs<br/>MOE_W8A8_I8_PERCHANNEL_MARLIN_<br/>ASM_TN_MT128x256x128_WGM1_DOWN"]
    k2["L3 / 50 · 合并六路专家 · 253.6 µs<br/>_prefill_moe_sum_kernel"]
    k3["L3 / 51 · 共享 + 路由专家 · 115.4 µs<br/>at::native::vectorized_elementwise_kernel<br/>CUDAFunctor_add"]
    k4["L3 / 52 · MoE 归约 · 960.3 µs<br/>ncclDevKernel_AllReduce_Ring_Simple_Sum_b16"]
    k5["L3 / 53 · mHC 残差合并 · 367.5 µs<br/>_mhc_post_fwd_wo_shmem_kernel_kernel<br/>residual · BF16 [T,4,H]"]
    k6["L4 / 1 · mHC 投影与平方和 · 240.8 µs<br/>mhc_pre_gemm_sqrsum_splitk_stage_0_kernel"]
    k7["L4 / 2 · mHC 混合与预归一化 · 214.4 µs<br/>mhc_pre_norm_wave_kernel<br/>x · BF16 [T,H]"]
    k8["L4 / 3 · 输入量化 · 95.8 µs<br/>_per_token_quant_int8_one_kernel_opt"]
    k9["L4 / 4 · 联合 Q / KV 投影 · 410.7 µs<br/>scaled_mm_kernel"]
    k10["L4 / 5 · 压缩 KV 投影 · 519.0 µs<br/>Custom_Cijk_Alik_Bljk_BSS_…<br/>WGM1_gfx938"]
    k11["L4 / 6 · Indexer 权重投影 · 68.6 µs<br/>Cijk_Alik_Bljk_BBH_MT64x64x64…"]
    k12["L4 / 7 · Indexer KV 投影 · 141.4 µs<br/>Custom_Cijk_Alik_Bljk_BSS_…<br/>WGM8_gfx938"]
    k13["L4 / 8 · Q / KV 分别归一化 · 73.6 µs<br/>_fused_q_kv_rmsnorm_kernel<br/>qr [T,1024] · kv [T,512]"]
    k14["L4 / 12 · Indexer Q 量化 · 40.0 µs<br/>_per_token_quant_int8_one_kernel_opt"]
    k15["L4 / 15 · 暂存索引 KV 状态 · 48.3 µs<br/>_save_partial_states_kernel"]
    k16["L4 / 20 · MQA 索引打分 · 148.5 µs<br/>mqa_headloop"]
    k17["L4 / 23 · 暂存主 KV 状态 · 84.3 µs<br/>_save_partial_states_kernel"]
    kin["L3 MoE 留下的状态<br/>四路残差和两组系数"]
    kout["留给 L4 Attention 后的 post<br/>四路残差和两组新系数"]
    k0 -.->|"shared 输出"| k3
    k1 -.->|"专家输出"| k2
    k2 -.->|"routed 输出"| k3
    k3 -.->|"partial [T,H]"| k4
    k4 -->|"BF16 [T,H]"| k5
    k6 -.->|"分块统计"| k7
    k7 -->|"x"| k8
    k8 -.->|"INT8 + scale"| k9
    k9 -->|"BF16 [T,1536]"| k13
    k7 -.->|"x"| k10
    k10 -.->|"FP32 [T,2048]"| k17
    k7 -->|"x"| k11
    k7 -.->|"x"| k12
    k11 -.->|"BF16 [T,64]"| k16
    k12 -.->|"FP32 [T,512]"| k15
    k13 -.->|"qr"| k14
    k5 -.->|"跨层 residual"| k6
    k5 -.->|"跨层 residual"| k7
    kin -->|"旧状态"| k5
    k5 -->|"residual"| kout
    k7 -->|"两组系数"| kout
    classDef win fill:#fff4e8,stroke:#AE510A,stroke-width:3px,color:#192331
    classDef near fill:#eef6ff,stroke:#2365AD,color:#192331
    classDef saved fill:#f4f5f7,stroke:#747b85,color:#192331
    class k4,k5,k6,k7 win
    class k0,k1,k2,k3,k8,k9,k10,k11,k12,k13,k14,k15,k16,k17 near
    class kin,kout saved
```

# 4. bw1100 hardware

**先试每卡 64 个 block，每块 256 线程，4 块一组，GEMM tile 取 `64×32×32`，K 切 4 份。** 这是单 kernel 的起测配置，不是实测最优值。

## 4.1 每卡资源

m16 的 `liuda-dpsk-vllm` 容器，8 张卡一致。型号是 **BW1101，gfx938**。海光的调度单位叫 CU，对应这里问的 SM 数量。

| 项目        | 查询结果                                                                                   |
| --------- | -------------------------------------------------------------------------------------- |
| 计算单元      | 64 CU/卡，4 SIMD/CU，8 个 Shader Engine/卡                                                  |
| 线程        | 64 线程/wave，最多 10 wave/SIMD，即 40 wave、2560 线程/CU；每 block 最多 1024 线程                     |
| 寄存器       | KFD `vgpr_size_per_cu=786432`、`sgpr_size_per_cu=16384`；按字节折算为每 CU 768 KiB 向量、16 KiB 标量 |
| HIP 寄存器字段 | `regsPerBlock=131072` 是每块字段，不是每 CU 容量，也不是单线程可用 VGPR 数                                  |
| LDS（共享内存） | 每 CU 64 KiB，每 block 上限 64 KiB                                                          |
| 缓存        | `rocminfo` 报 L1 32 KiB、L2 8 MiB，cache line 64 B                                        |
| 协作启动      | HIP `cooperativeLaunch=1`，Triton 3.5.0 有 `hipModuleLaunchCooperativeKernel` 路径         |

KFD 来源：`/sys/class/kfd/kfd/topology/nodes/*/properties`。HIP 查询 `MaxRegistersPerMultiprocessor` 和 `MaxBlocksPerMultiProcessor` 都返回错误码 1，不能把返回的 0 当硬件值。**完整 kernel 能驻留几个 block，要用编译后的函数和实际动态 LDS 查 occupancy。**

## 4.2 64 个 block 怎么分工

原 trace 的独立 GEMM 是 `grid=(4,64,1)`、256 线程/block，post 和 pre_norm 各是 8192 块、128 线程/block。不能只凭 grid 断言原 GEMM 哪一维是 Split-K。下面是新设计：

- **行归属**：RS 后每卡 1024 行。64 个 block 各管 `BM=16` 行的收发、post 和最终归并。每块 4 个 wave，即 `4×64=256` 线程。64 块平均每 CU 仅 4 个 wave，所以也要对比 128 块，不能把 64 CU 当作 grid 上限。
- **K 切分**：4 块共享 `GM=4×16=64` 行，共 16 组。等组内 post 写完，每块读这 64 行的一个 K 段。`K=4H=16384`，四份各 4096 列，正好一份对应一路残差。每次读 `BK=32` 列，循环 128 次。权重 24 列补到 32，计算 `[64,32] @ [32,32]`，同时累加平方和。
- **归并**：每块把 24 个投影部分和及平方和写到全局暂存区，平方和放下标 24。等齐四份，各块只归并自己 16 行，再算 Sinkhorn、RMSNorm 和 AG。暂存区 `16×4×64×32×4 B = 512 KiB/卡`，跨块不能用私有 LDS 传递。两次组内同步都需要写入可见性和协作驻留保证。

## 4.3 tile 怎么选

m16 上只离线编译了 **GEMM + 平方和**，没有跑 GPU。Triton 3.5.0，`num_warps=4`、`num_stages=1`、`AMDGCN_USE_BUFFER_OPS=0`，BF16 输入转 FP32，FP32 权重，`input_precision=ieee`。生成 `v_mmac_16x16x8_f32`，六组都没有寄存器 spill。下表 grid 和 BM 是设计值，VGPR/SGPR 和 LDS 来自编译输出。

| 块/卡 |  BM | GM×N×BK   | K 份数 | K 循环/块 | VGPR/线程 / SGPR/波 | LDS KiB/块 |
| --: | --: | --------- | ---: | -----: | ---------------: | --------: |
|  64 |  16 | 64×32×32  |    4 |    128 |          53 / 11 |         4 |
|  64 |  16 | 64×32×64  |    4 |     64 |          84 / 11 |         8 |
|  64 |  16 | 128×32×32 |    8 |     64 |          69 / 14 |         8 |
|  64 |  16 | 128×32×64 |    8 |     32 |         129 / 11 |        16 |
| 128 |   8 | 64×32×32  |    8 |     64 |          53 / 10 |         4 |
| 128 |   8 | 32×32×32  |    4 |    128 |          43 / 11 |         4 |

**先用 BK=32。** 第一、二行只改 BK，循环减半，但 VGPR 从 53 涨到 84，LDS 翻倍。先留资源给通信和归一化。对照优先测最后一行，保持四份 K，把块数翻倍；代价是每组复用权重的行数减半。完整 kernel 必须重新查寄存器、spill 和协作启动上限，不能套用这张表的数。

## 4.4 Swizzle 怎么做

1. **block 排列**：先不打散，`group=pid//4`、`split=pid%4`。第 g 组收发本地第 `64g…64g+63` 行，块 s 负责其中第 `16s…16s+15` 行。GEMM 改读组内全部 64 行，K 起点 `4096s`。N 只有一个 tile，不套多列 GEMM 的分组重排。若要错开各组对四路残差的访问，可单测 `k_part=(split+group)%4`，只改 K 的读地址，不改行归属和通信 flag。
2. **LDS 布局**：先用 Triton 自动生成的 `swizzled_shared`，不要再手写一次 XOR。BK=32 的 TTGIR 有两种布局：`(vec,perPhase,maxPhase,order)=(2,2,8,[1,0])` 和 `(2,1,16,[0,1])`。前者按每两行换相位，后者每行换相位。是否还存在 bank conflict 要看完整 kernel 的计数器。

PPU 对照：`../FlagTree-ld/python/tutorials/tle/12-intra-node-rs-mhc-prenorm-big-ag.py:452`。这里只复用先写 post、再分 K、最后各自归并的顺序，不照搬 810E 的 8 块一组和 32 线程假设。

# 5. kernel 单测性能（m16 实测）

## 5.1 默认配置

`tile=(splits=4, block_m=16, num_warps=4, max_groups=16)`；`ring_d` 为只走 ring 的 RS+AG，`fused` 为 RS+mhc_post+pre-norm GEMM+Sinkhorn+RMSNorm+AG。`fused` 每 rank 只算 `Tl=ceil(T/8)` 行，原生 torch baseline 每 rank 算全量 T 行（8 位）。

|    T | channels/grid | ring_d µs | fused µs | torch native µs | fused vs native |
| ---: | ------------- | --------: | -------: | --------------: | --------------: |
|    1 | (4,4)         |     242.1 |    457.8 |          1026.4 |           2.24× |
|  512 | (4,4)         |     751.4 |   1065.8 |          3122.9 |           2.93× |
| 1024 | (8,8)         |     747.0 |   1074.9 |          5276.9 |           4.91× |
| 2048 | (16,16)       |     750.8 |   1160.9 |          9488.0 |           8.17× |
| 4096 | (32,32)       |     842.4 |   1167.1 |         17859.2 |          15.30× |
| 8192 | (64,64)       |    1150.2 |   1563.1 |         34613.7 |          22.14× |
# 6. 端到端

```
                mhc_post
                    │
                    ▼
         residual [1024,4,4096]
                    │
                 flatten
                    │
                    ▼
            X [1024,16384]
                    │
       ┌────────────┴────────────┐
       │                         │
       ▼                         ▼
   X @ fn.T                  sum(X²)
       │                         │
       ▼                         ▼
 mix [1024,24]              sq [1024]
       │                         │
       │                  sq / 16384 + eps
       │                         │
       │                       rsqrt
       │                         │
       │                         ▼
       │                    inv [1024]
       │                         │
       └────────────┬────────────┘
                    ▼
          m = mix * inv[:,None]
                    │
          完成 mHC 投影的归一化
                    │
                    ▼
             scale + bias
                    │
          ┌─────────┼─────────┐
          ▼         ▼         ▼
       sigmoid   sigmoid   Sinkhorn
          │         │         │
          ▼         ▼         ▼
       pre_mix  post_mix   res_mix
          │
          │ 与四路 residual 加权求和
          ▼
       z [1024,4096]
          │
          ▼
       RMSNorm             ← 第二次独立的归一化
          │
          ▼
       AllGather
          │
          ▼
       y [8192,4096]
```