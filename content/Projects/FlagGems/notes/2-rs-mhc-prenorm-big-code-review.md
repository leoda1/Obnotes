## 当前的瓶颈和优化

- prenorm 的 tile 按照 k 维切，此时面临不同 block 之间的 barrier，而不同 block 此时的 rs 走的都是 810e 的 ring，坑在有的 ring 是 2ICN 是 106GB/s 的单向带宽，有的 ring 是 1ICN（只有 53GB/s 的单项带宽）。
- 寄存器使用爆表，mhc post 操作持有了 6 个向量，融合后整个 kernel 按照最重阶段的资源分配。
- deepgemm 的 prenorm 里面的按照 16 个 block 处理的话 在小 T 情况下性能差 需要去尝试更多切分 block 的策略
- 访存浪费


### 优化

以下四项按独立 commit 拆开，方便逐项做 ablation 对比（建议按 **1 → 2 → 4 → 3** 或 **1 → 2 → 3 → 4** 的顺序合入；其中 1 和 2 彼此正交，3 和 4 在 `grid / groups / nchannels` 约束上强耦合，下面已把约束关系写明）。

---

#### Commit 1（已完成，`94f46e36`）：`NT` 分段循环 + 去除 bulk 路径 3 层 `tl.join` / `tl.split`

**原因（810E 寄存器配额 + 实测暴露的 Triton `tl.join` shared memory 陷阱）**

1. **810E cooperative grid 上限受每 SM 寄存器配额约束**：
   - 实测含 MMA kernel 顶到 **256 vregs/thread** 时，cooperative 上限为 `4 warps → 80 CTAs`、`8 warps → 40 CTAs`、`16 warps → 20 CTAs`。因此 `num_warps=8` 时按 `SPLITS=16` 取整只能起 2 组 = **32 CTAs**，起不了 64 CTAs。
   - 改前 `V = H // 8 = 512` 但 `num_warps = 4`（128 线程），无分段循环导致每线程同时持有 4 个 16B（32 个 FP32），`_post_row` 6 个活跃向量叠加 GEMM 直接打满 256 vregs 并产生 `STACK SIZE = 384 B` 的栈 spill。
2. **更隐蔽的大坑：旧 `_unpack` / `_pack` 的 3 层 `tl.join` 引发海量 smem `convert_layout`**：
   - 原代码复用 `fused_rs_norm_ag.py` 的 `_unpack`/`_pack`，用 3 层 `tl.join` 把单线程寄存器里的 8 个 bf16 拼成 4D 张量 `[V, 2, 2, 2]`。
   - Triton 看到多维张量会改写 `threadsPerWarp`（`[32] → [16,2] → [8,2,2] → [4,2,2,2]`），强行把本在单线程寄存器里的 8 个数通过 **shared memory（`tsm.st` + barrier + `tsm.ld`）** 打散给 8 个线程，打包写回时再倒腾回来。
   - 改前已有 **76 次** `ttg.convert_layout`（645 条 `tsm.st/ld`）；如果只改 `NT=4` 静态展开而不去 `tl.join`，`convert_layout` 会被放大 4 倍到 **279 次**（1365 条 `tsm.st/ld`），实测 `D` 反而从 `995.2 us` 退化到 `1284.9 us`！

**怎么改**

1. **引入每线程单 16B 的 `V` / `NT` 分段循环**（支持 `--num-warps` 开关）：
   - `V = num_warps * 32`（4 warps 时 `V=128, NT=4`；8 warps 时 `V=256, NT=2`），`step = V * 16`。
   - RS step 0 / step `1..W-2`、`D_ONLY`、`_post_row`、`_y_row` 和 AG 全部改为按 `for j in tl.static_range(NT)` 分段处理。
2. **用纯 1D 向量逐 32-bit 字解包/打包，彻底干掉 bulk 路径上的 `tl.join` / `tl.split`**：
   - 新增 `_unpack_u32` / `_pack_u32` / `_pack_u64` / `_add_bulk_pair` / `_post_word` / `_y_word` / `_y_scale_word`，每个 16B 拆成 4 个 `[V]` 1D `int32`（每字 2 个 bf16），全程保持单一 1D layout（`threadsPerWarp=[32]`），bulk 路径 `convert_layout` 归零（整张 kernel 从 76 降到 11）。
3. **`_y_row` 避免二遍重读 4 路 `res`**：
   - 对常见的 `NT ∈ {1, 2, 4}`，每段算完 `z` 立刻压缩成 bf16 `(lo, hi)`（`NT=4` 合计只占 16 个 32-bit 寄存器，远省于重读 32 KB/行的 4 路 `res`），同时本地累加 `sq_v` 再做**单次**跨 block `tl.sum(sq_v)`，最后乘 `inv * w` 写本地 `out` 和远端 `ag`；`NT > 4` 保留两遍回退分支。

**810E 实测结果与结论（PPU-173 卡 0–7，`T=8192, H=4096, W=8, grid=64`）**

- `convert_layout`: `76 → 11`（bulk 路径 0）；`STACK SIZE`: `384 B → 120 B`；
- `C (ring RS+AG)`: `624.7 → 580.5 us`（`-44.2 us`）；`D (fused)`: **`995.2 → 800.9 us`**（`-194.3 us`，**1.24x**），已反超 `B: pccl RS + sglang(Tl) + AG (809.0 us)`；
- 另测 `--num-warps 8 --max-groups 4`：`STACK SIZE` 已压到 `0 B`，但 MMA 段（`[128, 32]` 累加器）本身仍占 `248~250 vregs`，`grid=64` 依然触发 `too many blocks in cooperative launch`——证实要突破 4-warp/40-CTA 限制必须缩小 MMA `GM` 或去掉 cooperative（见 Commit 3）。

---

#### Commit 2（已完成，`d1e68a1a`）：Owner 访存对齐与单计数器 `_group_ready` 同步优化

**原因（含对 `pad_fn` 转置假设的实测证伪）**

1. **为什么最终保留 `pad_fn` 为 `[32, 4H]`、不做 `[4H, 32]` 转置**：
   - 原计划以为 `[32, 4H]` 存在 64 KB 跨步读，但看 TTGIR/ISA 并做同进程 50-iter 交错消融发现事实相反：
     - 原 `[32, 4H]` 下，Triton 把 `#blocked6` 配成 `sizePerThread=[4, 1], order=[0, 1]` 沿连续的 `ks` 维发 `contiguity=4` 的 16B `async_copy_global_to_local` 到 `#shared1 (order=[0, 1])`，MMA 内循环用 **32 条 `tsm.ld.b32x2`**（64-bit 向量读），`STACK=112 B`。
     - 强行转置为 `[4H, 32]` 后，`#shared1` 变成 `order=[1, 0]`，MMA 内循环从 shared 读 `w` 退化成 **48 条标量 `tsm.ld.b32`**，且 `STACK SIZE` 从 `112 B` 暴涨到 **`308 B`**，实测 `D` 反而**变慢 +15~25 us**（`792 → 818 us`）。
   - 因此**舍弃 `pad_fn` 转置**，保留 `[32, 4H]`（只去掉 `col` 上多余的 `.to(tl.int64)`）。
2. **Step C 抠 `pre` 标量白做 32 次 2D `tl.sum`**：
   - 原 [475–480 行](../../src/flag_gems/fused/fused_rs_mhc_prenorm_big_ag.py:475-480) 在 `for lr in range(r0, r1)` 里每行用 4 次 2D `tl.sum` 从 `[BM, 4]` 的 `pre` 里抠 4 个标量，`BM=8` 要做 32 次规约（`BM=16` 为 64 次）。
3. **`partial` 步长 `25` 未对齐且拆了两次读写**：
   - 原 `partial` 每行 stride 为 25 个 FP32（100B，非 16B/128B 对齐），且 `part_mix`（带 `col < 24` mask）与 `part_sq`（第 24 列）分两次 store/load。
4. **`_group_ready` 16 路串行 `atomic_cas(acquire)` 在 810E 上触发 16 倍全 L1 刷缓存（最大隐藏瓶颈）**：
   - 原 `_group_ready` 按 `for i in range(SPLITS)` 串行对 16 个槽做 `tl.atomic_cas(..., sem="acquire", scope="gpu")`。
   - 反汇编显示 810E 上每次 `acquire` 原子都会发射 `vmem.wbinv.kp1 + smem.wbinv.kp2`（全 L1 写回失效），整张 kernel 充斥 **164 条 `vmem.wbinv`**，每次组屏障硬刷 16 遍缓存。

**怎么改**

1. **新增极小 scratch `self.pre_buf [max_chunk, 4]` 消除 Step C 的 32 次 `tl.sum`**：
   - Step B 写完 `post/comb` 后顺手写 `pre_ptr`，加一次同 CTA `tl.debug_barrier()`；Step C 直接 `tl.load(pb + 0/1/2/3)`（编译合并成单条 `vmem.ld.b32x4.sign`）。
2. **`partial` 步长从 `25` 改为 `32`（`MIX_PAD`，128B 对齐）**：
   - 写回前用 `packed = tl.where(col[None, :] == 24, part_sq[:, None], part_mix)` 把 `part_sq` 塞进第 24 列，无 mask 一次对齐读写 32 个 FP32；归约完从 `acc` 第 24 列取出 `sq`。
3. **`_group_ready` 改为每 tile 单计数器到达屏障**：
   - `post_ready` / `mix_ready` 从 `tiles × SPLITS` 缩成 `tiles` 个单槽计数器：
     ```python
     f = flags + tile
     tl.debug_barrier()
     old = tl.atomic_add(f, 1, sem="acq_rel", scope="gpu")
     goal = (old & (-SPLITS)) + SPLITS
     seen = old + 1
     while (seen - goal) < 0:
         seen = tl.atomic_cas(f, -1, -1, sem="acquire", scope="gpu")
     tl.debug_barrier()
     ```
   - 因为 `SPLITS` 是 2 的幂且每次调用每组恰好到达 `SPLITS` 次，`(old & (-SPLITS)) + SPLITS` 跨 int32 回绕安全，不依赖 `fbase`；整张 kernel 的 `vmem.wbinv` 从 **164 条骤降到 22 条**。

**810E 实测结果（PPU-173 卡 0–7，`T=8192, H=4096, W=8, grid=64`）**

- 同进程 50-iter 交错消融：`C1 (795 us)` → `+ pre_buf (788 us, -7 us)` → `+ 1-counter barrier (769.5 us, -25 us)` → `+ partial-32 (761.2 us, -34 us)`；而 `+ pad_fn [4H,32]` 为 `818.8 us`（已舍弃）。
- 标准 `--bench`：`D (fused) = 770.9 us`（相比 Baseline `995.2 us` 累计降 **`-224.3 us` / 1.29x**，领先 `B: pccl RS + sglang + AG (812.7 us)` 约 **42 us**），`6.1 / 6.2 / 6.3` 全 PASS，`timeouts=0`。

---

#### Commit 3（已完成，`07c1a04a`）：按 `chunk` 动态分档 `(SPLITS, BM, num_warps, max_groups)`

**实测得出的关键结论（修正了此前的三个假设）**

在 PPU-173（810E, 64 SMs）上对 `T = 64 / 256 / 512 / 1024 / 2048 / 4096 / 8192` 全量扫参后，发现了与直觉完全不同的硬件规律：

1. **中小 T（`chunk <= 256`）用 `num_warps=8` 反而全面碾压 `num_warps=4`**：
   - 8 warps 的 cooperative 上限是 40 CTAs（取整后 `grid <= 32`）。小中 T 本来 `grid` 就只需 `16~32`，完全不撞墙；`num_warps=8` 把 `NT` 从 4 压到 2、`STACK SIZE = 0 B`，同时把 `BM` 缩小到 `2 / 4 / 8` 消除空行 padding，小 T 耗时直接从 `300+ us` 砍到 **`117~173 us`**（空卡提速 **1.6x–2.5x**）。
2. **`SPLITS=1`（非 split-K）全线大败**：
   - 实测 `T=8192` 下 `SPLITS=1, BM=16, grid=64` 高达 `925 us`（`T=4096` 为 `649 us`），因为单 CTA 跑完整个 `K=16384` 循环太慢且 `GM=16` MMA 算术强度低。必须保留 split-K。
3. **大 T（`T=4096/8192`）必须吃满 64 SM，`grid=48` 严重变慢**：
   - 实测 `T=8192` 下 `grid=48` 比 `grid=64` 慢 `80~150 us`（`845 vs 763 us`）；且 `T=8192`（`chunk=1024`）时 **`SPLITS=8, BM=16, grid=64`（8 组 × 8 splits）** 比原 `SPLITS=16, BM=8, grid=64`（4 组 × 16 splits）稳定快 **25–57 us**（空卡 **`738.4 us`** vs `768.7 us`，单跑 `747.0 vs 803.9 us`），因为保持 `GM=128` 不变的前提下把跨 CTA 同步和 `partial` 流量直接砍半。
   - 这一发现也直接影响 Commit 4：**大 T 不能为了凑 2:1 而把 `grid` 从 64 砍到 48**，应在 `grid=64`（如 `8 组 = 5 快 + 3 慢` 或 `6 快 + 2 慢`）和 `grid=32`（`2 组`）上直接做快慢环分组对比。

**怎么改（已合入 `07c1a04a`）**

1. 构造函数新增 `splits: Optional[int] = None`、`max_groups: Optional[int] = None`；未显式覆写且 `H=4096` 时自动启用 5 档分档 `tile_config(num_tokens)`：

   | `chunk = ceil(T/W)`（TP8 下 `T`） | `(SPLITS, BM, warps, max_groups)` | `GM` / `grid` | 空卡实测 vs Commit 2 |
   |---|---|---|---|
   | `<= 64`（`T <= 512`） | `(16, 2, 8, 2)` | `GM=32`, `G=16~32` | `T=256`: **117.3** vs 301.5 us (**2.57x**)<br>`T=512`: **129.6** vs 259.5 us (**2.00x**) |
   | `<= 128`（`T <= 1024`） | `(16, 4, 8, 2)` | `GM=64`, `G=32` | `T=1024`: **173.4** vs 270.5 us (**1.56x**) |
   | `<= 256`（`T <= 2048`） | `(16, 8, 8, 2)` | `GM=128`, `G=32` | `T=2048`: **265.3** vs 308.4 us (**1.16x**) |
   | `<= 896`（`T <= 7168`） | `(16, 8, 4, 4)` | `GM=128`, `G=48~64` | `T=4096`: **416.9** us（持平） |
   | `> 896`（`T > 7168`） | `(8, 16, 4, 8)` | `GM=128`, `G=64` | `T=8192`: **738.4** vs 768.7 us（单跑 **747.0** vs 803.9 us） |

2. `self._ready_by_splits` 为不同 `SPLITS`（16 / 8）分别分配独立的单调屏障计数数组，防止动态切档时复用同一计数器导致到达目标错位；`self.partial` 按所有档位的最大需求一次性预分配。
3. `tests/test_rs_mhc_ag.py` 新增 `--splits`、`--bench-t`，并让 `ref_ring_d` 按 `comm.tile_config(T)` 动态取 `BM`。

---

#### Commit 4（已落地 `2b7c5918`）：Owner GEMM 切 `BK=32, num_stages=4` 消除寄存器栈 spill（并实测证伪原“快慢环分组”方案）

**为什么放弃原“按 split-K 组隔离快/慢环”方案？（810E 实测证伪）**

在 PPU-173 前 8 卡（`T=8192, 117.44 MB/rank, D_ONLY`）逐一测出 4 条物理环的独立和组合带宽后，发现原方案的前提不成立：

| 环配置 | `D_ONLY` 中位数 (us) | 聚合带宽 (GB/s) |
|---|---:|---:|
| `F+` / `F-` 单环 | 1324.4 / 1323.1 | 88.7 / 88.8 |
| `S+` / `S-` 单环 | 2571.1 / 2571.2 | 45.7 / 45.7 |
| `F+ & F-`（双快环） / `S+ & S-`（双慢环） | 826.2 / 1715.2 | 142.1 / 68.5 |
| `1:1:1:1`（`F+,F-,S+,S-`） | 796.7 | 147.4 |
| **`2:2:1:1`（原 `[F+,F-,S+,F+,F-,S-]` 交错）** | **557.1** | **210.8** |
| `3:3:1:1`（`6F:2S` 分组） | 596.0 | 197.0 |

1. **原 `2:2:1:1` 交错排布已经让快/慢环同步到达**：快环承载 2× CTA（2× 流量）走 2× 带宽（88.8 GB/s），慢环承载 1× CTA（1× 流量）走 1× 带宽（45.7 GB/s），每跳通信时间天然相等，**不存在“组内快环干等慢环”**。
2. **任何偏离 `2:2:1:1` 的分组都会变慢**：
   - `T=8192 (grid=64)`：`interleaved = 738 us` vs `6F/2S = 768 us` vs `5F/3S = 780 us` vs `8F/0S = 942 us`；
   - `T=1024 (grid=32)`：`interleaved = 172 us` vs `2F/0S = 195 us` vs `1F/1S = 196 us`；
   - 即使 `T=256 (grid=16, groups=1)`：`interleaved = 117.1 us` vs 全快环 `118.3 us`（4 环并发反而比 2 环全快更快）。
3. **同为 `2:2:1:1` 时，连续分组反而劣化**：把相同物理环绑到连续 `pid`（`[F+]*22+[F-]*21...`）会使相邻 SM 流量集中在同一链路、降低条带打散度，`T=8192` 的 `D` 从 `738 us` 恶化到 `788 us`（`+50 us`）；而精确调平余数的 `tail64 (22/22/10/10)` / `bal32` / `inter6` 与原 `inter24` 几乎持平（`706~707 us`）。因此**保留原 `PPU810E_8GPU_RINGS` 交错表**。

**真正抓到的剩余瓶颈与改动：`BK=64, num_stages=2` → `BK=32, num_stages=4`**

通过阶段拆解（`T=8192`: `RS+AG = 560.9 us`、`Owner 独立 = 246.9 us`、融合 `733.4 us`，其中 Step G 占 `90.2 us`）与 `hgobjdump --dump-resource-usage` 发现：

- **根因**：在 `num_warps=4`（128 线程）做 `GM=128, N=32, BK=64` TF32 GEMM 时，每线程仅 `a` 的 fp32 tile 就占 `128×64/128 = 64 vreg`，叠加 `part_mix (32 vreg)`、`w (16 vreg)` 和 2 级软件流水缓冲直接挤爆 256 vreg 上限，**迫使编译器在 GEMM/Owner 里生成 284~424 B 栈 spill（108~160 条 private-memory 栈访存指令）**。
- **改法**：将默认 `block_k` 从 `64` 减半为 `32`（每线程 `a` 寄存器减半为 32 vreg），同时把 GEMM 循环流水深度从 `num_stages=2` 提高到 `num_stages=4`（用减半的 tile 换更深异步隐藏，总 shared memory 仅 `36864 B`）：
  - `sp=8, bm=16, w=4`（`T=8192`）：`STACK` 从 **`284 B → 72 B`**（栈访存 `108 → 26`，降 **75%**）；
  - `sp=16, bm=8, w=4`（`T=4096`）：`STACK` 从 **`424 B → 84 B`**（栈访存 `160 → 24`，降 **80%**）；
  - `w=8` 三档（`T <= 2048`）：保持 **`STACK = 0 B`**，且 4 级流水在所有小中 `T` 上均再快 `4~8 us`。
- **同步排除的两项反优化**：
  1. 在 RS/AG 把 `NT=4` 次 bulk load 提前批量发出再统一算/存：虽减少了 `s.wait vldcnt(0)` 串行，但拉长了 32 个 vreg 的 live range 挤爆寄存器，导致 `C` 反而变慢 `+74 us`（`559 → 633 us`）。
  2. 在 `_post_row` 把 20 个 `post/comb` 标量 load 提到 `NT` 循环外：多占 20 个跨循环常驻 vreg 挤爆 spill，导致 `D` 反而变慢 `+41 us`（`762 → 804 us`）。
- **实测效果（PPU-173 前 8 卡，6.1/6.2/6.3 全 PASS，`timeouts=0`）**：
  - 同进程 50-iter 两轮交错 A/B 全 `T` 提速：`T=256: 112→107 us`、`T=512: 122→115 us`、`T=1024: 168→160 us`、`T=2048: 255→250 us`、`T=4096: 422→405 us`、`T=8192: 736→713 us`（单次最佳 `707.2 us`，`min=698 us`）；
  - 独立 `test_rs_mhc_ag.py --bench`：`T=8192` 从 `752.8 → 732.9 us`（`-20 us`），`T=4096` 从 `439.3 → 425.2 us`（`-14 us`）。

---

#### 4 次 Commit 的 Ablation 执行结果总览

| Commit | 改动内容 | 810E 实测结果（`T=8192, H=4096, W=8`, `--ring810e`） |
|---|---|---|
| **Baseline (`9d1dc9b5`)** | 原始版本 | `convert_layout=76, vmem.wbinv=164`；`D = 995.2 us`（慢于 `B=809.1 us`） |
| **Commit 1 (`94f46e36`)** | `NT` 分段循环 + 纯 1D 逐字解包/打包去 `tl.join` + `_y_row` 压缩缓存 | `convert_layout` 76→11；`D = 800.9 us`（**`-194.3 us`, 1.24x**，反超 `B`） |
| **Commit 2 (`d1e68a1a`)** | `pre_buf` 去 32 次 `tl.sum` + `partial` 32 列对齐 + 单计数器 `_group_ready`（证伪并舍弃 `pad_fn` 转置） | `vmem.wbinv` 164→22；`D = 770.9 us`（同进程 50-iter `761.2 us`，再降 **`-30~34 us`**） |
| **Commit 3 (`07c1a04a`)** | 按 `chunk` 动态 5 档 `(SPLITS, BM, warps, max_groups)` + 分 `SPLITS` 屏障数组 | 小中 T（256~2048）8-warp 提速 **1.4x–2.57x**；`T=8192` 切 `8×16` 再降到 **`747~753 us`**（同进程 `736 us`） |
| **Commit 4 (`2b7c5918`)** | Owner GEMM 切 `BK=32, num_stages=4` 压栈 spill（证伪并舍弃快慢环分组） | `STACK` `284→72 B` / `424→84 B`；`T=8192` 降至 **`732.9 us`**（同进程 **`707~714 us`**, 累计 **1.36x–1.40x**, 领先 `B` 78~100 us、领先 `A` **2.19x**）；`T=4096` 降至 `405~425 us` |
