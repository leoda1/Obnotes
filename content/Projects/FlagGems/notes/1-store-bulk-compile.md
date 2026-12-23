# 普通 store vs bulk 指令：纯访存对比（16 × 810E）

## 1. 测试步骤

脚本：`liuda/claude-trash/bulkbw/bulk_vs_store.py`（临时目录，未进仓库）。它从 `fused_rs_norm_ag.py` 加载 bulk 指令封装，可用 `RSNAG_PATH` 指定路径。

```bash
# 224 或 246，liuda 容器内（两台的 /workspace 是同一个 CPFS）
cd /workspace/liuda/claude-trash/bulkbw
RSNAG_PATH=$PWD/fused_rs_norm_ag.py TRITON_CACHE_DIR=$PWD/tcache FLAGGEMS_PPU_BULK_CACHE=$PWD/cache \
  torchrun --nproc_per_node 16 bulk_vs_store.py
```

先做正确性检查（copy 后读回，与发送方数据逐跳比对），再测时间。一次 launch 在 kernel 内连续搬 30 跳（2×(16-1)，同真实 ring kernel），每跳耗时 = 单次 launch 耗时 / 30。每档跑 20 次取平均，重复 5 轮取中位数，最后取 16 个 rank 里最慢的那个。

## 2. 测什么

- 只测访存，不含 norm，也没有 ring 的 signal/wait。H=6144，bf16，一行 12288B。每个 program 256 线程，每线程 16B。
- **普通**：`tl.load` / `tl.store`，实际指令是 `ppu.ld/st.global.v4.b32`。
- **bulk**：一个 warp 32 lane 合成一次 512B，指令是 `ldcg/stcg.bulk`、`remote_store_bulk_ncp`，与 `fused_rs_norm_ag.py` 里用的相同。
- **remote**：按 pccl 810E ring 写给后继卡（走 ICN）。**local**：写本卡显存。
- **store**：寄存器里直接生成数据，只写不读。**copy**：先读本卡显存，再写出去，等于真实 kernel 每一跳做的事。
- **C=28**：28 个 channel 分到 7 种 ring 上，与真实 kernel 一致，56 个 program。**C=1**：所有数据只走一条链路，64 个 program。
- 行数和 T 的关系：真实 kernel 每跳每 rank 搬 T/16 行。所以 128 行对应 T=2048，1024 行对应 T=16384。

## 3. 性能数据

### 3.1 按 T 测，一次 launch 搬 30 跳（2026-11-11，224）

正确性：local、remote C=1、remote C=28 三种情况，256 行 × 30 跳，普通和 bulk 的 copy 在 16 卡上全部正确。

**远程写，C=28，每跳 T/16 行**

| T | 每跳数据量 | copy 普通 / bulk (us/跳) | copy 倍数 | store 普通 / bulk (us/跳) | store 倍数 |
|---|---|---|---|---|---|
| 2048 | 1.57MB | 9.66 / 7.43 | **1.30x** | 8.70 / 6.47 | **1.35x** |
| 4096 | 3.15MB | 19.34 / 15.01 | **1.29x** | 17.24 / 12.81 | **1.35x** |
| 8192 | 6.29MB | 38.85 / 30.03 | **1.29x** | 34.38 / 25.63 | **1.34x** |
| 16384 | 12.58MB | 77.76 / 60.14 | **1.29x** | 68.86 / 51.20 | **1.34x** |

带宽：copy 普通约 162 GB/s、bulk 约 210 GB/s；store 普通约 182 GB/s、bulk 约 245 GB/s，四档基本不变。

一次调用 30 跳合计（copy）：T=2048 普通 289.9us、bulk 223.0us，省 67us；T=4096 省 130us；T=8192 省 265us；T=16384 省 528us。

### 3.2 单次 launch 只搬一跳（2026-11-10，246，旧测法）

**远程写，C=28（真实 kernel 的形态）**

| 行数 | 对应 T | 数据量 | copy 普通 / bulk (us) | copy 倍数 | store 普通 / bulk (us) | store 倍数 |
|---|---|---|---|---|---|---|
| 1024 | 16384 | 12.6MB | 69.3 / 51.7 | **1.34x** | 68.5 / 50.7 | **1.35x** |
| 8192 | 131072 | 100.7MB | 526.4 / 381.0 | **1.38x** | 525.0 / 389.8 | **1.35x** |

T=2048、4096、8192（1.6、3.1、6.3MB）的结果不可用：耗时都在约 21us 或约 44us 两个固定值附近，不随数据量变化，被单次 launch 的固定开销主导，同一档里出现了 1.0x 到 1.98x 的倍数。3.1 的 30 跳测法就是为了解决这个问题。

**远程写，C=1（单条链路）**

| 数据量 | copy 普通 / bulk (GB/s) | 倍数 |
|---|---|---|
| 12.6MB | 30.9 / 41.6 | 1.34x |
| 100.7MB | 31.3 / 42.0 | 1.34x |

**本地访存，100.7MB**

| 操作 | 普通 / bulk (GB/s) | 倍数 |
|---|---|---|
| load | 1126.5 / 1060.3 | 0.94x |
| store | 1924.7 / 1942.5 | 1.01x |
| copy | 472.3 / 490.6 | 1.04x |

## 4. 编译坑

- int64 地址转出来的指针不带对齐信息，普通 `tl.store` 会被编成 `ppu.st.global.b16`，每次 2B，load 不受影响仍是 v4.b32。这种情况下测出的普通 store 偏慢，不能用来对比。
- 修法：`tl.multiple_of(ptr, 16)` 后变成 `ppu.st.global.v4.b32`，每次 16B。这也说明 `tl.multiple_of` 对标量指针有效。
- 看实际生成的指令：设 `TRITON_CACHE_DIR`，在缓存的 `.llir` 里查 inline asm 中的 `ppu.st.global.*` / `ppu.ld.global.*`。LLVM 层的 `store <N x T>` 是寄存器或共享内存访问，不代表全局访存宽度。

## 5. 结论

1. **bulk 只对远程写有收益，从 T=2048 到 16384 都是稳定的 1.29 到 1.35x。** 30 跳测法下 copy 1.29 到 1.30x、store 1.34 到 1.35x，倍数不随 T 变化。线上 prefill T≈2048 时，一次调用纯访存部分 bulk 约省 67us（289.9 → 223.0us）。
2. **本地访存不需要 bulk。** 本地 load、store、copy 两种方式差距都在 ±6% 以内。
3. **收益来自远程写这一步。** store（只写）比 copy（读 + 写）倍数略高。30 跳测法下源数据每 rank 47 到 377MB，copy 带宽比 store 低约 10%，可能是源数据不再命中缓存，本地读开始占时间；单跳测法下两者几乎相同。
4. **旧测法的小 T 数据作废。** 单次 launch 只搬一跳时，T≤8192 被约 20us 的固定开销盖住，看起来像没有收益，实际有 1.3x。
5. **单链路带宽偏低，原因未查。** bulk 单链路 42 GB/s，低于之前测的 88 GB/s。猜测是取 16 个 rank 最慢值时卡在了 53 GB/s 那档链路上。
6. **机器差异未排除。** 3.1 在 224 测、3.2 在 246 测。T=16384 的 copy 带宽 30 跳测法是 162/210 GB/s，单跳测法是 181/243 GB/s，差异可能来自测法（源数据是否在缓存）或机器，未区分。
