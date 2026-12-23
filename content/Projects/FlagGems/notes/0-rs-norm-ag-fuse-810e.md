
## 1. 为什么能省

纯 TP 下 `all_reduce(x)` 之后每张卡都对全部 T 行做 `add + RMSNorm`，是 16 份重复计算。拆成 RS + AG 后，每卡只对自己的 `ceil(T/N)` 行做 add + norm，通信量和一次 AR 相同（RS + AG = AR）。residual 只保存本卡的行，层间不再汇齐。

## 2. 数据怎么走

- 810E 不是 fullmesh：每卡 5 条 ICN，2 条 106 GB/s、3 条 53 GB/s，16 卡里很多卡对没有直连。
- 改成 ring：用 pccl `ring.xml` 的 7 种 ring（`PPU810E_RINGS`），每跳都是 ICN 直连；重复成 28 个 channel 同时跑，把各条链路都用上。`ppu810e_rings(phys_ids)` 按参与的卡裁剪。
- 一次调用：RS 走 N-1 跳（每跳 bf16 累加，同 pccl）→ owner 加 residual 做 RMSNorm → AG 走 N-1 跳。

## 3. 同步：每 program 一个单调 flag

- program `pid` 属于 channel `pid % C`，处理每个 chunk 的行 `pid, pid+G, ...`；接收方是后继卡上同一个 `pid`，所以两端行划分天然一致。
- 每跳写完用 release 原子把后继的 flag 置为 `base + step`，接收方 acquire 自旋到 `>=`。一次调用 2N-2 跳，flag 只增不减；接收槽按 parity 两份交替，跑得快的卡进入下一次调用也不会覆盖正在读的数据。
- grid 不超过 SM 数，保证所有 program 同时驻留，跨卡等待不会死锁。

## 4. 传输：bulk 与 store 指令

**bulk 指令**

- Triton 普通 store 写 peer 只有 DMA 的 ~70%。pccl 用 `__ppu_remote_store_bulk_ncp_b32x4`：一个 warp 32 lane 各 16B 合成一次 512B 远端写。Triton 发出同一条指令后单链路 88 GB/s，约为 DMA 的 94%。
- 每次访问的基址必须 512B 对齐。
- bulk store 在远端是 lane 交错布局，只有 bulk load 能读回，所以一份数据的读写两端都要用 bulk（同 pccl `ReduceOrCopyMultiBulk`）。寄存器里是行的固定排列，逐元素加法和整行平方和不受影响。

**两个 kernel 的数据流**

| | `rs_norm_ag_ring_bulk_kernel` | `qkv_norm_ag_ring_kernel` |
|---|---|---|
| 每卡输入 | 整张部分和 `[T, H]`，还没跨卡求和 | 本卡的行 `[e-b, D]`，值已完整 |
| 流程 | RS 逐跳累加 → owner 加 residual 做 RMSNorm → AG | owner 对 q、kv 各做 RMSNorm → AG，没有 RS |
| 一行宽度 | H=6144，12288B = 24 × 512B | D=2624，5248B = 10 × 512B + 128B |
| 访存 | bulk | 普通 load/store |

**为什么 RS kernel 能用 bulk**

行宽是 512B 的整数倍（构造函数要求 `H % 256 == 0`），`x`、`residual`、`weight`、`out` 和 IPC 槽都 512B 对齐，每行起点都对齐。每 program 取 `V=256` 线程、一行 `NT=3` 个 tile 精确覆盖，没有 mask。

**为什么 qkv kernel 不能用 bulk**

- GLM-5 的 q=2048、kv=512、k_pe=64，所以 D = 2048 + 512 + 64 = 2624，一行 5248B，不是 512B 的整数倍。第 i 行起点 % 512 = (i × 128) % 512，每 4 行才有 1 行对齐。
- 单行内 q+kv 共 5120B 是整块，但 k_pe 只有 128B，凑不满一个 warp。
- D 由上游 qkv_a GEMM 的输出宽度决定，kernel 改不了。bulk 又要求读写两端配对，不能只让一部分访问走 bulk。
- 所以它用 `BLOCK=4096` 一次读整行，`cols < D` 做 mask，普通 `tl.load` / `tl.store`，只保证 16B 对齐（5248 是 16 的倍数）。

## 5. Triton 发 bulk 指令的三个坑（`ppu_bulk` 部分）

1. Triton 没有这条指令：用 `extern "C"` wrapper 编成 bitcode，作为 `extern_libs`，`core.extern_elementwise` 调用。
2. Triton 的 opaque pointer 经 `llvm-irformatter` 转回 LLVM 13 时 intrinsic 指针变成 `i8 addrspace(1)*`，ppu-llc 报类型错。进程内替换 irformatter，补回 `<4 x i32> addrspace(1)*`。
3. wrapper 带 `target-cpu/target-features`，不会内联进 kernel；去掉属性并加 `alwaysinline`。

## 6. 线程布局：不能补齐到 2 的幂

Triton block 必须是 2 的幂。H=6144 一行 768 个 16B，补到 1024 后多出的 warp 要写到 dummy 区，ICN 多 33% 流量且同址写被串行化，这是 bulk 版一度比普通版还慢的主因。现在每 program 用 `V` 线程（768 的最大 2 的幂因子 256），一行按 `NT=3` 个 tile 精确覆盖，没有任何 mask。

## 7. 结果与剩余差距

16 卡（246，单位 us）：

|     T | AR+norm（现状） | pccl RS+norm+AG | Triton bulk ring | CUDA ring |
| ----: | ----------: | --------------: | ---------------: | --------: |
|   512 |         584 |             233 |              193 |       161 |
|  2048 |         455 |             416 |              331 |       409 |
|  4096 |         624 |             657 |              612 |       564 |
| 16384 |        1835 |            1674 |             2011 |      1797 |

GLM5.2 prefill 的 `chunked_prefill_size=2048`，实际 T≈2048，在这个区间 Triton bulk 最快。大 T 慢 CUDA 约 10% 的原因：`extern_elementwise` 只能返回一个标量，每个 16B 的 bulk load 拆成 lo/hi 两次；要消掉需 Triton 支持返回 uint4，或找到 ppu inline asm 的 bulk load 写法（目前没找到）。