> 管什么：数据在显存各层怎么走、怎么访问才快，以及 shared memory 的 bank conflict 怎么避。

## 存储层级

### Register Spill（栈溢出 / Local Memory）

单个线程能用的硬件寄存器有上限（NVIDIA 与 PPU 810E 均为 256 个 32-bit 寄存器/线程）。当某一时刻活跃变量超过上限时，编译器在显存中为每个线程划出私有栈空间（Local / Private Memory），把塞不下的寄存器临时写出去、用时再读回，即 register spill。

- spill 虽经过 L1/L2 缓存，但延迟远高于寄存器，还会挤占 L1 带宽并拖慢发射。
- 810E 上可通过 `hgobjdump --dump-resource-usage=all` 的 `STACK SIZE`（每线程栈字节数）和反汇编里带 `%tid` 索引的 `vmem.st/ld` 确认是否发生 spill。

## Global 访存

### 合并访问

### 向量化访存

- PCCL `sym_reduce_kernel.h:610` 的 bulk load 返回 `uint4` 写入 `BytePack<16>.u4`，remote store 也直接接受 `.u4`，接口并非只支持 int64。FlagGems 将每 lane 的 128 位载荷拆成 lo/hi 两个 int64 是外部函数桥接的实现选择，不是 bulk 指令的硬件要求。PCCL 另有 bf16 与 fp32 的单元素及双元素转换特化。

- bf16 经 bulk 返回为 int64 lo/hi 是原始位打包，不是浮点到整数的数值转换，也不额外写显存。`_unpack` 用移位和 bitcast 将 bf16 位放到 fp32 高 16 位；`_pack` 先舍入为 bf16，再拼接原始位。若用 3 层 `tl.join` 把 8 个 bf16 拼成 `[V, 2, 2, 2]` 多维张量，Triton 为满足后续 `join` 会改写 `threadsPerWarp`（`[32,1]→[16,2]→[8,2,2]→[4,2,2,2]`），把原本在单线程寄存器里的 8 个数打散给 8 个线程，进而插入大量走 shared memory 的 `ttg.convert_layout`（配 `NT` 循环还会按 `NT` 倍放大，810E 上 `rs_mhc_ag_ring_bulk_kernel` 从 76 暴增到 279 次，耗时反升）；改用多个独立 1D 向量按 4 个 `int32`（每字 2 个 bf16）逐字解包/打包，所有变量始终保持同一 1D layout，bulk 路径 `convert_layout` 归零、栈 spill 大幅下降（810E 实测 995us → 801us）。lo/hi 两次完整 bulk load 是否合并需看机器码。

- PPU 的 warp bulk 访存：FlagGems `rs_norm_ag.py` 中 32 个 lane 传入同一 512B 对齐基址，每 lane 处理 16B，合计 512B；`b32x4` 是每 lane 的四个 32 位字。这里的 bulk 是 PPU warp 协作访存，不是 NVIDIA TMA。
- bulk 的 lane 映射（PPU-247 卡 0/1 实测）：512B 块里 lane L 的第 c 个分量（c=0..3）落在第 32c+L 个 4B 字。本地/远程、store/load 都是这个映射，每 lane 传同一基址或基址+16L 结果一样。所以普通的"每线程 16B 连续"向量 load（lane L 拿字 4L..4L+3）读出来顺序不对；用 bulk load，或每线程 4B、stride 32 的普通 load 才对得上。内存里本身是线性顺序，不是特殊格式。
- 每 lane 的 `uint4(x,y,z,w)` 拆为两个 64 位载荷：`lo=(y<<32)|x`，`hi=(w<<32)|z`；两者使用同一个 bulk 基址，不是给 hi 的地址加 8，也不是把整个 warp 的 512B 对半分。本例每 lane 16B 可容纳 8 个 bf16。
- `_bulk_st` 调用 global bulk store 写本地 residual/output，`_rbulk_st` 调用 remote bulk store 写下一 rank 的接收槽。`_ld` 对应 `ldcg`，`_ldv` 对应 `ldcv`；后者用于等待通知后读取 peer 写入的本地接收槽，并不表示向远端发起读取。源码明确标注接收槽读取绕过 L1；不能据此认为 cg 必然使用 L1，或 cv 自带 acquire 同步，PPU 更细缓存语义需查 SDK。
- owner 步是寄存器直发对端：`_pack(x * rrms * w)` 得到的 lo/hi 直接交给 `_rbulk_st`，最终机器码 `vmem.rmt.st.bulk.b32x4 vreg[4:7], [..]` 的源就是这 4 个寄存器，不经过本地暂存。同一循环里写本地 res/out 的 `_bulk_st` 是并列的另外两条 store，不是发送的数据来源。pass 2 重新 load 三个输入，是因为整行 7168 个 fp32 放不进寄存器。

### GEMM 输出与 bulk 载荷布局

256×256×64 的 GEMM block tile 中，64 是 K 维步长；输出 tile 是 256×256。转成 BF16 后，一行 256 元素正好是 512B，可由一个 32-lane warp 的一次 b32x4 bulk store 覆盖。

GEMM epilogue 的 shared 往返用来改变寄存器中元素的线程归属。MegaAttention-v2 的旧实验版按 `partition_C(identity_tensor)` 将 accumulator 转 BF16，写128×256行优先shared，分两轮发送；PR分支2ada9cb则用 `make_tiled_copy_C` 写FP32 swizzled shared，再用另一套 `TiledCopyS2R` 按发送布局读回，最后转BF16。当前配置为64×256 FP32 shared、64KiB，完整256×256输出分四轮。输入A/B布局、输出shared布局、scheduler的tile顺序和bulk载荷排列分别负责不同层次。

无论shared如何存放，发送寄存器都须符合bulk载荷排列：lane l的第j个uint32承载BF16列 `64*j+2*l`、`64*j+2*l+1`，写到远端uint32索引 `32*j+l`。旧版可直接从行优先shared取 `words[32*j+l]`；新版由CUTE按swizzled地址读出同一逻辑列。无需调用 `__ppu_swizzle_bulk_b32x4`，也不能把该intrinsic假设为通用lane-major转置。

接收区仍是 `[sender, owner_local_row, n_pitch]`，没有ICN拓扑相关的rank置换。pitch向上取整为256个BF16，列tile起点也是256的倍数，使字节偏移 `2*((sender*rows+local_row)*pitch+n0)` 为512的倍数；共同目标基址是否512B对齐还取决于分配基址。bulk接收寄存器值，源shared不是bulk地址参数。

同warp的lane使用同一个dst，每次发送一行并按行选owner。旧版N尾部使用普通store；2ada9cb用完整256列bulk写入已分配padding，reduce只读有效N列。完整256×256输出tile仍对应256次warp级bulk逻辑操作，不是所有线程的指令执行计数。

### bf16 / fp32 / int64 的位布局与打包

| 类型 | 位数 | 字节 | 存什么 | 在 bulk kernel 里的角色 |
|---|---|---|---|---|
| bf16 | 16 | 2 | 小数，精度低 | 显存存储和通信格式，省一半带宽 |
| fp32 | 32 | 4 | 小数，精度高 | 寄存器里做加法、平方和、乘法 |
| int64 | 64 | 8 | 整数 | 只当装 bit 的盒子，把 16B 交给 extern |

字节 = 位数 / 8。"高位/低位"指位号大小（位权），不是电平：位号大的叫高位。

各层从小到大嵌套，图里左高右低：

```
bf16:   [15 符号][14..7 指数 8 位][6..0 尾数 7 位]

fp32:   [31 符号][30..23 指数 8 位][22..16 尾数前 7 位][15..0 尾数后 16 位]
        └────────── 高 16 位 = bf16 格式 ─────────────┘└─── 低 16 位 ───┘

32 位字（2 个 bf16）:   [31..16 第 2 个][15..0 第 1 个]

int64（4 个 bf16）:     [63..48 #3][47..32 #2][31..16 #1][15..0 #0]
                        └──── 高 32 位 = 字 b ┘└── 低 32 位 = 字 a ┘

uint4（2 个 int64，8 个 bf16）:  .w=hi 高 32  .z=hi 低 32  .y=lo 高 32  .x=lo 低 32
```

- bf16 就是 fp32 去掉尾数后 16 位，符号和指数完全一样。所以 bf16 → fp32 只要左移 16 位补 0，数值不变；fp32 → bf16 要把低 16 位舍入掉，这一步丢精度。
- FlagGems 对应代码：
  - `_bf16x2`：`w << 16` 取低 16 位那个 bf16，`w & 0xFFFF0000` 取高 16 位那个，都放到 fp32 的高 16 位再 bitcast。
  - `_word`：`lo | (hi << 16)`，第 1 个放低 16 位。
  - `_q`：`(a & 0xFFFFFFFF) | (b << 32)`，字 a 放低 32 位。
  - C 端 `U4(lo, hi)`：`make_uint4(lo 低32, lo 高32, hi 低32, hi 高32)`。`uint4` 是 4 个 uint32 的向量（16B），名字里的 4 是分量数，不是 4 bit。
- 拆成两个 int64 的原因：Triton `extern_elementwise` 只能传标量，传不了 `<4 x i32>`。wrapper 被 alwaysinline 内联后，拆和拼都被优化掉，只剩一条 bulk 指令。
- 写进内存是小端序，低位在低地址：

```
地址:  +0 +1 | +2 +3 | +4 +5 | +6 +7 | +8 ...... +15
       #0    | #1    | #2    | #3    | #4 ...... #7
       └── lo 低 32 ┘└── lo 高 32 ┘└───── hi ─────┘
```

- 这套规则的作用：打包和解包都按"先出现的元素放低位，低位放低地址"，8 个 bf16 从读进 int64、拆成 fp32 算、拼回 int64 写出，顺序始终一致。
- 一个线程里的完整流程：

```
显存 8 个 bf16 (16B)
  │ _ld: bulk 读成 2 个 int64（bit 不动）
  ▼
_unpack: 每个 bf16 左移 16 位成 fp32（数值不变）
  ▼
8 个 fp32 在寄存器里算 add / 平方和 / 乘 rrms / 乘 w
  ▼
_pack: 每个 fp32 舍入成 bf16（丢精度），两两拼 32 位，再拼 int64
  ▼
2 个 int64 → U4 拼 uint4 → rmt.st.bulk 发到对端
```

- ring 每跳都把部分和舍入回 bf16，归约跳数越多误差越大：8 卡 RS 实测 5872 万元素中有 1 个超过 0.05（参考值是 fp32 一次性求和）。

## Shared Memory

### 声明与分配

动态 shared 用 `extern __shared__ char smem[]` 声明入口，launch 第三个参数指定每 block 的字节数。执行时系统为 block 提供空间，同 block 共享，不同 block 独立，无需 malloc/free，内容不自动清零。结构体只定义布局，reinterpret_cast 和引用只访问已有空间。

MegaAttention-v2 的 ppu_gemm_rs.cu 请求 256 KiB，CUTLASS device_kernel 提供 shared 首地址；epilogue 使用首地址加 192 KiB，复用最后 64 KiB，存放 128×256 个 bf16。MaxDynamicSharedMemorySize 属性设置允许上限，launch 第三个参数指定实际用量。

### bank 与 bank conflict
- smem 分 32 个 bank，每个 4B，地址按 128B 一圈轮流映射到 bank 上。
- 同一个 warp 里多个线程访问同一个 bank 的不同地址，就要排队串行，这就是 bank conflict。
- 典型场景：tile 每行 128B，按列读（`ldmatrix`、转置）时 8 行的同一个 16B 块全落在同一组 bank，8 路冲突，要串行 8 次。

### padding 与 swizzle
**padding**：每行多留 16B，行跨度变 144B，各行错开 bank。代价是浪费空间，行跨度不再是 2 的幂，向量访问和 TMA 都不好配。

**swizzle**：写 smem 时按 XOR 规则打乱存放位置，不多占空间。128B swizzle 是把一行看成 8 个 16B 小块，块号和行号低 3 位做 XOR：

```
chunk' = chunk ^ (row % 8)
addr   = row*128 + chunk'*16      // smem 起点要 1024B 对齐
```

类比：8 辆车都想停 1 号车位只能排队；按"尾号 XOR 车位号"重新分配，一人一个位，一次停完。

| 模式 | XOR 位数 | 周期 | 用在 |
|---|---|---|---|
| 32B | 1 | 2 行 | 每行 32B |
| 64B | 2 | 4 行 | 每行 64B |
| 128B | 3 | 8 行 | 每行 ≥128B，最常用 |

CUTE `Swizzle<3,2,3>` 按元素偏移做 `offset ^ ((offset & 0xE0) >> 3)`：保留低2位，把原偏移的bit5–7异或到bit2–4。ACTLIZE FP32 epilogue将它复合在8×32、stride=(32,1)的atom上。在这个atom内，`offset=32*r+c`，于是物理列为 `c ^ (r<<2)`；等价于4个float组成16B组，组号与行号r做XOR，组内顺序不变。扩展到64×256的完整布局由 `tile_to_shape` 决定，不能把atom公式直接当成整块row-major地址公式。写端和读端共用同一layout，不需要单独逆变换；降低bank冲突的效果仍取决于实际线程访问模式，未实测。

平台差异：
- sm90：TMA 搬数据时硬件顺手 swizzle，读端（`ldmatrix`/wgmma）配同一种模式。
- sm80 / 810E：没有 TMA，用 `cp.async` 写 smem 时自己对地址做 XOR，CUTLASS 的 sm80 kernel 就这么干。
- 通信 kernel 基本是连续 1D 访问，一般用不上，主要是 GEMM / attention 的事。
