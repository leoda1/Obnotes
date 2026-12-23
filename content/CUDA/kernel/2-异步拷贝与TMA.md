> 管什么：让数据搬运和计算重叠的那套机制，从 sm80 的 cp.async 到 sm90 的 TMA，以及配套的 mbarrier。

## cp.async
sm80 引入，global → smem 异步拷贝，不经过寄存器。
- 每个线程自己搬 4/8/16B，地址自己算。
- 用 `cp.async.commit_group` 打包、`cp.async.wait_group` 等待。
- 810E 上能用的异步拷贝就是这个（ISA 里对应 `vmem.ld.tsm.zfill` + `vmem.acp.commit.grp`）。

### Triton 的软件流水线 `num_stages`
Triton 在 `tl.range(..., num_stages=S)` 里把循环体里的 `tl.load` 自动改写成基于 `cp.async` 的环形多级缓冲（软件流水线），让“搬后面几轮的数据”和“算当前这轮的 `tl.dot`”重叠：
- **环形缓冲区大小**：在 shared memory 开 `S - 1` 个槽位（比如 `S=2` 是 1 个预取槽，`S=4` 是 3 个预取槽，按 `step % (S - 1)` 轮转复用）。
- **执行节奏**：
  1. **Prologue（预热）**：进循环前，一口气异步发出第 `0 .. S-2` 轮的 `cp.async`。
  2. **Mainloop（稳态）**：每次迭代等最早发出的那轮数据到齐 → 从 smem 读进寄存器算 `tl.dot` → 同时顺手异步发出后面第 `i + S - 1` 轮的 `cp.async`。
  3. **Epilogue（收尾）**：最后 `S - 1` 轮不再发新请求，只把在途数据依次算完。
- **取舍（为什么 `BK` 减半 + `num_stages` 翻倍常更快）**：
  - `S` 越大，在途访存越多、越能藏住 HBM/L2 延迟；但 smem 占用按 `(S - 1) × tile 大小` 增长。
  - `BK` 过大时，单个 tile 读进寄存器容易挤爆 256 vreg 触发栈 spill；把 `BK` 缩小一半（寄存器减半压掉 spill），同时把 `S` 翻倍（smem 总量差不多甚至更稳，隐藏延迟更深），往往比大 `BK` + 浅流水更快。

### 跨输出 tile 的预取与 shared 复用

PPU890 ACTLIZE persistent overlap prologue 先启动下一输出tile的前S−1个A/B stage，再执行当前tile epilogue，epilogue只能使用最后一个stage。256×256×64、BF16、4 stages时，每stage64KiB，epilogue偏移192KiB；完整256×256 BF16输出128KiB放不下，可按128行分两块复用64KiB。此适配未实测。

每块必须经历写shared→全CTA barrier→读shared发送→全CTA barrier；尾行只能跳过发送，不能跳过barrier。若发送指令接受寄存器值，shared可在所有读者取完值后复用；这不代表远端写完成，发布仍需单独的fence/完成协议。最后一个输出tile没有下一轮prologue，也必须靠当前mainloop排空和读者同步保证shared可复用，不能依赖下一轮“顺便同步”。预取与epilogue交叠不等于下一tile的MMA与发送交叠。

## TMA
sm90 起才有的专用搬运单元。一个线程发指令，TMA 自己算地址、自己搬，不占其他线程。

810E 大概率没有（sm80 档，未实测）。PCCL 里唯一的 `cp.async.bulk` 在第三方 DOCA 代码里，被 `DOCA_GPUNETIO_VERBS_HAS_TMA_COPY` 宏包着，默认不开。

### 1D 块拷贝 cp.async.bulk
搬一段连续字节，参数是地址和字节数。通信 kernel 多用这个。

### 张量拷贝 cp.async.bulk.tensor
TMA 的张量模式：host 上用描述符讲清楚多维张量长什么样，kernel 里给坐标，一条指令搬一个 tile。

| | `cp.async.bulk` | `cp.async.bulk.tensor` |
|---|---|---|
| 搬什么 | 一段连续字节 | 1D~5D 张量里的一个 tile |
| 怎么寻址 | 地址 + 字节数 | 描述符 + 坐标 |
| stride / 越界 | 自己算 | 硬件处理，越界填 0 |
| swizzle | 无 | 有（32/64/128B） |
| multicast | 无 | 一次读广播给 cluster 内多个 CTA |

流程：
1. host：`cuTensorMapEncodeTiled` 生成 128B 的 `CUtensorMap`（基地址、各维大小和 stride、类型、box 大小、swizzle）。
2. 以 `__grid_constant__` 参数传进 kernel。
3. 一个线程发指令，绑一个 mbarrier。
4. 搬完靠 mbarrier 的字节计数通知大家。

```cpp
asm volatile(
  "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
  " [%0], [%1, {%2, %3}], [%4];"
  :: "r"(smem_addr), "l"(&tmap), "r"(x), "r"(y), "r"(mbar_addr) : "memory");
```

主要用在 GEMM / attention（CUTLASS 3.x、FlashAttention-3）做 warp specialization：少数线程管搬运，其余 warp 专心算。

### 写回与规约
- smem → global：`cp.async.bulk.tensor.2d.global.shared::cta`。
- 写回顺便累加：`cp.reduce.async.bulk.tensor...add`，store 时 reduce 的 TMA 版。

## mbarrier

### 字节计数与完成通知
TMA 指令绑定一个 mbarrier，按到达的字节数计数，到齐了才放等待的线程过去。
