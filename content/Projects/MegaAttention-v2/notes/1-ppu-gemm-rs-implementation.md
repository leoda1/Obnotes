# PPU890 GEMM + ReduceScatter 首版实现

## 实现与精确布局

连续 BF16 A[M,K]、W[N,K]，每 rank 沿 K 产生部分和。当前改为 ACTLIZE PPU0015 `PERSISTENT_OVERLAP_PROEPILOGUE` mainloop，显式传入 `Config::TileScheduler`，命中 `ppu_aiu_gemm_persistent_overlap_prologue.hpp`；tile 256×256×64、warp 64×64×64、4 stages，FP32 accumulator，epilogue 舍入 BF16。**本次 persistent 版本仅做本地静态验证，未编译、未上机；下文已有8卡证据属于旧 DEFAULT 版本。**只接受 K%8=0，满足 A/W 每行 16B 对齐；M/N 允许尾部，组大小 1–8。K=65 的旧试验没有完成，现入口在设备查询、handle 分配及 launch 前明确拒绝。

令 P 为 rank 数，R=ceil(M/P)，Q=ceil(N/256)*256。每 owner 分配 BF16 `recv[P,R,Q]`，基址 512B 对齐；字节数为 `2*P*R*Q`。owner o 的有效行数为 `max(0,min(R,M-o*R))`。全局行 m 属于 owner=floor(m/R)，owner-local row=m%R。sender r 写 `peer[owner][(r*R+m%R)*Q+n]`。无效 owner/行和 N padding 不读；当 M<P 时空 owner 仍是通信组成员，必须参加两次全组同步，即使无需 launch reduce。

CUTE `TiledMma.get_thread_slice(tid).partition_C(identity_tensor)` 给出每个 accumulator 元素的真实坐标，epilogue 按行 `[0,128)`、`[128,256)` 分两次将 BF16 写入同一个 row-major shared chunk。每块128×256×2=65536B，整tile原需131072B，不能塞进overlap路径保留的单stage。两个区间互斥且覆盖全部真实坐标；每次写完CTA barrier，再由16个warp各处理8行，每行256 BF16=512B。无效M行仅跳过发送，绝不提前退出分块循环或barrier。

没有沿用原 ACTLIZE epilogue 的 shared swizzle，也没有假设 accumulator 自然排列。主循环自身仍使用其 A/B swizzled layout，并交错为 `[A0,B0,A1,B1,A2,B2,A3,B3]`；输出 shared chunk 为普通 row-major。这与scheduler的tile swizzle、bulk载荷排列是三件不同的事。

PPU890 实测 bulk 载荷规则：lane l 的 uint4 分量 j 写到共同基址后的 **uint32 索引 32*j+l**。换成 BF16，是第 `2*(32*j+l)`、`2*(32*j+l)+1` 两元素。因此从 shared 的 uint32 view 读取 `words[l] / words[32+l] / words[64+l] / words[96+l]`，即可得到 row-major 远端数据。所有 lane 传同一 dst，不能加 lane 偏移。N tile 从 256 的倍数开始，Q 为 256 倍数，因此每个 bulk 共同基址始终 512B 对齐；本实现保守要求该对齐，不声称硬件最低要求就是 512B。

bulk 从不跨行或 owner 边界；跨 owner 的 M tile 逐行选择目标。最后不足256列走受边界保护的普通 BF16 store，因此不覆盖 padding 或下一行。self owner 使用本地 bulk，其余使用 remote bulk。源端只经过寄存器/shared，不把完整 C 写入本卡中间 HBM。

`__ppu_swizzle_bulk_b32x4` 的 probe 另存实际排列，不能当作普通 lane-major→bulk 转置；实现完全不依赖该 intrinsic。shared bank-conflict swizzle 与 bulk 载荷排列是两件事。

## 完成、消费与接收区复用

每个写线程在 CTA 处理完全部输出 tile 后执行一次 `__ppu_threadfence_system_uncache()`，位置在 `Scatter` 析构函数：`GemmUniversal` 在 tile 循环前为每个 CTA 构造一个 epilogue 对象，函数结束时析构。fence 覆盖该线程此前所有 store，不只最后一个 tile。每 CTA 的所有写线程都直接参与 fence；不借一线程代表其他 warp，更不借一 CTA 代表全 grid。末尾一次 fence 能否在 PPU 上保证远端写对 reduce 可见，尚未上机验证。PCCL `prims_simple_base.h` 的 worker barrier→system-uncache fence→tail 是源码参考，但这里不复刻其独立 tail 协议。实测产物包含 remote bulk 与 `smem.fence.sys; s.wait s_fence_sys`。

调用顺序必须为：

```text
全部 rank：scatter(本 rank 当前 stream)
全部 rank：同步自己的 producer stream → 全组 host rendezvous
全部 owner：reduce(本 rank stream)
全部 rank：同步自己的 consumer stream → 全组 host rendezvous
允许下一轮 scatter 复用 recv
```

只同步 owner 的本机 stream 不够：其他 sender 可能还未结束。第二次同步不能省，慢 owner 尚未读完时，快 sender 下一轮会覆盖旧数据。每轮完整 recv 仍需要复用契约；“全量槽”不等于永久安全。

测试入口是一进程管理 P 个设备：先提交所有 scatter，再同步全部设备；然后提交所有 reduce，再同步全部设备。因此 CPU 流程本身完成全组 rendezvous。多进程调用必须换成正确 TP group 的 host barrier，并在每个 rank 的本地 stream 完成之后执行；严禁把 host barrier 单独当作设备完成。peer 表必须是当前设备上下文可访问的映射，不能跨进程直接交换未经 IPC/VMM 映射的裸指针。

测试以 hggcDeviceEnablePeerAccess 启用本进程 UVA peer access，所有设备先分配接收区并保持存活；接收区初始化后显式同步全部设备，之后才允许任何 sender scatter，避免 peer 初始化覆盖已到达的数据。多进程 IPC/symm allocator 暂未提供。A/W/recv/output 在相关操作完成前不得释放；并发请求和 stream 必须拥有独立接收区，或用外部串行化保护。测试在每轮结束后才复用同一 recv。

owner reduce 多 CTA 沿 sender 维按 rank 顺序累加 FP32，最终舍入 BF16；对 peer-written memory 使用 volatile 强制发出读取；C++ volatile 本身不保证绕过 cache，不能将其当作缓存一致性证明。数值语义为 `BF16(sum_r FP32(BF16(A_r@W_r.T)))`，不是单次 FP32 全量 GEMM，也不保证与任意 collective 的加法顺序逐位相同。

## Overlap 的范围

当前使用静态 persistent scheduler，显式配置当前device、`multiProcessorCount`、`tb_per_cu=1`及Heuristic raster order。静态scheduler无workspace；入口检查workspace为0、CU数量有效及can_implement，编译期检查schedule/tag及非dynamic属性。物理grid由ACTLIZE按CU数和问题大小限制，一个CTA可循环处理多个输出tile。Heuristic与tile swizzle保留ACTLIZE默认规则，不新增手写tile顺序。

shared总量262144B，每个A+B stage为65536B，`EpilogueSmemShift=196608`。编译期约束偏移、对齐、epilogue完整结构大小及偏移后范围；`smem_epilogue`字段匹配指定kernel接口。kernel先算完当前tile，fetch next，再在next有效时启动其prologue，最后调用当前tile epilogue。prologue只写stage0–2；scatter两块始终复用stage3，不覆盖预取数据。

生命周期静态核对：

- 主循环末尾没有额外`cp_async_wait<0>()`；它在`k_tile_count<=0`后不再发有效AIU copy，但继续提交空group、wait及CTA barrier，直到pipeline排空。有next时其prologue只重新占stage0–2；无next时不发prologue，stage3同样已结束当前tile的读取/写入。scatter入口CTA barrier确保所有线程完成当前mainloop读取，不靠next prologue提供同步。未额外加wait全部预取完成，以免主动消除overlap机会。
- 每块写shared→全CTA barrier→读shared并发store→全CTA barrier。bulk传入的是`uint4`寄存器值而非shared地址，普通尾列store也读取值；后一个barrier防止下一块覆盖尚未读取的数据，不把shared重用等同于远端写完成。
- 第二块的读后barrier保证stage3读取结束，下一tile mainloop才能重新使用stage3；逐tile的fence及其后的冗余barrier已移除。所有尾行/尾列线程仍参加相同数量barrier。旧版ISA中编译器在`__syncthreads`前插入`s.wait vstcnt(0)`，若当前版本相同，每块发送后的barrier仍会等待远端store计数清零；row-major bank冲突及寄存器压力的影响未测。

重叠范围仅为**下一输出tile的A/B prologue预取与当前tile的转换/发送可能交叠**，不是同一CTA下一tile的MMA与当前发送同时执行。shared分离和控制流是源码推导；编译器指令调度、同步语义的上机回归与实际隐藏比例尚未验证，不能承诺完全隐藏或性能提升。

后置 reduce 不与本机 GEMM 同时执行。全组 host rendezvous 不能放入一个端到端 graph capture；仅单独捕获 scatter/reduce launch 也不能省略 graph 之间的完成与复用协议。首版是可运行的分阶段正确性实现，尚不是直接可插入 K3 推理 graph 的融合。

qkvg 是 column-parallel 纯 GEMM，不调用此 RS。o 是 row-parallel 候选；普通 all-reduce 消费者还需要 AG 才能拿到完整 M 行，SP shard 消费者也必须核对 token offset、实际 TP group、residual 与原框架归约开关。未接入 sglang、K3 或 logits 验证。

## 构建、运行及证据

本次persistent改动：本地无hgcc，未编译、未运行GPU测试或benchmark、未连接远端。Python AST检查通过；按源码PPU0015 CLayout `((4,8),(2,2,2)):((32,1),(16,8,128))`、4×4 warp及4×4重复枚举65536个唯一坐标，两块各覆盖32768个shared元素。CPU枚举(256,256,1)、(513,520,8)、(3,257,8)、(1025,768,8)、(2048,7168,8)的(M,N,P)，发送地址全部唯一且覆盖有效输出，尾部不越owner/pitch。这是源码算术模型，**不是hgcc实例化真实CUTE分区或设备验证**。`tests/test_ppu_gemm_rs.py`未修改，baseline全部保留。用户仍要求暂停上机。

下列构建/8卡结果均为改动前DEFAULT版本历史证据，不代表当前源码已通过：

A02，8×ZW-M890P，capability 8.9；容器 liuda，SDK `/usr/local/PPU_SDK`，hgcc `2.1.1-a5c56e`。开始时8卡无其他作业；只运行自建测试，不干扰其他服务。实际独立目录 `/workspace/liuda/gemm_rs_20261111_1705/`（宿主机前缀 `/bmcp_lvm_fs/cusa/liuda/`）。

```bash
python3 tests/test_ppu_gemm_rs.py --actlize /workspace/liuda/actlize \
  --build-dir /workspace/liuda/gemm_rs_20261111_1705/review_final --ranks 8 --repeat 3 --k3-smoke
# 已构建时加 --skip-build；只编译用 --build-only
/usr/local/PPU_SDK/bin/hgobjdump --dump-isa \
  /workspace/liuda/gemm_rs_20261111_1705/review_final/libppu_gemm_rs.so
```

实际命令保存 build.json；原始 build.log、results.json、isa.txt 保存于 review_final。测试包含远端 uint4 mapping probe（无 swizzle/有 swizzle）、每轮变化输入、同槽重复复用、非整除 M/N/K tile、M<P 空 owner、K=65 host 拒绝。probe 源码即 C++ 中的 probe_bulk，调用和期望排列在 Python，便于复现。

测试用 [-4,4]/8 离散输入，CPU 汇总每 rank BF16 部分和作为参考，要求逐元素完全一致；这是精确布局/同步测试，不替代真实模型随机分布误差评估。四形状为 (256,256,64)、(513,520,72)、(3,257,72)、(1025,768,128)。双卡旧版本每形状10轮已通过；最终八卡上述四形状各3轮通过，另外 `--k3-smoke` 验证 (2048,7168,1536) 一轮通过，逐元素误差均为0；原始结果见 `liuda/ppu_gemm_rs_results/20261111/results.json`。初版空 owner 的 null 输出被接口错误拒绝，已修复；初始 swizzle identity 假设被 probe 否决，实际实现不用它。

未支持：Split-K/Stream-K、bias/residual、非连续 A/W、K%8!=0、FP32 partial、MXFP4、跨机、多进程 IPC 配套、graph 全流程、并发槽管理。性能、通信隐藏比例、large-M K3 端到端与真实模型误差尚未验证。

## 原生 GEMM + 标准 RS baseline（2026-11-11，待上机）

`tests/test_ppu_gemm_rs.py --bench-baseline` 独立于自定义构建，使用单进程管理多卡。每卡 `torch.mm(A, W.T, out=partial)` 将 BF16 GEMM 结果写入预分配本地 HBM，然后调用 `torch.cuda.nccl.reduce_scatter(partial, out, streams=streams)` 做标准 SUM RS。GEMM 与无 bias 的 `F.linear` 数学等价，但不是直接调用 `F.linear` 接口。不使用自写 reduce。默认仍执行原有自定义实现正确性测试；baseline 显式拒绝 torchrun、多于8卡、M不能整除P以及非法迭代数。

已查询 A02 容器：torch 2.11.0、8卡、distributed NCCL available；该单进程接口实际调用 `torch._C._nccl_reduce_scatter`，`torch.cuda.nccl.version()` 返回 `(2,27,3)`。这些仅证明接口存在，**尚未证明该接口实际运行或加载的库为 PCCL**。脚本将记录运行进程 `/proc/self/maps` 中 PCCL/NCCL/BLAS 库路径及版本；后续须结合厂商库证据确认身份，不能仅凭 available 标志命名 PCCL。

正确性先做 rank/行/列变化的精确布局测试，再验证实际 benchmark 稠密随机数据：本地 FP32 GEMM 对 BF16 GEMM，以绝对乘积和限制误差；CPU 汇总 BF16 partial，按 BF16 collective 逐步归约误差界检查 shard。它不是位相同要求，误差界和最大误差写入 JSON。

计时前完成分配、初始化、正确性、event创建和路径 warmup。每轮先同步所有设备，再在所有设备 record start，然后重复 GEMM+RS，最后全部 record end 并同步。GEMM 使用与该卡 RS 相同的显式 stream，故 end 覆盖通信完成。JSON 保留每卡原始 elapsed_ms、每轮 max elapsed、除以 iters 的 ms/iteration 与跨轮中位数。`gemm_rs` 是直接测得的串联端到端 stream 区间；`gemm_only`/`rs_only` 是独立诊断，不能相加替代端到端。单进程依次发射会包含 host dispatch 空隙，不是同时起跑多进程口径；不能据此宣称相对现有自定义 host 分阶段实现的公平加速比。

以下命令**待用户允许后执行**，目前不要上机或自动重试：

```bash
# 小规模，独立结果目录
python3 tests/test_ppu_gemm_rs.py --bench-baseline --build-dir /workspace/liuda/baseline_rs_small \
  --ranks 2 --m 64 --n 128 --k 64 --warmup 2 --iters 3 --rounds 2
# K3 o TP8（M,N,local K 默认 2048,7168,1536）
python3 tests/test_ppu_gemm_rs.py --bench-baseline --build-dir /workspace/liuda/baseline_rs_k3 \
  --ranks 8 --warmup 3 --iters 10 --rounds 3
```

结果为各目录 `baseline_results.json`，成功后原子写入。记录运行前后 ppu-smi，并标明共享环境短测：查询时8卡利用率0%，但每卡已有其他人的 scheduler，不能称为空闲独占。此次仅完成接口查询与脚本复制（远端 `/workspace/liuda/baseline_rs_20261111_1932/` 为中途版本）；两次 small benchmark SSH 均认证失败、远端命令未执行，没有启动 benchmark/编译或遗留测试进程。随后用户明确要求晚点测试，已暂停所有远端工作。只完成本地 `--help`、AST语法、默认/基线分支mock、非法参数检查，以及CPU模拟设备/collective/events的全路径JSON检查；mock不构成GPU正确性或性能证据。上机前须重新复制最终脚本。


## 融合路径计时

普通测试命令现在默认在每个形状正确性检查后计时，无需额外开关。复用最后一轮精确分数输入和既有buffer，编译、初始化、参考计算和正确性检查不计时；不是生产随机输入的配对性能比较。`--warmup` 默认5，`--iters` 默认20，`--rounds` 默认5。

融合与原生用同一套规则，分两组输出，存入results.json各形状的`timing.kernel`和`timing.e2e`：

- `kernel`（us/iter）：每个rank在第一次下发前record start，连续下发iters次、中间不做host同步，最后record stop；每轮取最慢rank，再取各轮中位数。项目为`fused_scatter`、`fused_reduce`、`native_gemm`（只有torch.mm）、`native_rs`（只有reduce_scatter）。融合kernel用库内hggc event，与kernel同在hggc stream 0；原生用torch event，记录在torch当前stream上。各行是不同kernel，不能相加，也不能和e2e比较。
- `e2e`（us/op）：host墙钟测一次完整操作，每次操作后同步全部rank。融合=scatter、全卡同步、reduce；原生=torch.mm+reduce_scatter。host下发、跨卡等待和融合版必需的中间同步都计入。
- 防误测：每个计时阶段前把recv或out填NaN，计时后逐元素精确比对，只有计时循环内真的执行了kernel才能通过；原生e2e每轮前把out填NaN，计时后检查无NaN。创建handle后检查hggc当前设备等于torch设备，scatter/reduce/timer下发前也检查，避免在错误设备上执行时，UVA仍写出正确数据而把问题掩盖。若融合kernel两项之和超过融合e2e的1.05倍，结果写warning。
- 旧口径（融合只计各卡kernel、原生计入8卡串行下发与RS跨卡等待、sum_gpu与原生整段比较）已废弃；旧口径下“融合快几十倍”的结论无效。`--bench-baseline`独立路径未改。

本次计时代码只通过本地语法和CPU 8设备mock检查（正常流程，以及“计时阶段scatter未执行”“设备不一致”两个故障场景），未编译、未上机运行。
