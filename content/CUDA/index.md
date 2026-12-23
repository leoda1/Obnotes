

# CUDA

| 目录            | 管什么                                             |
| ------------- | ----------------------------------------------- |
| kernel        | 写 kernel 过程中积累的                                 |
| PMPP          | 《Programming Massively Parallel Processors》读书笔记 |
| GPU-MODE      | GPU MODE 课程笔记（正文在 Notion）                       |
| Documentation | CUDA 官方文档：基础问题 + Driver/Runtime API 模块笔记        |

## kernel

按写 kernel 的知识链路排：先懂硬件 → 数据怎么搬 → 怎么算 → 怎么同步 → 怎么写底层指令 → 通信 → 调优 → 国产卡差异。

### 0-硬件与执行模型.md
执行模型：
4. 协作启动和同步范围相同吗？Grid 是一次启动的全部 CTA，具体等哪些 CTA 由屏障代码决定，pid 不是 CU 号。[[kernel/0-硬件与执行模型#线程层级]]
3. CTA 数够覆盖所有 CU 就满了吗？每个 CU 能分到块不代表常驻 wave 已满，也不代表通信带宽饱和。[[kernel/0-硬件与执行模型#占用率]]
2. warp 和 wave 是什么：都是协同执行指令的线程组，每个活跃 lane 可处理不同的元素。[[kernel/0-硬件与执行模型#warp 调度与分歧]]
1. Triton 怎样跨卡保持每个 program 的线程数：按目标的 warp 宽度换算，512 个线程在 warp32 上用 16 个 warp，在 wave64 上用 8 个。[[kernel/0-硬件与执行模型#线程层级]]

架构代际：
1. 各代关键能力：sm80/90/100 和国产卡的异步拷贝、Tensor Core、cluster、multimem、bf16 原子对照表。[[kernel/0-硬件与执行模型#各代关键能力]]
2. 810E 相当于哪一代：sm80 档（编译目标 ppu_10），没有 TMA / wgmma / cluster。[[kernel/0-硬件与执行模型#国产卡对标]]
3. BW1101 有多少并行资源：64 CU、wave64，每 CU 最多 40 wave；HIP 每块寄存器数与 KFD 每 CU 容量是不同口径。[[kernel/0-硬件与执行模型#国产卡对标]]

### 1-访存与SharedMemory.md
存储层级：
1. 什么是寄存器栈 spill：线程活跃变量超过 256 寄存器上限，被编译器溢写到线程私有显存（local memory），经 L1/L2 读写导致降速。[[kernel/1-访存与SharedMemory#Register Spill（栈溢出 / Local Memory）]]

Global 访存：
4. GEMM tile 怎样对接512B bulk：shared可用行优先BF16或swizzled FP32，最终lane l的第j个字承载列64*j+2*l及下一列；远端仍是普通行序，不是ICN拓扑置换。[[kernel/1-访存与SharedMemory#GEMM 输出与 bulk 载荷布局]]
3. PCCL bulk 是否只支持 int64：底层使用 uint4 与 BytePack 的 128 位载荷，FlagGems 的两个 int64 是桥接封装选择。[[kernel/1-访存与SharedMemory#向量化访存]]
2. bf16 为什么经过 int64：lo/hi 承载原始位，unpack/pack 应保持 1D 标量向量解包以避开 `tl.join` 引发的大量 smem `convert_layout`。[[kernel/1-访存与SharedMemory#向量化访存]]
1. PPU bulk 的粒度与载荷：每 warp 512B、每 lane 16B，lo/hi 各 64 位；remote store 写 peer，ldcv 读取 peer 写入的本地槽，等待同步另由 flag 完成。[[kernel/1-访存与SharedMemory#向量化访存]]

Shared Memory：
3. shared 如何创建：launch 第三个参数指定每 block 字节数，extern shared 提供入口，结构体和强转只解释布局。[[kernel/1-访存与SharedMemory#声明与分配]]
1. bank conflict 怎么来的：32 个 bank 一圈 128B，按列读 128B 宽的 tile 会 8 路冲突。[[kernel/1-访存与SharedMemory#bank 与 bank conflict]]
2. swizzle是什么：用XOR置换地址而不增加容量；FP32的Swizzle<3,2,3>在8×32 atom内将16B组号与行号异或，写读共用layout，效果取决于线程访问模式。[[kernel/1-访存与SharedMemory#padding 与 swizzle]]

### 2-异步拷贝与TMA.md
cp.async：
1. sm80 的异步拷贝：每线程搬 4/8/16B，commit/wait 同步，810E 上能用的就是它。[[kernel/2-异步拷贝与TMA#cp.async]]
2. Triton 的 `num_stages` 在干嘛：在 smem 开 `S-1` 个环形槽，提前发 `cp.async` 让搬数和 `tl.dot` 重叠；缩 `BK` 配更深 `S` 常能同时压低寄存器 spill 并藏住延迟。[[kernel/2-异步拷贝与TMA#Triton 的软件流水线 num_stages]]
3. 跨输出 tile 预取如何共用 shared：前 S−1 个 stage 留给下一 tile，epilogue 分块复用最后 stage；shared 复用与远端完成是两种条件。[[kernel/2-异步拷贝与TMA#跨输出 tile 的预取与 shared 复用]]

TMA：
1. 810E 支持 TMA 吗：大概率不支持，TMA 是 sm90 才有。[[kernel/2-异步拷贝与TMA#TMA]]
2. bulk.tensor 是什么：描述符 + 坐标一条指令搬一个多维 tile，硬件管 stride / 越界 / swizzle。[[kernel/2-异步拷贝与TMA#张量拷贝 cp.async.bulk.tensor]]

mbarrier：
1. TMA 搬完怎么通知：mbarrier 按字节计数，到齐才放行。[[kernel/2-异步拷贝与TMA#字节计数与完成通知]]

### 3-TensorCore与MMA.md
数据布局：
1. accumulator 槽位怎样对应矩阵坐标：对 identity tensor 应用相同 MMA partition，coords(i) 就是 acc(i) 的 tile 内坐标；它是虚拟坐标视图，不是单位矩阵。[[kernel/3-TensorCore与MMA#片段布局]]

### 4-同步原子与内存模型.md
线程同步：
- CTA 数等于 CU 数能否替代协作启动：普通启动不保证整组同时驻留，原子屏障也不能让未调度的 CTA 开始执行。[[kernel/4-同步原子与内存模型#跨 block 与跨卡同步]]
- NCCL UC 信号发布：graph 可使用常量 write；远端 write 替代 memcpy 仍需满足映射和可见性约束。[[kernel/4-同步原子与内存模型#跨 block 与跨卡同步]]
1. signal 地址和值的位宽：FlagGems 用 int64 保存 flag 地址，每个 pid 的进度 flag 是 int32，占 4B。[[kernel/4-同步原子与内存模型#跨 block 与跨卡同步]]
2. 同卡多 CTA 屏障为何不用逐槽轮询：810E 上每次 `acquire` 原子都触发 `vmem.wbinv` 刷缓存，改单计数器 `atomic_add` 到达屏障可省 N 倍缓存失效。[[kernel/4-同步原子与内存模型#跨 block 与跨卡同步]]

原子操作：
1. 有没有 store 时顺便 add 的指令：用 `red`，L2 原子单元执行、不返回旧值，比 `atom` 便宜。[[kernel/4-同步原子与内存模型#atom 与 red]]
2. red 支持哪些类型：sm80 支持 u32/u64/f32/f16x2，bf16 和向量版要 sm90。[[kernel/4-同步原子与内存模型#各类型支持]]

内存模型：
1. relaxed / release / acquire 区别：relaxed 只保原子不保顺序，发信号用 release、读端用 acquire。[[kernel/4-同步原子与内存模型#语义 sem]]
2. fence 挪到 kernel 末尾会读错 shared 吗：不会；store 发出时已取走寄存器载荷，shared 复用靠 `__syncthreads`，fence 只管远端可见。[[kernel/4-同步原子与内存模型#fence]]
3. PPU 的 bulk store 是同步还是异步：发出不等完成，vstcnt 计数器记录未完成写；fence 和编译器在 `__syncthreads` 前插入的 `s.wait` 都会等它清零。[[kernel/4-同步原子与内存模型#PPU 的访存计数器与等待]]

### 5-PTX与内联汇编.md
PTX 基础：（暂无）

内联汇编：
1. 为什么要加 asm volatile：volatile 防删防合并，"memory" 防普通读写被重排，都只管编译器，硬件顺序靠 .release / fence。[[kernel/5-PTX与内联汇编#volatile 与 memory clobber]]

### 6-通信Kernel.md
P2P 与互联：
1. 同一行 Triton store 怎样写到邻卡：IPC 或 TLE 提供对端显存映射，当前编译后端生成设备写指令。[[kernel/6-通信Kernel#P2P 与互联]]
- Channel 多能否覆盖全互联？固定环序只增加同一后继的并行流，改变后继才能分散目的卡；逻辑边不等于物理链路。[[kernel/6-通信Kernel#P2P 与互联]]

通信协议：
1. KV迁移的batch是什么粒度：MHA slice按层分别提交K/V，列表项为单token的head切片，relay slot另行打包。[[kernel/6-通信Kernel#KV 缓存分片与批量传输]]
2. LayerSplit怎样改变PD发送：由全层部分token改成owner层的全部待迁移tokens，相同decode布局下总payload不自动减少；还需映射层地址并等齐owner，DSA latent不能按Q heads简单切份。[[kernel/6-通信Kernel#KV 缓存分片与批量传输]]
3. LayerSplit与PP怎样区分：只切缓存归属，CP各rank仍逐层计算本地query；主KV广播与每层indexer重叠，隐藏延迟不减少通信字节。[[kernel/6-通信Kernel#KV 缓存分片与批量传输]]
4. indexer是否生成主KV：输出的是top-k位置，索引key缓存与MLA主latent缓存独立；PD需两类状态，MLA各decode TP rank通常复制共享latent。[[kernel/6-通信Kernel#KV 缓存分片与批量传输]]
5. CP只算部分token为何有完整缓存：每层all-gather后写入kv_buffer[layer_id-start_layer]，池按完整PP层范围逐层分配，CP不减少层数，因此形成全层副本。[[kernel/6-通信Kernel#KV 缓存分片与批量传输]]
6. 发送侧PXN怎样影响通信：同一进程可持有proxy GPU显存与出口NIC的PD/QP，CPU post后由NIC读显存，无需该GPU业务rank；打包不等于合并WR。[[kernel/6-通信Kernel#发送侧同轨中转]]
7. 多sender共用NIC怎样背压：进程私有池隔离地址，QP/CQ深度与RDMA完成限制slot复用；无跨进程带宽配额，固定池也不限制软件待发队列。[[kernel/6-通信Kernel#发送侧同轨中转]]
8. 经典NCCL PXN由谁发送：选中间GPU的proxyRank，由该代理提交网络发送，跨进程用IPC；不规定其他PXN实现必须照此布局。[[kernel/6-通信Kernel#发送侧同轨中转]]

9. UDS传fd是否等于取消/dev/shm：SCM_RIGHTS只传引用，cuMemHost与POSIX文件是可选分配后端，控制区与cudaMalloc的GPU arena也独立。[[kernel/6-通信Kernel#共享控制区与 UDS]]
10. CUDA Graph 重放怎样处理动态 NVMe miss：Graph 固定节点和描述符指针，planner 更新设备端 `items/count`，count 必须不超过数组 capacity；超深批次由 finish 分波处理。[[kernel/6-通信Kernel#CUDA Graph 与设备端动态请求]]
11. MFlashKV issue 网格如何对应 KV 数量：每个 IoBatch 一个 CTA/warp，warp lanes 遍历 batch 的多条请求；128 个 KV block 放在一个 batch 不会启动 128 个 CTA。[[kernel/6-通信Kernel#GPU 发起的远端 NVMe 读]]
12. MFlashKV staging 是否是 NVMe 自带内存：不是，target 每 QID 分配 DRAM 或导入 HBM DMA-BUF，并分别提供 SSD DMA 地址与 NIC addr/rkey。[[kernel/6-通信Kernel#GPU 发起的远端 NVMe 读]]
13. MFlashKV finish 如何取回 payload：本地 NIC QP 发 RDMA Read，源为远端 staging addr/rkey，目的为请求中的 HBM 地址/lkey；无远端 RDMA RQ。[[kernel/6-通信Kernel#GPU 发起的远端 NVMe 读]]

集合通信 kernel 结构：
- 一个融合算子一定只能发射一个 kernel 吗？公共入口固定张量与流契约；各后端可分别用单核或同流多阶段，窗口寻址与 bulk 指令也应分开。[[kernel/6-通信Kernel#融合算子的运行时边界]]
- 减少 channel 会合并通信块吗？HCU mHC 的 split-K 路径按 channel 选环、按 pid 通知，单环下调小 channel 不改变每跳分块。[[kernel/6-通信Kernel#Ring channel 与 program 分工]]
- mHC 后能否把 AG 推到投影之后？四路状态留在本地，按下游实际读取的张量和精度比较每行字节数；Indexer 的 FP32 分支可能让通信翻倍。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- Ring 改成 push 型 two-shot 要重新切行吗？owner 与 pid 的整行分工可复用，各源直发 owner 后要分别确认到齐，Norm 后再分发。[[kernel/6-通信Kernel#Ring channel 与 program 分工]]
10. TP8 的 ring 通信量怎样算？RS 和 AG 各发 7 个行块，每卡合计发送完整张量的 14/8，与同精度 ring AR 相同。两阶段之间每卡只算 1/8 的 token 行。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- ring 每卡要留多少显存？按跳分槽时纯 AG 每套 W−1 块，RS+AG 每套 2(W−1) 块，奇偶双缓冲再乘 2；TP8、8192 行、4096 列 BF16 的 RS+AG 数据槽共 224 MiB。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- 1024 行如何映射到 slot？64 个通道各占每个 chunk 的 16 行，条带为 128 KiB。TP8 每卡每通道 RS 和 AG 各发 7 块。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- 集合通信是否等全员到齐才首发？IPC ring 首跳可直接写；完整 RS、AG 交替且分区时，跨阶段依赖可保护同名槽跨轮复用（推断）。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
8. 每个 pid 单独拼 GEMM tile 有什么代价：尾块随 pid 重复补齐，矩阵有效行占比取决于每个 pid 的行数。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- BW1101 的 mHC 单分片要算完整 K 吗？S8 每块做 64 行的 2048 列，S1 每块做 16 行的全部 16384 列；K 循环变 8 倍，块内乘加数只变 2 倍。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
9. mHC 的 8 行归属怎样配合 128 行 GEMM？16 个 block 共享行组，各在自己的 K 段做 16 轮 BK=64 的点积，最后各自归约 8 行。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
11. 重 MMA split-K 与通信合入单 kernel 有什么副作用与优化点？整 kernel 按峰值寄存器降并发，且大 BK 易引发栈 spill；缩 BK 增流水深度可大幅压 spill，双速环按 2:2:1:1 交错已自然等时无需硬分组。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
7. GEMM 直接发送省在哪里：epilogue 值直接写 owner 独立槽，省发送端中间写回与重读；后置 reduce 仍能保留该收益，需计入布局、同步和拓扑成本。[[kernel/6-通信Kernel#GEMM epilogue 直接发送部分和]]
6. IPC buffer 是否需要预拷贝输入：该 ring 融合 kernel 直接读 x 并写后继接收槽，无需 launch 前 staging。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
5. Ring channel 怎样分工？`ppu810e_rings` 生成带权顺序表，program 按 `pid%nchan` 选路。小批次只给前几个 channel 分到数据，有效路径数取决于表头的顺序。[[kernel/6-通信Kernel#Ring channel 与 program 分工]]
6. ring kernel 为何不能直接 CUDA Graph replay：捕获会固定 flag base/parity，需图内推进 device epoch，并隔离并发 buffer。[[kernel/6-通信Kernel#CUDA Graph 下的通信状态]]
- MoE 的 FP8 AG 和激活量化各供哪个 GEMM 使用？前者给共享与路由专家的第一层投影，各专家再量化自己的 SwiGLU 输出交给 down 投影。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- qkv_a 前的 per-token FP8 量化能否并进 RS？owner 有完整行即可求 amax，qkv_a 须接受 FP8 和行 scale；带 indexer 时还要给本地 160 列投影保留 BF16 行。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- TP 用 RS+AG 做 token 分片时，为何不把全部不跨 token 的 Indexer 算子都留在 AG 前？逐 query 独立的 `wq_b`/`topK` 前移虽能消 8 卡重复算，但会新增比 `q_c` 更肥的 `q_idx` 或二次 `topk_indices` 通信，仅 `k_idx` 前处理和完整 CP 模式不增通信。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
- mHC 拆开后还能用 Split-K 吗？BW1101 TP8 实测 AITER 的 16 个 K 分片独立写投影和平方和，后一个核按行归约，三段均为普通启动。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
1. RS 后哪些计算可以按 token 分工：完整行 norm 和复制权重投影可本地执行，逐行操作可移到 AG 前；前提是参数与行内依赖齐备，不能跨过尚未完成的求和。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
2. TP 的 AR 与层边界怎样对应：o_proj 后归约进入 MoE 前 norm，MoE 后归约进入下一层 norm；两处通信边界可以对应三个融合kernel。[[kernel/6-通信Kernel#RS 与逐行算子融合]]
3. 融合收益怎样估？按实际 forward 的新 token 数对照全量、分片、纯通信和完整融合路径，再按调用频数加权估算服务收益。[[kernel/6-通信Kernel#融合收益预算]]
4. 少 head 为什么补齐：是具体 kernel 的形状约定，不是模型必需；去掉外部 padding 不会自动缩小内部 MMA tile。[[kernel/6-通信Kernel#TP 层边界与 trace 对照]]

### 7-性能分析与调优.md
分析工具：
4. 机器码相同为何还要看发射方式：BW1101 上协作标记未执行，前序量化已变慢；分清主机提交与设备执行，不能按同时驻留争抢寄存器解释。[[kernel/7-性能分析与调优#Stream 顺序与张量依赖]]
3. 单次 Event 为什么比 profiler 的 kernel 长：空队列可能等主机提交，还可能额外执行填零；按相同 rank 和样本口径区分单次、连续均摊与设备时长。[[kernel/7-性能分析与调优#Event 窗口与设备执行时间]]
2. 同流串行是否等于依赖链：stream 强制执行顺序，张量依赖需查输入输出，转发和 graph 不证明并发或融合。[[kernel/7-性能分析与调优#Stream 顺序与张量依赖]]
1. Warp 分工如何观察：NCU 提供统计证据，设备端时间戳按角色与任务还原流水关系。[[kernel/7-性能分析与调优#Warp 分工与设备端时间线]]

瓶颈判断：
1. 异步等待如何解释：issue warp 等待不等于硬件空闲，结合吞吐及生产消费等待判断。[[kernel/7-性能分析与调优#异步流水线的等待与隐藏]]
2. 普通向量访存与 bulk 的性能怎样归因：同源码厂商 Triton 和 FlagTree 的 8K 融合仅差 0.21%，普通访存的高 spill 两边均有，bulk 实现差异需与编译器分开比较。[[kernel/7-性能分析与调优#通信指令与寄存器溢出]]

常用优化：
1. EP 融合是否值得：用隐藏通信及边界节省，抵扣 GEMM 降速和协议成本，并区分 EP 本身与融合的收益。[[kernel/7-性能分析与调优#EP 通信与计算融合的收益预算]]

### 8-国产卡适配.md
PPU：
1. 810E 能力验证清单：哪些指令已确认、哪些只是推断。[[kernel/8-国产卡适配#能力验证清单]]
2. Triton 接入 PPU 设备函数：`@core.extern` 提供入口，`extern_elementwise` 描述符号和类型，`extern_libs` 提供 bitcode 实现。[[kernel/8-国产卡适配#编译]]

3. PPU 跨卡寻址与 512B bulk 写怎样衔接：FlagTree 0.7.0+ppu 已验证通过 extern bitcode 调用 remote bulk，普通的 FlagCX copy 不提供该契约。[[kernel/8-国产卡适配#编译]]

DCU：
2. BW1101 的 FP32 点积和流水级数受什么限制：交付版 HCU Triton 只接受 `ieee`，K 循环可独立指定 `num_stages`，不等于整个 kernel 的默认值。[[kernel/8-国产卡适配#DCU]]
1. 海光上关掉 `AMDGCN_USE_BUFFER_OPS` 有什么用：禁用 AMD buffer 指令改写，避开 FlagTree 的 HSACO 编译报错，且让 8×BW1101 的 `rs+norm+ag` 快约 20%（1682 us → 1392 us）；仅对 AMD/海光后端生效。[[kernel/8-国产卡适配#编译]]

昇腾 / MUSA：（暂无）

## PMPP

### Chapter1-3 Basic.md
入门三章：引言、GPU 计算历史、CUDA 简介。
1. 第 3 章：数据并行、程序结构、矩阵乘例子、显存分配与拷贝、kernel 与线程组织。[[PMPP/Chapter1-3 Basic#chapter 3. CUDA简介]]

### Chapter 7 Floating Point Considerations.md
浮点：格式、可表示的数、特殊位模式与精度、舍入误差、算法上怎么减小误差（目前只有提纲）。[[PMPP/Chapter 7 Floating Point Considerations]]

## GPU-MODE

### lecture notes.md
只放了 Notion 链接，正文在 Notion。[[GPU-MODE/lecture notes]]

## Documentation

### 0 basic
1. 必要.md：为什么 `CUDA_DEVICE_MAX_CONNECTIONS=1` 时 MoE 的 a2a 和 attn/mlp 会串行（问题已记，答案待补）。[[Documentation/0 basic/1. 必要#A. 单多硬件队列下多stream的调用限制]]

### 6 Modules
1. 6.1 Device Management：CUDA IPC 三件套 `cudaIpcGet/Open/CloseMemHandle`，跨进程共享显存。[[Documentation/6 Modules/6.1 Device Management]]
2. 6.4 Stream Management：`cudaThreadExchangeStreamCaptureMode`，切换 stream capture 模式，避免捕获期间调不安全的 API。[[Documentation/6 Modules/6.4 Stream Management]]
3. 6.14 VMM：虚拟内存管理全流程，预留地址 → 创建物理内存 → 映射 → 设权限 → 释放，可选导出句柄跨进程共享。[[Documentation/6 Modules/6.14 Virtual Memory Management(VMM)]]
4. 6.16 Multicast：Hopper 的 NVLink SHARP 组播内存，建组播对象、加设备、绑内存，再用 VMM 映射成 VA。[[Documentation/6 Modules/6.16. Multicast Object Management(组播对象管理)]]
