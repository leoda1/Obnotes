> 管什么：卡与卡之间怎么直接读写、通信协议怎么设计、集合通信 kernel 怎么写。

## P2P 与互联

Channel 数决定有多少条并行数据流，环序决定每张卡写给谁。TP8 同向同序环即使开 64 个 channel，每卡仍只写一个后继、收一个前驱；7 跳变的是分块，不是邻居。若每对卡有独立全双工直连且按目的直送，单环只覆盖 8/56 个有向数据方向。这个比例是方向覆盖率，不是实测带宽利用率。反向环能增加反方向，循环平移同一环序不能。交换式互联中，一个 peer 的流量也可能分布在多条物理链路上。

同节点 peer store 需要一块本卡 GPU 可写的对端显存。IPC 路径交换 handle，各进程打开 handle，得到在自己地址空间有效的 peer 指针。TLE 路径通过注册的 window 和目标 rank 取指针。`tl.store(ptr, value, mask)` 由当前编译后端翻译为设备写指令，落在哪张卡由 `ptr` 的映射决定。ring 接收方还需等发送方发布完成信号，才能读取对应槽位。

## 通信协议

### KV 缓存分片与批量传输

KV 迁移要分开看 token、head、layer 三个维度。attention TP 按 head 分，CP 按 query token 分；CP 的计算分工不必等于持久缓存布局，也不必等于跨机发送分工。某些 CP 实现 allgather KV 后在每卡保存全序列，再人为分配发送页以分摊 NIC 压力。

SGLang本地DSA/MLA的forward_mla在每层调用rebuild_cp_kv_cache，对本地latent执行cp_all_gather_rerange_output，恢复全局token顺序后交给backend写入本rank缓存池；indexer也先汇集index key，再量化写入自己的索引缓存。无prefix、单4096-token chunk、CP4时，每rank只投影本地约1024个token，却能在该层汇集后保存4096个token的缓存；逐层执行并保留，最终每rank有全部层缓存。不是所有层结束后才统一汇集。存在prefix或多chunk时，汇集的是当前计算部分，历史缓存来自先前保留或加载。

持久化的源码证据需同时看分配和写入：model_runner_kv_cache_mixin以num_effective_layers创建NSA池，NSATokenToKVPool继承MLATokenToKVPool；后者kv_buffer为每层独立分配[size+page_size,1,kv_cache_dim]。backend将汇集后的KV按out_cache_loc写进kv_buffer[layer_id-start_layer]，下一层切换列表项而不复用上一层buffer。PP1时该层范围覆盖全模型，CP不把layer_num除以CP；size是整个池的token槽容量，不是某个请求的长度。这里只说明普通GPU缓存路径，HiSparse等分层存储需按其实现另看。

Transformer 是整体网络结构，attention 是每层子模块，sparse attention 只访问所选历史位置。MLA（Multi-head Latent Attention）用共享低维latent表示多头K/V，并保留位置相关分量；实现可用吸收权重的方式在压缩空间计算，不必完整展开所有head。MLA解决缓存表示大小，稀疏attention解决每个query访问哪些位置，两者可结合。

DSA indexer 用当前query的索引表示与历史index key缓存打分，输出top-k历史位置。indexer cache保存历史token的索引key及量化scale，主KV保存attention使用的latent与位置分量，两者来自各自投影，不是小缓存经indexer加工成主KV。PD需传历史主KV和indexer状态；新query会重新选位置，不能只传prefill最后一次top-k所指的KV。部分实现可复用相邻层top-k，但这不改变两类缓存的区别。

SGLang Mooncake 的 MHA/GQA 异构 TP slice 路径中，一次函数调用对应一个请求 chunk、一个源 rank、一个目标 rank。每层 K 和 V 各调用一次 batch；batch 内每项是一个 token 的目标 heads 连续字节，条目数为本 rank 页数乘 page_size。地址列表是 scatter/gather 描述，并未先把数据打包为一个连续 GPU buffer。同步只表示该 batch 等待完成，不表示不同层、不同进程串行。

以标准 Qwen3-30B-A3B 的48层、4个KV heads、head_dim128、BF16为例，prefill TP4/CP4 的 attention TP 为1，decode TP4 每卡持1个KV head。每项发送256B，每个源到目标每chunk调用96次batch；源token步长1024B，目标步长256B，因此源相邻token的所选head并不连续。

单请求4096-token chunk的Qwen CP计算将序列分为8个512-token段，rank r取第r和第7-r段以均衡因果attention负载；这叫zigzag。KV汇集保存后，传输代码另按连续页范围分为4份，每rank发送1024tokens。某层K到某个decode rank的一次batch有1024条256B描述，总payload256KiB；即使目标连续，也不能称为一次连续256KiB源拷贝。

relay slot 大小属于传输协议的打包容量，不等于模型 token、page 或 Python batch 大小。多个256B条目可以放入512KiB piece，但仍受相同目标、lane和描述符条目数等约束；不能仅凭slot大小推断一次RDMA请求或一次batch大小。

LayerSplit 将完整序列的不同层交给不同 CP owner 持久化。按此布局迁移时，每个owner负责自己层的待迁移全部tokens；若再按CP rank筛成四分之一tokens，就会漏发。owner广播供其他CP rank临时计算，不意味着其他rank长期拥有可供异步RDMA读取的稳定副本。

在相同待迁移token集合、精度和decode布局下，旧的全CP发送分工为每rank的全部层乘部分tokens，按层owner发送则为部分层乘全部待迁移tokens；均匀分层时每rank有效payload可保持相同，PD总payload也不因prefill缓存去重而自动减少。decode若保持原布局，不必引入LayerSplit；各owner可直接写入decode各全局层的目标页，无需先在prefill汇集。每层消息变大、层数减少是否改变batch次数，取决于原来逐层还是全层合批，不能推断RDMA WR必然减少。

owner发送需将本地层槽映射到decode全局层指针，主KV和indexer状态都按实际归属处理。decode在所有必需owner的数据完成后才能将整个请求标为就绪；临时广播buffer若用作发送源，必须保留到异步传输完成，不能计算结束就复用。

LayerSplit 的层归属是缓存存储分工，不是 PP 的层计算分工。CP rank 仍为自己负责的 query tokens 逐层执行 indexer 和 sparse attention；PP 则由不同 stage 执行不同层并传递 hidden states。indexer 属于每层 attention 的前置计算，不是在所有层结束后执行一次。

[Z.ai 原文](https://z.ai/blog/scaling-pain)图4(b)中，当前层 owner 先广播 indexer cache；各 rank 等其就绪后执行本地 indexer，同时另一 stream 广播该层主 KV；sparse attention 必须等待 indexer 结果和主 KV 均就绪。非 owner 只需当前计算所用的临时缓存，才能避免重新保存所有层的副本；具体缓冲区数量与回收策略未在文章中公开。

忽略资源争用和额外整理成本，设小缓存广播耗时为 B_i、主 KV 广播为 B_k、indexer 计算为 I，新增可见延迟约为 B_i + max(0, B_k - I)。文章称 indexer cache 约为主 KV 的1/8，指大小比例；只有主 KV 广播充分被 indexer 计算覆盖时，可见新增延迟才主要剩小缓存广播，实际通信字节仍包含主 KV。

DSA/MLA压缩KV与Q heads是不同布局。decode TP按Q heads分工时，各rank通常仍需要完整压缩latent和indexer缓存，不能把latent简单切成head数对应的四份。LayerSplit下的PD适配还须统一主KV、indexer+scale的层映射、源buffer存活时间及完成通知；文章只公开存储原理时，具体batch策略属于设计推断，未实测。

旧CP可只让CP0发送全层全token，也可让所有CP按token分摊；这是两种发送模式。LayerSplit owner直接发送时，每个owner向需要这些层的各decode rank发送owned_layers乘全部待迁移tokens。普通MHA/GQA按目标KV head切片，MLA的共享latent通常在各decode TP rank复制，后者不能写成每个decode head都单独发送一份。SGLang的attention TP大小为总TP除以attention DP再除以CP，只有相应比值为1时才是attention TP1。

### GPU 发起的远端 NVMe 读

MFlashKV 的 CUDA `issue` 网格按 `IoBatch` 描述符数量启动，每个 CTA/warp 处理一个 link 的 batch；不是每个 KV block 启一个 CTA。warp lanes stride 遍历 batch 内的多条请求并构造 NVMe 命令，因此 128 个 block 在一个 batch 中仍只占一个 CTA，128 个 batch 才会启动 128 个 CTA。

存储端 payload staging 不是 NVMe SSD 自带 DRAM，而由 target 为每个 QID 配置。DRAM 模式下，target 用 coherent DMA 内存存 SQ/CQ 和 payload；payload 大小为 `queue_depth × 4 KiB`（QD256 为 1 MiB，QD2048 为 8 MiB）。HBM 模式则导入一块 GPU DMA-BUF；其数据区按 ABI 最大深度固定为 2048×4 KiB=8 MiB，另有 SQ/CQ。target 将同一 staging 分别映射成 SSD 可用的 DMA 地址（NVMe PRP1）和 NIC 注册的 RDMA 区域（addr/rkey），两种地址域不能混用。

GPU `issue` 将 NVMe 命令 RDMA Write 到目标 SQ，并 fenced 写 SQ doorbell；命令 PRP1 指向目标 staging，SSD 直接 DMA 到/从该 staging。读取完成后，`finish` 使用发起端本地 NIC QP 的 Send Queue 提交 RDMA Read（没有远端 RDMA Read Queue）：远端源为 staging 的 addr/rkey，本地目的为每条 `IoRequest.address` 与 lkey。它还取目标 NVMe CQ、校验完成项并更新 CQ doorbell。目标的 staging rkey 随 endpoint 一起交换，无需每个 block 单独取；SQ、CQ、data 和 doorbell 各自具有注册区域及 rkey。

`finish` 默认把读取目标 NVMe CQ 和拉取 staging 页排进同一条 RNIC 工作链。RNIC 完成只说明网络操作完成，消费 KV 还须验证对应的 NVMe 完成项。CUDA Graph 捕获 issue 和 finish 两个 kernel；每轮的页号、目的显存地址及实际条目数从设备内存读取。调用方保持描述符地址和注册有效，并在同一批从提交到完成期间独占 link。

### CUDA Graph 与设备端动态请求

CUDA Graph 固定已捕获的操作节点、依赖关系、kernel launch 配置及指针参数；它不会冻结这些指针指向的显存内容。若 kernel 每次 replay 都从同一地址读取描述符和设备端 count，planner 可先更新该显存，再让 Graph 读取新请求。`items` 是请求数组，`count` 是本轮有效项数，`capacity` 是该数组及平行结果数组实际分配的最大项数；必须满足 `count <= capacity`。超出 capacity 会越界读取或写结果，因此实现拒绝此批，而不是把 capacity 当作可动态扩容的队列深度。超过 NVMe 每波可提交深度但未超过 capacity 时，finish 可分多波完成。描述符地址、注册和源/目的缓冲区需在 submit 到 finish 期间保持有效，执行期间独占对应 link。

### 发送侧同轨中转

发送侧 PXN 把源 GPU 数据经本机 P2P 搬到出口 NIC 亲和的 proxy GPU，再做跨机 RDMA WRITE。它避开跨轨链路，但同一目标 NIC 的带宽上限不变，多个源仍共享目标入口。

进程内 proxy 由发送进程在其他可见 GPU 分配 staging，复用本进程 RDMA worker；跨进程 relay 经 CUDA IPC 写其他进程 arena，以 descriptor、doorbell 和 completion 交接。前者减少进程间协议，后者让 GPU owner 集中提供出口，但增加 peer 生命周期及恢复状态。

GPU/NIC亲和性是硬件路径关系，不把资源独占给某个业务rank。进程P0可在GPU1创建自己的CUDA分配，并打开NIC1创建自己的PD/QP；将该显存注册到该PD取得lkey，CPU线程post包含显存地址与lkey的WR后，由NIC1硬件DMA读取GPU1。GPU1上的业务进程P1无需参与，也不拥有P0的QP；cudaSetDevice只切换当前CPU线程使用的CUDA设备，不切换进程。多个进程可各持有NIC1的独立QP，但仍共享NIC1物理带宽。

多 slot 可使 P2P 与 RDMA 重叠，稳态吞吐受 P2P、NIC、共享 HBM/PCIe 与软件供给中最慢者限制。连续源地址可合并 copy range，目的地址离散时仍需独立 WR。跨 slot 批量 copy 摊薄提交开销，但共享批尾 event 会延后先完成 slot 的 RDMA。

显存按所有进程累计：每进程每 NIC 的 slot大小×slot数×worker数，不能忽略其他进程在同一GPU的重复池。context、MR、QP也随资源所有者扩展。

多sender共用proxy GPU时，进程私有池天然隔开写地址，不需要跨进程共享ring指针。PR4898默认每进程每NIC为2worker×16slot×1MiB=32MiB；7个外来sender为224MiB，连本地进程池共256MiB。池还按worker独立分区，固定target/peer NIC/source GPU哈希到单worker时，该流通常只有16MiB有效slot容量。满后请求在slot的cascade链排队，关联RDMA全部完成才允许下一项覆盖；GPU/NIC仍由各进程竞争，无跨进程统一公平调度。

NIC拥塞时的背压链是QP/CQ可用深度减少→软件发送slice积压→已用staging slot无法回收→后续copy worker在cascade等待。MR/PD隔离地址权限，QP/CQ深度限制本进程在途工作，都不保证多进程带宽公平。持续输入超过出口服务能力时软件待发请求仍可增长，固定staging容量不等于端到端准入上限。统一relay可轮转sender并设本relay总在途上限；按piece轮转不保证按字节或WR公平，也不能管理绕过relay的其他流量。

cudaDeviceCanAccessPeer 只证明 P2P 可访问，不证明 NVLink；PCIe P2P 也可能通过。同名 NIC、同号 CUDA ordinal 不证明同一 fabric rail，CUDA_VISIBLE_DEVICES 会重新编号。

copy 失败不能仍标记已就绪；event query 必须区分 NotReady 与真正错误。event 复用需约束并发和引用存活，slot 需等全部关联 RDMA 完成才覆盖。未发布队列的 credit timeout 不覆盖 relay 消失后的已发布任务。

源码例为 Mooncake PR4898 的68d6a5e与Starbridge19e0f6f：前者进程内按worker持有slot/stream并合并源range，后者跨进程IPC、逐piece CUDA提交。性能优劣未同条件实测。

NVIDIA官方NCCL v2.12.12-1的经典PXN会选择proxyRank（src/transport/net.cc:173），连接该rank代理（:177），跨进程时以CUDA IPC映射proxy buffer（:285/291），由sendProxyProgress调用ncclNetIsend（:852）。一rank一进程时，资源归属更接近中间rank代发；一进程多rank时代理也可同进程。PXN并不规定所有实现必须采用同一进程布局，接近NCCL架构也不代表获得其共享连接、聚合、同步或成熟度。

### 共享控制区与 UDS

UDS 的 SCM_RIGHTS 在进程间传递 fd 引用，不把共享区域内容复制进 socket。cuMemCreate 创建的 host NUMA pinned 分配可导出为 POSIX fd，接收侧经 cuMemImportFromShareableHandle、地址预留、cuMemMap 和访问权限设置映射同一分配；POSIX fd 句柄类型不等于 /dev/shm 文件。UDS、内存分配来源、映射方式是三个不同层次。

Starbridge 当前连接控制区与 GPU staging arena 独立：前者按 sender-relay 连接创建，优先 cuMemHost，也保留 POSIX 文件分配与 mmap 回退；后者由 cudaMalloc 创建并经 cudaIpcGetMemHandle/cudaIpcOpenMemHandle 共享。切换控制区 fd 交换方式不意味着 staging arena 同时切换为 cuMemCreate。

cuMemHost 导入失败也可重新握手请求 POSIX 控制区。实际后端需看连接的 control=cuMemHost/posix_fd；本地 arena 就绪不代表某条连接已完成共享控制区导入或 GPU arena IPC 导入。

## 多播与规约

## 集合通信 kernel 结构

### 融合算子的运行时边界

公共入口对应一个稳定的张量契约，而不是一次 GPU launch。同一个融合算子可以在一个后端用单核，在另一个后端用同流的 RS、独立 GEMM、AG 三段；调用方只需知道行归属、输出形状、原地更新项和流顺序。信号、自旋、打包和中间投影留在内部。

设备窗口和访存指令是不同层。窗口管理 peer 地址映射和资源生命周期；bulk store 把载荷写到已得到的 peer 地址，不创建窗口，也不发布完成信号。Triton 换 extern bitcode 时还要匹配符号、类型、地址空间和 lane 布局。迁移完成前，不能用普通 GPU 分配替换要求 uncached/fine-grained 的 IPC 区，也不能用进程级默认组替换算子实际使用的 TP 子组。

### Ring channel 与 program 分工

拓扑来源：`tests/test_rs_norm_ag.py:409` 根据 `CUDA_VISIBLE_DEVICES` 的物理卡顺序调用 `ppu810e_rings(phys[:W])`，再以 `rings=rings` 传给算子。helper 遍历 `PPU810E_RINGS`，筛选参与卡，优先保留所有跳都属于 ICN 邻接的路径，并把物理卡号转换成 group rank；没有合适路径则返回 fallback。构造函数把 rings 传到 `_setup`，后者按 channel 循环展开为 GPU int32 张量 `self.order`，形状为 `[nchannels,W]`。

FlagGems `rs_norm_ag.py` 的 `nchan` 是本次调用使用的逻辑 ring channel 数。初始化用 `order[c] = rings[c % len(rings)]` 给 channel 分配 rank 顺序，多个 channel 可以重复同一条 ring；默认 rings 只有顺序环，需显式传入拓扑 rings 才会使用对应路径。channel 数不等于物理链路数。

`chunk=ceil(T/W)`，`nchan=min(self.nchannels,chunk)`（至少为 1），`grid=nchan*per_chan`。program `pid` 选 `c=pid%nchan`，沿 `order[c]` 通信；在当前 chunk 内负责 `pid,pid+grid,...` 行。一条 channel 可以由多个 program 执行，各 program 有自己的 pid flag，channel 不等于 program 或 warp。grid 被限制到不超过 SM 数，以支持各 rank 相同 pid 的 program 配对等待。

mHC 融合环按 BM 行分配收发工作。TP8、BM=8 时，T=256 对应每卡 32 行，每一跳只有前 4 个 program 搬有效数据。若 6 个环表项按 A,A,B,B,C,D 排列，则前 4 个 channel 只覆盖 2 种有向路径。T=512 时已有 8 个 channel 搬数据，覆盖全部 4 种。启动日志里的表项数、每跳有载荷的路径数和实测链路带宽是三个不同指标。

HCU mHC 的 `SPLITS>1` 路径先算 `grid=groups×SPLITS`，再取 `nchan=min(grid,nchannels)`。`pid%nchan` 只选环，`pid` 按 `grid` 为步长领取 BM 行块。每跳同一 pid 写完自己所有行块才发一次 flag，多个 pid 共用一个 channel 也不会合并通知。只有一条环时，调小 `nchannels` 不改变路由、分块或同步次数。

例：TP8、T=8192、H=4096、BF16，每跳每卡传 1024 行，共 8 MiB。BM=8、grid=128 时每个 pid 写 64 KiB 后通知；同样 BM、grid=64 时每个 pid 写两段相隔 512 行的 64 KiB 后通知一次。每次通知覆盖的总字节数不等于连续写入长度，更不等于物理链路的包长。

按 token 切 owner 的 RS + RMSNorm + AG 可以复用同一套行分工来做 push 型 two-shot。每个源把某行的 partial 直接写到该行 owner 的独立源槽；owner 的对应 pid 等齐各源，加入本卡 partial 与 residual，对整行做 RMSNorm，再把结果发给所有其他 rank。行内保留完整 H，通信目的地由 owner 和接收方决定。每个阶段只有一层跨 rank 数据依赖，普通 peer store 仍需分别寻址各目的地。

环上每个 pid 的 flag 只有一个前驱写，多源直发要能分辨每个源是否到齐，例如 RS 和 AG 分开使用 `[src, pid]` 就绪标志。按 pid 批量通知时，发布前要写完该 pid 承诺的所有行，空分片的通知和等待也须配对。若两段各给 `W−1` 个远端 rank 一个槽，每代可沿用 ring 的 `2(W−1)` 个 chunk 槽容量，按源 rank 紧凑编号，跨调用仍须保证槽在读完后才能覆盖。

### CUDA Graph 下的通信状态

CUDA Graph 会固定捕获时传入的 kernel 标量参数。若 host 在捕获时计算 ring 的 `parity` 和 `flag base`，回放会重复使用同一代参数，导致接收端把旧 flag 当成新数据、读错槽位或等待错误代次。

- 每次 replay 需推进通信代数；可将 epoch/parity 放在持久化 device state 中，由图内有依赖的更新 kernel 推进，而不是只在 Python `next_call()` 中递增。
- 共享 ring buffer 的并发 replay 必须隔离状态/槽位，或保证串行；所有 rank 的 replay 次序与次数必须一致。动态 token 数应使用固定 shape bucket，或固定 grid 并将有效 T 作为 device 参数。
- peer store、跨设备原子和系统级可见性还需分别确认目标后端支持 graph capture；普通 kernel 能 eager 运行不代表 graph replay 安全。
- capture 的 grid 和标量通常固定。动态 token 数宜按 shape bucket 捕获，或固定最大 grid 并用 device 端有效 token 数屏蔽 padding；各 rank 必须采用相同 bucket 和调用序列。
- 小 token 数没有通用的融合禁区；但 chunk 小时每个 rank 的有效行和 channel 数减少，ring 仍要参与 W−1 跳及 flag 同步，固定通信延迟可能盖过减少的 AR/norm 开销。阈值由 world size、hidden 维度、捕获模式和实测交叉点决定。
- 若融合的 AG 已让每个 TP rank 得到完整量化 hidden，各 rank 可独立重算相同 gate/top-k，避免再 AG 路由结果；但 router 输入精度/数值必须支持该量化格式。若为保持 BF16 路由而只在 owner 行计算，路由结果仍要传给其他 rank，可用小规模自定义 ring AG，不必再走 NCCL。

### RS 与逐行算子融合

mHC 跨层分片要同时传两类结果。四路 residual 和 post、comb 系数按同一组 token 留在本卡，只有下一子层的单路输入做 AG。post 用上一次 pre 留下的系数；新的 pre 用下游子层的权重。最后一个 MoE 后没有下一层 pre，若只有逐行 hc_head 和 norm 读残差，可等四路压成一路后再汇集；若 MTP 还要全量四路，就得另行恢复。

按跳分槽的 IPC ring 要分清发送量与常驻容量。一个槽存 `ceil(max_tokens/W) × 行宽 × 元素字节数`，纯 AG 的一套槽占 `W−1` 块，RS+AG 占 `2(W−1)` 块。`parity_bytes` 只算一套；奇偶调用轮换两套。TP8、8192 行、H=4096、BF16 时一个槽 8 MiB，RS+AG 每卡发送 112 MiB，常驻数据槽 224 MiB。mHC 的四路 residual 留在本地，环上传的是单路。各层共用同一通信对象，打开其他卡的 IPC 句柄不复制数据。这里的上限是单次调用的行数，不是整个请求的长度。

TP8 顺序环中，每卡持有 8192 行 partial，按最终归属分成 8 个 1024 行 chunk。BM=16、64 个 CTA 对应 64 个 channel，通道 c 在每个 chunk 都取行 `[16c,16c+16)`，即 128 KiB。每个 8 MiB slot 内的条带偏移固定为 `c × 128 KiB`。RS 第 0 步直接发本地 x，后续读本卡 slot s−1，加本卡对应行，写后继 slot s；本卡 slot 6 的数据加本地贡献后交给 post。AG 从后继 slot 7 起发，读到本卡 slot 13 只落输出。单卡单通道发 7+7 块；单通道跨八卡合计发 112 块，单卡跨 64 通道发 896 块。块数按有效载荷计，不是硬件事务数。

按跳分槽让发送方不必每跳等接收方回报已读。写就绪信号只证明数据已发布，不证明对端读完。要缩成循环复用的少量槽，必须证明覆盖前旧数据已被消费，或引入读完确认；本卡同流的 kernel 边界不能证明对端也已执行完。

IPC ring 的首跳直接写后继的 slot 0，再发 ready，第二跳才等前驱。全员参与是完成整轮的条件，不是首跳的入口屏障。固定 TP8 环中，0 收到 AG 末跳，说明 1 已把自己的条带沿 1→2→…→7→0 发出，不代表 1 已读完来自 0 的 AG 数据。

固定条带、各卡同序同流、无超时、每轮完整执行 RS 和 AG 且两区分离时，单 parity 可由跨阶段依赖保护（推断，未实测）。0 完成 AG(n) 说明 1 已进入 AG(n)，所以 1 已读完 RS(n)，0 可向它写 RS(n+1)。同理，0 完成 RS(n+1) 说明 1 已进入 RS(n+1)，因而读完了 AG(n)。连续纯 AG 没有中间的 RS，不能套用这个结论。

把 AG 移到复制投影之后，要按各路输出的真实字节数算。以 DeepSeek-V4-Flash 这组形状为例，BF16 hidden 每行 8192 B，无 Indexer 的压缩层投影为 1536 个 BF16 和 1024 个 FP32，共 7168 B；有 Indexer 时为 1600 个 BF16 和 2560 个 FP32，共 15488 B。只有下游不再需要原始全量 hidden 时，投影结果才是替换而非新增的通信。

FlagGems mHC 的默认 `H=4096` 路径把行归属和 GEMM 分工分开。每个 block 先更新自己的 8 行，16 个 block 等齐后读取同一组 128 行，各算 `K=4H` 的一个 1024 列切片。`BK=64` 时，每个 block 对同一行组做 16 次 `[128,64] @ [64,32]`，累加到同一个 `[128,32]` 部分和（24 个有效输出列）。各 block 写出部分和后，只为自己负责的 8 行加齐 16 份结果。

BW1101 的 mHC 在 `T=8192, TP=8, K=4H=16384, BK=32` 下，每卡 1024 行。BM8/S8 每 CTA 拥有 8 行，GEMM 阶段改算组内 64 行的 2048 列，做 64 轮 `[64,32] @ [32,32]`。BM16/S1 每 CTA 从头到尾拥有 16 行，做 512 轮 `[16,32] @ [32,32]`，没有跨 CTA 的 K 拆分。单 CTA 的 GEMM 乘加数是前者的 2 倍，不是 8 倍。每个权重块在一块内复用的行数从 64 降到 16；按代码算全卡逻辑权重读取从 32 增到 128 MiB，不等于 HBM 实际流量。

Split-K 缩短的是每块沿 K 的累加链，不会在固定 M、N 下缩小输出累加器。这里行组大小也变了，逻辑累加器从 `[64,32]` 变成 `[16,32]`。交付版 Triton 3.6.0 gfx938 完整融合核编译结果 S8/S1 分别为 128/122 VGPR，均为 98 SGPR、4096 B shared、零 VGPR spill；不能把分 8 块解释为节省 8 倍寄存器。

把重 MMA split-K 与 bulk 通信合入同一 cooperative kernel 时，整个 kernel 会按最重阶段的峰值寄存器与 shared memory 分配资源，导致纯通信的 RS/AG 也被迫降到低 warp 数和低 grid 并发；将单行 bulk 访存按 `NT` 分段循环（每段每线程 1 个 16B 元素）可显著压低行缓冲寄存器占用，而小 `BK` + 更深软件流水（如 `BK=32, num_stages=4` 替代 `BK=64, num_stages=2`）可把 4-warp MMA 的寄存器栈 spill 压缩 75%~80%。在异构双速环（如 810E 前 8 卡 `F+/F-` 106 GB/s、`S+/S-` 53 GB/s）上，按 `2:2:1:1` 交错映射 channel 已使快环承担 2× CTA 流量、慢环承担 1× 流量，4 条环每跳耗时自然相等；偏离 `2:2:1:1` 比例（如舍弃慢环或改 `6F:2S`）会丢带宽，而将相同环绑到连续 `pid` 反而会因流量局部集中而变慢。owner 全部 tile 算完才发一次 AG 信号也会使 RS、计算与 AG 严格串行。

当每个 pid 在整组行完成后才发布一次就绪信号，同一 pid 可以直接消费这些行。改成 BM 行矩阵乘时，每个 pid 的尾块单独补齐。例如 1024 行按余数分给 56 个 pid，各得 18 或 19 行，BM=16 就要各算两个 tile，有效行仅占 1024/1792。想按连续的完整 tile 分工，需要在 RS、owner 和 AG 三段使用同一套行与 flag 映射。

FlagGems fused_rs_norm_ag.py 的 IPC data buffer 是 ring 接收与转发槽，data_addrs 保存各 rank 的地址。runtime 把 x.data_ptr() 和地址表同时传给融合 kernel；首步直接读本卡 x 并写后继 rank 的槽，后续把收到的部分和加上本卡 x 再发送。无需 launch 前先把 x 拷到本卡 IPC buffer，但 kernel 内仍有实际数据传输。输入生产者与融合 kernel 需通过同 stream 顺序或跨 stream event 保证先写后读。

Row-parallel GEMM 按求和维 K 分工，每卡输出完整形状 `[T,H]` 的部分和。RS 沿 token 行分配归约结果，每个 owner 获得若干完整行；RMSNorm 沿 H 求平方均值，因此 owner 能独立完成 norm。residual 在归约后加一次。

`AR -> norm` 可以改成 `RS -> 本地行 norm -> AG`。按 token 分工减少跨卡重复计算，融合另外减少启动次数和中间写回、重读；两者的收益要分别计算。

以 TP8、8192 行、H=4096、BF16 为例，完整张量为 64 MiB，单个行块为 8 MiB。标准 ring 的 RS 与 AG 各走 7 跳，每卡在每个阶段发送 56 MiB，两个阶段合计发送 112 MiB，另接收 112 MiB。AG 传输同形状、同精度的逐行输出时，这与 ring AR 的有效载荷相同。RS 后每张卡拥有 1024 个 token 的完整行，此时插入 mHC，可将每卡 mHC 的处理行数从 8192 减到 1024。AG 把这批行的输出分发到全部卡，下一子层每卡仍处理 8192 个 token。

对于逐 token 独立、参数一致的操作 f，若每行所需 residual、位置或其他状态都在所属 rank 齐备，沿 token 维有 `f(concat(X_r)) = concat(f(X_r))`。因此可把 `AG -> 全量 f` 改为 `本地 f -> AG`，再融合本地计算与发送。同形状同 dtype 时，AG 的通信量没有变化；减少的是各卡重复计算。这里只跨越拼接，不能据此把非线性 norm 移到跨卡求和之前。

一个 TP decoder 层常有 o_proj、MLP/MoE 输出两处 AR。两处都替换时，稳态对应两组 RS+AG；MoE 后的 RS 可以延后到下一层 input norm，配对的 AG 放在下一层复制权重投影之后。跨层移动不代表少了一组通信，逻辑通信阶段数也不等于融合后的 kernel launch 数。

两处通信边界不等于两个融合kernel：o_proj后可将RS+add+norm+AG放在一个kernel内；MoE后的RS+add+norm与投影后处理+AG被独立GEMM隔开，通常对应两个kernel。两处norm采用同一行分工时，residual可一直按行保存，只汇集下游需要的规范化结果；若其中一处仍要求完整residual，则需额外恢复该布局。

复制权重的投影可以在本地 token 上继续运行。按输出头切权重的投影仍要得到全部 token 输入，通常须在它前面 AG。RoPE 沿每个 token 的配对特征计算，移动到 AG 前时要携带原位置，不能使用分片后的局部行号。

保留现成 GEMM 时，可分为 `RS+add+norm`、独立 GEMM、`逐行后处理+AG`。前后两个融合 kernel 仍通过 GEMM 的显存输入输出衔接，不会消除这段 HBM 读写。

mHC 可按 `RS + post`、`Split-K GEMM + 分段平方和`、`合并部分和 + 系数与 Sinkhorn + 加权混合 + RMSNorm + AG` 拆成三次同流启动。第一段原地写四路 residual，第二段每个 K 分片独立写投影和平方和，第三段由同一 CTA 收齐一行的所有分片并发送结果。两次 kernel 边界替代原先的同卡组内自旋，Split-K 不必等于协作启动。GEMM 读取四路输入时顺手累加平方和，避免后处理为求 pre 的归一化分母再扫一遍；这和加权混合后 RMSNorm 的平方和是两次不同的归约。普通启动仍须保留跨卡信号、槽位代数和通信进度保证。

BW1101 TP8 实测，8192 行按卡分到 1024 行。AITER stage 0 用 16 个 K 分片，输出 FP32 投影 `[16,1024,24]` 和平方和 `[16,1024]`，共 1.5625 MiB/卡。前后两核按 16 行一块各发 64 个 CTA，共用一次 ring 的 14 个信号序号。Rank 0 交错量化 trace 中每组三段均为普通启动，宽 4096 和 256 的量化核中位数分别从单核 S8 的 149.76、88.48 µs 回到 95.36、32.32 µs。

若 RS 按 token 分片，owner 拿到一整行归一化 hidden，就能在本 program 内求该行的 amax，输出本地 FP8 激活和 FP32 行 scale。GEMM 接受预量化输入时可省一次独立量化启动。GLM-5.2 的 1q2b 实现中，带 DSA indexer 的层还有一个 BF16 的 `wk_weights_proj` 消费者，需要保留本地 BF16 行。投影的 160 列（key 128、head 权重 32）拼在 qkv 后随 AG 转发，indexer 在汇齐后对 key 做 LayerNorm。融合扩展需匹配原量化的 BF16 舍入点和 scale 下限。

多分支网络必须枚举每个消费者：某分支需要原 hidden，即使主分支只需更窄的 latent，也不能直接丢弃 hidden。可以本地算完该分支后汇集产物，或者保留对应输入的通信。若每个 TP rank 已持有相同的全量激活和完整复制权重，逐行 gate/top-k 可在各 rank 重算，从而不通信路由结果；若先 RS、每 rank 只算 owner 行，则 ids/weights 需送到其他 rank，可用小型自定义 ring 汇集。量化激活用于路由是否保持专家选择，须以误差和路由一致率验证。

TP 下用 RS+AG 临时按 token 切分时，AG 不一定必须停在“跨 token 依赖”刚出现的位置，还要算**重复计算 vs 通信膨胀**的账。以 GLM-5.2 带 DSA Indexer 为例：主路 `q_b_proj` / `mla_attn` 按 head 切分，本来就无重复计算，只需拿到全量 `q_c` / `kv_c` / `k_pe`；而 Indexer 是全卡复制权重，AG 后的 `wq_b`、`k_norm`、Q/K RoPE、分组量化甚至 `_mqa_logits` 的 query 侧和 `topK` 其实都**逐 query token 独立**，真正依赖全量 `T` 行的只有写入 `k_cache` 和 `_mqa_logits` 的 Key 侧。但若把 `wq_b` 留在 AG 前，会因 `q_b_proj` 仍需全量 `q_c` 而额外增加 `q_idx_fp8`（4224 B/行）的通信；若先 AG 齐 `K`、各卡只算 `T/8` 行的 `wq_b + _mqa_logits + topK`，最后则需再做一次 `topk_indices`（`int32`，每行 `4K` 字节，如 4–8 KB）的二次 AG，仅在超长上下文打分远重于通信时才可能划算。唯一不增通信量的只有把 `k_norm + k_idx RoPE + k_idx 量化` 前移（`k_idx` 从 BF16 256 B 压到 FP8+scale 132 B）；若要彻底消除 Indexer 冗余，需连主路一起切到全层 token 分片的 CP 模式（只需 AG `kv_c + k_pe + k_idx`）。

MoE 前的 RS 在 token 行上归约，owner 加 residual 并做 RMSNorm，再按行量化。AG 汇集这份 FP8 hidden 和每行的 scale，供共享专家的 `gate_up_proj` 和路由专家的第一层 GEMM 共用。两路专家各自得到新的 `gate` 与 `up`，各自计算 `SiLU(gate) * up` 并重新量化，生成自己的 down 投影输入和 scale。路由器选出的 top-k 权重单独用于合并专家输出。

数学等价不保证浮点逐位一致：归约顺序、BF16 舍入位置、norm 累加类型和量化 scale 都影响结果。带跨卡自旋的 kernel 还要保证被等待的 block 能执行；`__launch_bounds__` 不提供所有 block 同时驻留的保证。

### TP 层边界与 trace 对照

TP 按 head 分工时，每卡处理全体 query token 和一部分真实 heads；CP 按 query token 分工时，每卡处理一部分 token 和全体 heads。两者覆盖的是同一个 token×head 网格。P 张卡各取不同的 T/P 行、又只保留原来的 heads/P 列，仅覆盖 P 个对角块，会遗漏其余组合；同时分片需建立 TP×CP 二维分组，或通过通信改变 Q/输出的分布。query 分片不代表只需本地 KV，仍须访问这些 query 依赖的历史 KV。

有效工作量相同不代表实际 kernel 工作量相同。若 sparse attention 的最小 head 宽度是64，总64头在TP16下每卡只有4个真实头，却传入补齐的 `[T,64,D]`；CP16传入 `[T/16,64,D]`，形状规模相差16倍。若调用接口只传补齐张量、不传有效head数或mask，kernel不能按原始4头自动缩小任务；算完再截输出不会追回已消耗的时间。实际加速还受KV长度、访存和调度影响，不能直接按形状倍数承诺。

少 head 的 attention 在数学上无需补到64。适配层补齐通常为了满足某个 kernel 的形状约定，不能据此认定硬件只支持64头。去掉外部 padding 还需底层支持有效head数、尾部边界和调度；即使通过mask避免越界，内部固定MMA tile仍可能计算空行，速度不随有效head数等比例下降。

Pre-norm decoder 层按 `input norm -> Q/K 投影与 RoPE -> attention 核心 -> o_proj -> AR -> residual add + norm -> MLP/MoE -> AR` 执行。MLP 输出的 residual add 常与下一层 input norm 融合，因此 trace 中 norm 前的 AR 可能属于上一层 MoE。

首层先保存 embedding 为 residual，再单独 norm；词表分片 embedding 本身也可能需要 AR。后续层的 AR 归约子层输出的部分和，residual 已在旁路保存，由 add norm 把两者相加。通信结果的 DtoD 回拷不是首层特征。

attention 模块包含输入投影、RoPE、attention 核心和输出投影。单个 FlashAttention kernel 只对应核心计算；o_proj 属于 attention 的输出端，在 MoE 之前。MLA 还可能在核心前后各有独立的 latent 投影 GEMM。

Q-RoPE、K-RoPE 可以只是数据流名称。一个 RoPE kernel 可以同时旋转 Q 和 K；把 K 的计算移到 AG 前，意味着修改原联合调用的边界，不能在原 trace 中寻找一个独立 K-RoPE kernel。

MoE 的 `ep_scatter`、`ep_gather` 名称不代表一定跨卡：它们可以只是本地按专家排列 token，以及按路由权重合并专家输出。路由专家结果与共享专家相加，也不是层间 residual add；后者常在输出归约后的 add norm 中执行。

### GEMM epilogue 直接发送部分和

Row-parallel GEMM 可在 epilogue 完成片上重排和类型转换后，直接把输出值写到对应 owner 的接收槽，省去发送端部分和的中间显存写回与通信重读。shared memory 重排仍属于片上路径；owner 接收槽、归约读取和最终输出仍有显存访问。

普通远程 store 不做跨 sender 累加，owner 应按 `[sender, local_rows, columns]` 分开接收，再本地求和。后置 reduce kernel 也能保留直接发送的收益，无需一开始就把 reduce 融入 GEMM。多目标直发的拓扑成本、epilogue 降速、同步和接收端归约必须计入端到端时间，不能直接套用 ring 纯访存带宽。

PCCL 的 `RemoteBulkStore128` 接受 `Pack128` 中的 `uint4` 值，warp 以共同远端基址合成 512B 写出；每 lane 提供 16B 载荷，精确元素映射不能从普通向量 store 推定。GEMM accumulator 仍需转换成 bulk 所需布局。源码调用后配套 fence/发布或 signal/等待协议，单次 store 返回不代表 owner 已可消费；跨 CTA 的发布覆盖范围不能直接照搬通信 worker 的同步范围。PPU GEMM 接入方案未实测。

### 融合收益预算

chunked prefill 的算子形状由一次 forward 实际送入的新 token 总数决定。多个短请求可以合成一个大批，长请求可以拆成多个相同大小的批，前缀命中还会减少新行数。按实际行数比较全量 AR+mHC、分片 RS+mHC+AG、自写纯 ring 和完整融合四条路径，再按服务日志里的调用频数加权，才能估计分流阈值。纯 ring 与完整融合的计时差包含计算、同步和编译配置变化，不能直接当作独立 mHC 耗时。

总收益先算减少重复计算和消除回拷的时间，再扣新通信、数据布局和分片边界转换增加的时间。纯融合收益需比较相同分片、相同传输协议下的分离与融合版本，不能重复加上已经计入的 norm、quant 缩时。

`activation + quant` 或 `ep_gather + scale + shared add` 融合仍须完成原数学运算，可省的是启动和中间读写；原有小算子时长之和不是净收益。大 GEMM、attention 核心不变时，整层加速比例由这部分未优化时间限制。
