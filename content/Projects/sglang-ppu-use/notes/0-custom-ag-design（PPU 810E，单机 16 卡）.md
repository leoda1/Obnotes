## 0. 目标和前提

- 目标：参照 custom AR v2，写一个通用的 custom AG。接口和 `all_gather_into_tensor(output, input)` 一致，输出按 rank 连续排布 `[N × S]`，不融合任何重排，调用方怎么用 AG 结果不变。
- 前提已验证（2026-10-10）：810E 上 `test_custom_all_reduce` 8 卡、16 卡均通过（`kMaxNumGPU=16`，`THRESHOLD_2_SHOT_MAP` 加了 16）。IPC 注册、handle 交换、`PullController` barrier、相关 PTX 都能用。
## 1. 算法选择：直连（full-mesh），不做 ring

术语：本文的"直连"指 AG 的一种实现拓扑，每个 rank 一跳直接和其余 N-1 个 rank 交换数据；"ring"指数据沿环逐跳转发。两者实现的都是 AllGather 语义，和 AllToAll 这个集合通信原语无关。

### 1.1 AR 的三种算法对应到 AG 是什么

| AR 算法         | AR 做法                                                      | 去掉 reduce 后对应的 AG                                                |
| ------------- | ---------------------------------------------------------- | ---------------------------------------------------------------- |
| one-shot pull | 各 rank 拷进自己的 buf，barrier，每个 rank 读全部 N 份做 reduce           | **直连 pull**：barrier 后每个 rank 直接读 N-1 个 peer 的 buf，写进自己的 output   |
| one-shot push | 各 rank 把 input 写进所有 peer 的 buf（Lamport ±0 哨兵），本地轮询后 reduce | **直连 push**：把自己那份写进所有 peer 的接收 buf，对端等 flag 后从本地接收 buf 拷到 output |
| two-shot pull | RS（每 rank 规约 1/N）+ 广播                                      | 第二阶段本身就是 AG，等价于 直连 push，不构成独立方案                                  |

所以真正要选的只有三个：直连 pull、直连 push、ring。

### 1.2 直连 和 ring 的对比

两者每个 rank 收发的总数据量相同，都是 (N-1)×S。区别在同步次数和并发度：

```
ring:   T ≈ (N-1) × (α_hop + S / β_link)          N=16 → 15 次串行握手
直连:    T ≈ α_sync + α_read + (N-1)×S / β_ingress  1 次 barrier，15 路并发
```

- 小消息由 α 项主导：ring 要 15 次握手，直连 只要 1 到 2 次，这是主要收益。
- 大消息由带宽主导：两者都受本卡入口带宽限制，差别不大。ring 只用相邻链路、能分块流水，经过 switch 时更稳。
- ring 正是 pccl 现在用的（`pcclKernel_AllGather_RING_LL`）。自己再写一个 ring 只是复刻 pccl，拿不到延迟收益。

结论：**只做 直连**。大消息超过阈值时回落到 pccl ring。直连 需要 16 卡全互联 P2P，这一点已经由 16 卡 AR 测试和 pccl 自己用 `twoShotAllReduceKernel<bf16,16>` 侧面证明。

### 1.3 直连 pull 还是 直连 push：第一版用 pull

| | 直连 pull | 直连 push |
|---|---|---|
| 额外本地拷贝 | 发起前把自己那份 S 拷进 IPC buf（memcpyAsync） | 收完后把 (N-1)×S 从接收 buf 拷到 output，因为 output 没注册 |
| 完成通知 | 复用 `PullController` 计数 barrier，已验证 | AR 的 Lamport ±0 依赖浮点，AG 是任意字节（fp8/uint8），要么做 LL 格式（带宽减半），要么"写数据 → `fence.release.sys` → 写对端 flag"，都是新协议 |
| 远端访问 | 远端读（non-posted，要等回包） | 远端写（posted，通常延迟更低） |
| 和现有代码 | 结构等同 AR one-shot pull，只把 reduce 换成拷贝 | 要新写 flag 协议和收尾拷贝 |

pull 的额外拷贝小（S 对比 (N-1)×S），协议是现成验证过的，第一版选 pull。push 是否值得做，取决于 PPU 上远端写比远端读快多少，在 `sglang-plugin-FL/liuda/ppu-glm52-optim/12_ag_p2p/ag_bench.py` 里加一列 push 实测后再定，作为第二版候选。

### 1.4 v1.1 sweep 结论和 push 版（2026-10-10）

pull 版扫 unroll 1~8、threads 512/1024、blocks 16~64，busbw 全部封顶约 40GB/s，unroll=1 也常是最优。瓶颈不在在途请求数，推断是 SM 发起的 P2P 远端读（non-posted）本身慢；pccl ring 用远端写能到 250GB/s。

push 版参考 NCCL `src/device/symmetric/all_gather.cuh` 的 AllGather_ST（bcastDeep）：本地读一次自己的 input，远端 store 写给所有 peer。我们的 output 没注册，所以写进 peer 的 IPC recv buffer 的第 `rank` 个 slot，再由 peer 在本地拷到 output：

```
kernel（rank r）:
  拷自己那份 input → output[r]            本地，和等待重叠
  sync start (kFence=0)                    上一次各 peer 已拷完 recv buf
  for k=1..N-1: recv[(r+k)%N][slot r] = input   每个向量 load 一次，store 15 次
  sync end (kFence=1)                      release/acquire，别人写给我的可见
  for k=1..N-1: output[q] = recv[r][slot q]     本地 HBM 拷贝
```

- 所有 rank、所有阶段用同一种切分（block b、thread t 负责 `b*T+t+k*grid*T`），barrier 只配对同号 block，所以 block b 写出的正好是对端 block b 读回的。
- 不需要 host 侧 memcpy staging，少一次发射。
- recv buffer 复用底座的 push buffer：每 rank `2 × N × max_size`。
- pull 和 push 在同一个文件 `custom_all_gather.cuh`，`all_gather(out, in, push)` 切换，共享同一套 barrier 计数，可以交替调用（stress 里的 mixed 专门测这个）。

## 2. 一次调用的流程

```
host:   cudaMemcpyAsync(input → 本 rank pull buf)                 ← 和 AR eager 路径相同
kernel: ctrl.sync<kFence=0, kStart=1>   各 rank 都已拷完
        从 N 个 buf 读，写 output[peer × S : (peer+1) × S]
        ctrl.sync<kFence=0, kStart=0>   各 rank 都读完，buf 可被下次覆盖
```

- 输入：按决定，先 `memcpyAsync` 进 IPC buf。这次拷贝只有自己那份 S 字节，主要成本是一次发射。
- 输出：pull 是本地写自己的 output，output 不需要注册。
- barrier：直接用 `PullController::sync`，start 和 end 两次，和 AR one-shot 完全一致，风险最低。
- cuda graph：v1 不支持，capture 时报错回落。prefill 是 eager。

## 3. kernel 骨架（v1）

```cpp
// 新文件 jit_kernel/csrc/distributed/custom_all_gather_pull.cuh
template <uint32_t kNumGPU, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void all_gather_one_shot_pull_kernel(
    const AllReduceData* __restrict__ data,     // 复用：input[i] = peer i 的 pull buf
    const AllGatherParams __grid_constant__ p,  // output, rank, vec_per_rank（16B 为单位）
    const PullController __grid_constant__ ctrl) {
  const uint4* src[kNumGPU];
#pragma unroll
  for (uint32_t i = 0; i < kNumGPU; ++i) src[i] = static_cast<const uint4*>(data->input[i]);
  auto* out = static_cast<uint4*>(p.output);

  ctrl.sync</*kFence=*/0, /*kStart=*/1>(p.rank, kNumGPU);
  const uint32_t total = kNumGPU * p.vec_per_rank;
  for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += gridDim.x * blockDim.x) {
    const uint32_t k = idx / p.vec_per_rank;
    const uint32_t off = idx % p.vec_per_rank;
    const uint32_t peer = (p.rank + k) % kNumGPU;  // 错峰读
    out[peer * p.vec_per_rank + off] = src[peer][off];
  }
  ctrl.sync</*kFence=*/0, /*kStart=*/0>(p.rank, kNumGPU);
}
```

- **dtype 无关**：AG 只搬字节，模板只带 `kNumGPU` 和 `kUsePDL`（810E 上 PDL 编译期剔除）。统一 16B 搬运，要求每 rank 字节数是 16 的倍数、指针 16B 对齐，不满足回落 pccl。
- **错峰读**：第 k 段读的是 `(rank+k)%N`，同一时刻 16 个 rank 读不同的 peer，避免都挤去读同一张卡。
- **block 数**：`PullController` 的 flag 按 blockIdx 一一对应，各 rank 同一次调用的 block 数必须一致。block 数只由字节数决定，各 rank 字节数相同，满足。v1.1 的 epoch 协议要求 block 数在所有调用间固定。
- **线程数**：sync 用 warp i 管 peer i 的 flag，block 至少 16×32=512 线程，现有 `MAX_THREADS=512` 满足。

## 4. host 侧

C++：`CustomAllGatherPull<kNumGPU, kUsePDL> : CustomAllReduceBase`，不加成员，所以可以像 pull/push 两个 AR 模块一样 `static_cast` 到同一个对象上。`all_gather(output, input)`：

1. 检查：contiguous、`output.numel() == N × input.numel()`、16B 对齐、`input_bytes ≤ m_pull_buffer_bytes`、不在 capture 中。
2. `cudaMemcpyAsync(pull_buf, input, bytes, D2D, stream)`。
3. 用默认数据表 `get_data_ptr()` 发 kernel，block 数 `min(div_ceil(N × vec_per_rank, cta_size), m_num_cta)`。

Python：

- `jit_kernel/all_gather.py`：`_jit_custom_all_gather_pull_module(world_size)` 加 wrapper，对象复用 `get_custom_all_reduce_cls()` 创建的 `sgl.CustomAllReduce`。
- `srt/distributed/device_communicators/custom_all_gather.py`：`CustomAllGather(group, device, max_size)`，门槛复用 `can_use_custom_all_reduce_with_nvlink`（同机、NVML、`can_p2p`），handle 交换复用 `_share_list` 那套 gloo all_gather。对外 `should_custom_ag(inp)` 和 `all_gather_into_tensor(output, input)`。
- 一个对象只在一个 stream 上用。同一对象被两个 stream 并发调用会让 flag 计数交错（indexer key 的 AG 会在 `alt_stream` 上发，`dsa_indexer.py:724`），需要每个 stream 一个对象。
- 每个对象一块 storage，pull buf 按 `max_size` 分配，v1.1 再翻倍做双缓冲。

## 5. 位置和接入

- kernel 和 host 封装放在 sglang-ppu-use 的 `jit_kernel/` 下，复用它的 JIT 和 `CustomAllReduceBase`。
- 接入点在 `srt/layers/utils/cp_utils.py:348`：把 `attn_cp_all_gather_into_tensor(output, input)` 换成先问 `should_custom_ag`，满足就调 custom AG，否则走原路径。后面的 view/transpose/reshape 不动。直接调用，不经过 sglang_fl 的 `_all_gather_into_tensor` hook。

## 6. 测试和调优

| 项 | 内容 |
|---|---|
| 正确性 | `jit_kernel/tests/test_custom_all_gather.py`，仿照 AR 测试：nproc 2..16，每 rank 16B 到 8MB，dtype 取 uint8/bf16/fp32，和 `dist.all_gather_into_tensor`（pccl）逐字节比对 |
| 压力 | 连续上万次调用、中间不 sync、各 rank 随机延迟后发起，最后统一比对，专门撞 kFence=0 的内存序 |
| 性能 | `jit_kernel/benchmark/bench_custom_all_gather.py`：每 rank 4KB 到 8MB，对比 pccl，定出 `max_size` 阈值 |
| 端到端 | 接入 cp_utils 后跑 `11_pd/prefill_fc_asys.sh`，看 AG 耗时和 `pcclKernel_AllGather_RING_LL` 的对比 |

## 7. 工作量

| 步骤 | 估计 |
|---|---|
| kernel + host + JIT wrapper（v1） | 1–1.5 天 |
| 正确性测试 + 压力测试 | 1 天 |
| 性能测试，定阈值 | 0.5 天 |
| 接入 cp_utils + 端到端 asys | 0.5–1 天 |
| v1.1 双缓冲 + 单 barrier（可选） | 1 天 |
| push 版本评估（可选） | 先在 ag_bench 测，值得再做 |

```
每次 AG（N=16，每 rank S 字节，S ≤ max_size 且 S%16==0）
  rank r                                      peer q (×15)
  memcpyAsync input → pull_buf[r]             memcpyAsync input → pull_buf[q]
          │                                           │
  kernel: sync start ◄──── flag[b] += 1 ─────────────┤    (PullController，已验证)
          读 pull_buf[(r+k)%16], k=0..15（错峰）
          写 output[peer×S : (peer+1)×S]
          sync end   ◄──── flag[b] += 1 ─────────────┘    (v1.1 用双缓冲去掉)
  S > max_size / 未对齐 / capture 中 → 回落 pccl ring
```

## 8. 当前实现：多跳 ICN push（2026-10-12，取代 pull/push 全连接）

pull 已删除，push 是唯一路径，且只走 ICN 直连链路。依据：pccl 强依赖 ICN，全连接 IPC 与拓扑无关、每卡总量约 45GB/s（见 `1-custom-ag-optim-log.md`）。

- 拓扑：`ppu-smi topo -m` 的 ICN 链路数矩阵，默认值内置在 `srt/distributed/device_communicators/icn_topology.py` 的 `DEFAULT_PPU_ICN_LINKS`（取自 `1-custom-ag-optim-log.md`），可用 `SGLANG_CP_CUSTOM_ALL_GATHER_TOPO_FILE` 指向另一份 `topo -m` 文本替换。
- 调度：16 卡直径为 3，每个 rank 有 5 个 ICN 邻居，所以 3 轮。第 0 轮把自己的 input 写给全部邻居；第 k 轮把第 k-1 轮收到的 chunk 转发给离源更远一跳的邻居。每个 chunk 的转发者按"每条绑定 link 上的 chunk 数最少"贪心选择。8 卡为 2 轮，4 卡和 2 卡为 1 轮。
- 同步：不用全局 barrier。发送方写完后对接收方的 `flag[round][我在对方邻居表里的位置]` 做 release-add；接收方只 acquire 等本轮的发送方。flag 放在 pull signal 区，每 block 一个 128B `AgSignal`，block 内另有 `epoch` 计数。
- 缓冲：recv buffer 复用 push buffer，`[2 个 parity][N 个 rank][slot]`，chunk c 放 slot c；parity 由 host 每次调用翻转，保证相邻两次调用不写同一块。无 host memcpy。
- 拷贝：自己的 chunk 从 input 直接拷到 output；每轮收到的 chunk 从 recv 拷到 output，与下一轮转发重叠。
- 调度表是 int16 平表（`MAX_RANK*RANK_STRIDE`），kernel 运行时读取，所以 kernel 不随卡数重编，只按 unroll 编译。布局常量在 `.cuh` 与 `icn_topology.py` 两处，`test_icn_allgather_schedule.py` 对照检查。
- 不连通的子组（例如 0,5,10,15 之间无 ICN 边）会被拒绝，`CustomAllGather` 自动 disabled，回落原路径。
- 约束：所有 block 必须同时驻留（grid ≤ SM 数）；所有 rank 的调用序列必须一致（parity）；一个对象只用在一个 stream 上；不支持 cuda graph。

未验证（本地无 PPU，只有 CPU 上的调度表回放测试通过）：kernel 编译、`ld.acquire.sys` / `atom.release.sys` 跨卡语义、recv buffer 的 volatile 读是否足够、性能是否对齐 pccl。
