## 0. background

**一句话总结**：
Decode 开启 HiSparse 后，PD 传输中占大头（~80%+）的主 KV 流量从 `GPU VRAM -> GPU VRAM` 变成了 **`GPU VRAM (cuda:P) -> Host Pinned DRAM (cpu:N)`**；Starbridge 数据面（sender NVLink D2D + relay 二跳 RDMA）本身兼容该写入，但控制面 `BridgeRdmaTransport::selectBridgeLane()` 强约束目标必须是 `cuda:N`（commit `967a727`），导致 HiSparse 主 KV **100% 回退到 direct RDMA**，而 `cpu -> cpu`（Aux / Mooncake Store DRAM）仍需保持回退 direct。

---

## 1. HiSparse 原理

### 1.1 解决的问题：Sparse Attention 的 Capacity Wall
- Top-k 稀疏注意力（DSA、NSA、Quest）在每步 decode 时每层只读 $k$ 个 token 的 KV（典型 $k = 2048$）。
- 但每步、每层选中的位置集合 $S_t^{(\ell)}$ 随生成过程漂移，未选中的历史 token 后续仍可能被选中，因此常规服务把全量上下文 KV 常驻 GPU HBM，导致并发度和可服务上下文长度在算力打满之前先撞上 HBM 容量墙（例：GLM-5.1 128K 单请求 BF16 KV 约 13.09 GB）。

### 1.2 两级层次结构（解耦逻辑可用性与物理常驻）
- **Host Pinned DRAM（全量权威副本）**：
  - 存放每个活跃请求完整的历史 KV。
  - PD-colocated 模式下，prefill 写入本地 host pool。
  - **PD-disaggregated 模式下，Prefill 实例通过既有 PD transfer 通道直接把 KV 写到 Decode 实例的 Host Pinned DRAM 池**（论文 §3.2、§3.3、Appendix A）。
- **GPU HBM（固定大小热缓存 + 紧凑常驻元数据）**：
  - 每个请求每层只分配固定 $B$ 个槽位（$B \ge k$，经验最优 $B \in [2k, 4k]$），以 LRU 策略管理（本步 hit 排在新换入 miss 之前，保留多步复用热项）。
  - **选路状态（DSA indexer keys / NSA 压缩块 keys / Quest 页摘要）以及 page table、LRU 元数据全部常驻 GPU HBM**，不换出到 Host（单 token 仅几百字节，比 KV 小 2–3 个数量级）。

### 1.3 Decode 关键路径与生命周期
1. **Prefill / Staging**：Prefill 生成完整 KV 写入 Decode 侧 Host Pinned DRAM；Indexer 状态保留在 GPU HBM。
2. **Admission**：Host KV 就绪且预留每请求每层 $B$ 槽位的 GPU buffer 后进入 decode 调度。
3. **Fused `RESOLVE` Kernel（捕获在 decode CUDA graph 内）**：
   - Phase 1：将本层 top-k 逻辑位置加载到 shared memory hash table；
   - Phase 2：并行 probe 当前 $B$ 个 GPU cache 槽位，标记 hit / evictable；
   - Phase 3：parallel scan 选出 victim 槽位并就地更新 LRU；
   - Phase 4：GPU 线程直接通过非一致向量加载（`ld.global.nc.v2.b64`，借鉴 Strata GPU-assisted IO）从 pinned host DRAM 拉取 miss 记录到 GPU 槽位；
   - Phase 5：更新 page table 并输出 `top_k_device_locs` 给 sparse attention kernel。
4. **Exact Layer-wise Prefetch**：对跨层共享 indexer 输出的模型（如 GLM-5.2 IndexShare，78 层中 21 个 anchor 层 + 57 个 shared 层），anchor 层的 `RESOLVE` 记录 miss plan，副 stream 上 copy-only kernel 提前 replay 拷贝给后续 shared 层，隐藏约一半 IO 延迟。
5. **Write-through**：新生成 token 的 KV 写入 GPU 预留槽位，再由独立 `decode_backup_stream` 异步写回 pinned host DRAM。

---

## 2. SGLang Decode 开启 HiSparse 后的 Mooncake 流量表现

相关源码：
- Decode 注册与 prealloc：`../sglang/python/sglang/srt/disaggregation/decode.py:621-682`, `1643-1652`, `1787-1815`, `2329-2340`
- Prefill 注册：`../sglang/python/sglang/srt/disaggregation/prefill.py:292-356`
- HiSparse Host Pool 构造：`../sglang/python/sglang/srt/managers/hisparse_coordinator.py:603-634`, `../sglang/python/sglang/srt/mem_cache/pool_host/mla.py:286-296`
- Mooncake KV Manager 传输：`../sglang/python/sglang/srt/disaggregation/mooncake/conn.py:416-428`, `1172-1253`, `1346-1395`, `1780-1804`, `2690-2801`
- Aux Metadata 分配：`../sglang/python/sglang/srt/disaggregation/utils.py:399-457`

### 2.1 Decode 侧注册到 TransferEngine 的内存布局
在 `decode.py:621-675`：
- 当 `enable_hisparse=True` 时，`transfer_kv_pool` 切换为 `hisparse_coordinator.mem_pool_host`：
  - DSA/MLA 模型为 `MLATokenToKVPoolHost(layout="layer_first", pin_memory=True)`；
  - DeepSeek-V4 为 `DeepSeekV4PagedHostPool`（仅 C4 压缩层在 host，非 C4 层追加 `token_to_kv_pool` 的 GPU VRAM buffer 到 `kv_data_ptrs` 末尾）；
  - MiniMax M3 为 `HiSparseMHATokenToKVPoolHost`；
  - 若开启 speculative decoding，draft KV pool（GPU VRAM）也会追加到 `kv_data_ptrs` 末尾。
- `setup_state_kv_args()` 注册的 `state_data_ptrs`（如 `StateType.DSA` indexer cache、`MINIMAX_INDEX_K` 等）依然位于 **Decode GPU VRAM**。
- `MetadataBuffers`（`aux_data_ptrs`）默认分配在 `device="cpu"`（**Host DRAM**）。
- `MooncakeKVManager.register_buffer_to_engine()`（`conn.py:424-428`）调用 `engine.batch_register(ptrs, lens)`，**不传 `location` 参数**，走 Starbridge 默认 `kWildcardLocation = "*"`。

### 2.2 Starbridge 侧探测到的 `location` 结果
`RdmaTransport::registerLocalMemory`（`src/transport/rdma_transport/rdma_transport.cpp:341-351`）调用 `getMemoryLocation()`（`src/memory_location.cpp:51-116`）：
- GPU 显存（`cudaMemoryTypeDevice`）→ 注册为 `cuda:<device_id>`；
- Pinned Host DRAM（`cudaMemoryTypeHost`，不满足 `cudaMemoryTypeDevice`）→ 走 `numa_move_pages()` → 注册为 **`cpu:<numa_node>`**（极少数跨 NUMA 场景或显式分段为 `segments:...`）。

### 2.3 开启 HiSparse 后的 PD 传输流量矩阵（均为 RDMA `WRITE`）

| 流量类型 | Prefill 源 (`src`) | Decode 目的 (`dst`) | 触发函数 | 流量特征 | 期望路由 |
|---|---|---|---|---|---|
| **主 KV（DSA/MLA、DSv4 C4、M3 Sparse）** | GPU VRAM (`cuda:P`) | **Host Pinned DRAM (`cpu:N`)** | `send_kvcache` → `batch_transfer_sync_write` | **最大头（80%+）**，每 chunk 全层打包，单请求百 MB ~ 数 GB | **走 Bridge Relay** |
| **DSA Indexer / State** | GPU VRAM (`cuda:P`) | GPU VRAM (`cuda:D`) | `maybe_send_extra` → `_send_kvcache_generic`（last chunk） | 中等（约为主 KV ~20%） | 走 Bridge Relay（已支持） |
| **DSv4 非 C4 层 / Spec Draft KV** | GPU VRAM (`cuda:P`) | GPU VRAM (`cuda:D`) | 与主 KV 同一次 `send_kvcache` batch | 中小，与 Host KV **混在同一个 batch** | 走 Bridge Relay（已支持） |
| **Aux Metadata** | Host DRAM (`cpu:N`) | Host DRAM (`cpu:N`) | `send_aux` → `batch_transfer_sync_write`（last chunk） | 极小（64B ~ 数 KB） | **Direct（不走 Relay）** |

---

## 3. 与 HiCache / Mooncake Store 等多级缓存 Backend 的关系

相关源码：
- `../sglang/python/sglang/srt/arg_groups/hisparse_hook.py:109-111`
- `../sglang/python/sglang/srt/arg_groups/kv_cache_hook.py:393-397`
- `../sglang/python/sglang/srt/arg_groups/pd_disaggregation_hook.py:69-71`
- `../sglang/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py:512-542`

1. **职责正交，不共享存储层**：
   - **HiCache + L3 Storage Backend（Mooncake Store / 3FS 等）** 管的是**跨请求 prefix 复用**（L1 GPU RadixCache ↔ L2 Host HiCache ↔ L3 Mooncake Store 分布式内存/SSD）。
   - **HiSparse** 管的是**单请求 decode 活跃工作集**（Decode 本地 pinned DRAM 存全量 KV，GPU 存固定 $B$ 槽位 LRU 热缓存）。代码上仅通过 `HiSparseHostPoolMixin` 复用 `MLATokenToKVPoolHost` 的 host 分配与 IO 能力，不走 `HiCacheController` / `HiCacheStorage`。
2. **同进程内当前强互斥**：
   - `--enable-hisparse` 要求 `--disable-radix-cache`（`hisparse_hook.py:109`）；
   - `--enable-hierarchical-cache` 与 `--disable-radix-cache` 互斥（`kv_cache_hook.py:393`）；
   - Decode `host_receive` 明确拒绝 HiSparse（`pd_disaggregation_hook.py:69`）。
   - 因此 **Decode 节点开 HiSparse 时，不会在同进程挂载 Mooncake Store 作为 L3**。
3. **PD 集群级共存（Prefill–Decode Dual）对 Starbridge 的约束**：
   - 典型生产组合：**Prefill 节点开 HiCache + Mooncake Store（prefix 复用）**，**Decode 节点开 HiSparse（扩 decode 并发）**（论文 Appendix A）。
   - 在 Prefill 进程内，当 `metadata_server == "P2PHANDSHAKE"`、`protocol == "rdma"` 且 `device_name` 一致时，`MooncakeStore` 会**复用 `get_mooncake_transfer_engine()`**（`mooncake_store.py:517-539`）。
   - 这意味着当 Starbridge 作为 drop-in 替换运行在 Prefill 节点时，同一个 `TransferEngine` 实例会同时承载：
     - **PD 主 KV**：`cuda:P -> cpu:N`（大流量，需走 Relay）
     - **PD Indexer/Draft**：`cuda:P -> cuda:D`（大中流量，走 Relay）
     - **PD Aux**：`cpu:N -> cpu:N`（极小包，必须 Direct）
     - **Mooncake Store L2↔L3**：`cpu:N <-> 远端 Store cpu:N`（READ + WRITE，源/目的均在 Host DRAM，必须 Direct）
   - 结论：**按 `src=cuda:` 区分是否进 Relay（放行 `cuda -> cpu`，继续拦截 `cpu -> cpu` 与非 `WRITE`）**，能干净地把 HiSparse 主 KV 与 Aux / Mooncake Store 流量彻底隔离开。

### 3.4 补充核查：高缓存命中率（如 90% L2/L3 命中）下 Prefill 源地址是否仍为 `cuda:P`？

**结论：是，0%–99% 命中率下 Prefill 发往 Decode 的主 KV 源地址始终在 `cuda:P`，不会是 `cpu:P`。**

原因与源码实证：
1. **计算依赖**：即便 90% 前缀命中 L2 Host HiCache 或 L3 Mooncake Store，Prefill 计算剩余 10% 未命中 token 的 Attention 时，GPU 必须读取前 90% 的历史 KV，因此命中前缀必须先 H2D load-back 到 Prefill GPU 显存。
2. **Prefill PD 注册只含 GPU Pool**：`../sglang/python/sglang/srt/disaggregation/prefill.py:292-294` 仅对 `self.token_to_kv_pool`（GPU VRAM）调用 `get_kv_transfer_buf_infos`，不注册 HiCache `mem_pool_host`；`host_kv_data_ptrs` 全仓仅用于 Decode `host_receive` 路径。
3. **调度与早发路径均以 GPU 驻留为准**：
   - `../sglang/python/sglang/srt/managers/schedule_policy.py:1470-1495`：`req.needs_host_load_back()` 触发 `CacheTransferPhase.LOAD_BACK` 先把 host prefix 回填到 GPU。
   - `../sglang/python/sglang/srt/disaggregation/prefill.py:1472-1482`：`maybe_send_cached_prefix_chunk` 显式只发 `prefix_len - host_hit_length`（已驻留 GPU 部分），host 命中部分等 load-back 并完成 forward 后统一从 GPU `token_to_kv_pool` 发往 Decode。
4. **Prefill 上仅有的 `cpu:N` 源流量**：PD Aux（`cpu -> cpu`）与 Mooncake Store L2↔L3 存取（`mooncake_store.py:747-755` 注册 `mem_pool_host`，`cpu <-> cpu`）。两者本来就在 Host DRAM，走 direct 避免多绕 PCIe 是物理最优。

```
L3 Mooncake Store (cpu) ──(RDMA READ, Direct)──► L2 HiCache Host (cpu:N)
                                                       │ H2D load-back
                                                       ▼
                                                L1 Prefill GPU (cuda:P) ◄─ 算完剩余 10%
                                                       │
                                      100% 全量 KV (cuda:P -> Decode cpu:N) ──► 走 Bridge Relay
```

---

## 4. Starbridge 对 DRAM 的回退机制与冲突分析

核心源码：`src/transport/bridge_transport/bridge_rdma_transport.cpp:563-798`、`src/transport/bridge_transport/bridge_pump.cpp:380-437`、`src/transport/bridge_transport/bridge_cuda_backend.cpp:440-532`。

### 4.1 `selectBridgeLane()` 当前的三道拦截

1. **操作码过滤（`bridge_rdma_transport.cpp:573-578`）**：非 `WRITE` 或 `length == 0` 直接回退 direct（`not_write++`）。Mooncake Store 的 `READ` 拉取自动避开。
2. **第一道 DRAM 门：`cpu -> cpu` 静默回退（`bridge_rdma_transport.cpp:639-651`）**：
   - 当 target `location.starts_with("cpu:")` 且本地源 buffer 也为 `cpu:` / `segments:` 时，设 `context.reason = "cpu_to_cpu"`，`++context.not_cuda`，返回 `false`（且在 `:404` 免打 fallback WARNING）。
   - **评估**：精准过滤了 Aux 和 Mooncake Store 的 DRAM↔DRAM 流量，**应保留**。
3. **第二道 DRAM 门（真正拦死 HiSparse 的点）：强校验 target 必须是 `cuda:N`（`bridge_rdma_transport.cpp:652-660`）**：
   ```cpp
   const int32_t target_rank_index = parseCudaRankIndex(location).value_or(-1);
   if (target_rank_index < 0) {
     context.reason = "target_memory";
     context.error = Status::InvalidArgument("BRIDGE requires cuda:N target");
     ++context.no_target;
     return false;
   }
   ```
   - 由 commit `967a727`（`route bridge relays by CUDA ordinal only and drop BRIDGE_NIC_MATCH_RULE`）引入。
   - HiSparse 主 KV 的 target location 为 `cpu:0` / `cpu:1`，`parseCudaRankIndex` 必返回 `-1`，**导致 100% HiSparse 主 KV 退回 direct RDMA，并每批打印 `stage=target_memory` WARNING**。
4. **第三道门：`src` 必须注册为 `cuda:`（`bridge_rdma_transport.cpp:694-722`）**：
   - Prefill 侧主 KV 在 `cuda:P`，天然通过；Host 源（如 `cpu -> cuda` 或未命中第一道门的 `cpu -> cpu`）在此被安全挡回 direct。

### 4.2 数据面兼容性核查（确认无需大改数据面）
- **一跳（Sender → 本机 Relay Arena）**：`CudaSenderBackend` 只对 `request.source`（Prefill GPU `cuda:P`）做 `cudaMemcpyBatchAsync` D2D 到本机 relay GPU 的显存 arena，**不关心远端 `dst` 是 VRAM 还是 DRAM**。
- **二跳（本机 Relay Arena → Decode 目标）**：`RdmaRelayBackend::resolveRoute()`（`bridge_pump.cpp:412-436`）调 `RdmaTransport::selectDevice(descriptor, destination, 1, buffer_id, device_id)` 取远端 `rkey` 和 `peer_nic_path`，**不检查 `cuda:N`**，对 `cpu:N` 目标 MR 天生能发 RDMA WRITE。
- **Decode 侧启动**：Decode 端依然需要 `BRIDGE_ENABLE=0`（只收不发，无需占 252MB arena）；且即使误开，如果最先注册的是 `cpu:` buffer，`maybeBindBridge()` 只在第一个 `cudaMemoryTypeDevice` buffer 上绑定（索引池仍在 GPU，所以仍建议 Decode 显式 `BRIDGE_ENABLE=0`）。

### 4.3 路由盲区与设计关键点（核心难点）

放开 `dst = cpu:N` 之后，核心问题是：**给定一个 `src = cuda:P`、`dst = cpu:N` 的写请求，如何决定走 direct 还是转发给本机哪一个 relay rank？**

需要区分 Decode 侧两种真实部署形态：

| 场景 | Decode 侧 `--disaggregation-ib-device` 配置 | Decode `target->devices` & `cpu:N` topology | 路由影响 |
|---|---|---|---|
| **场景 A（推荐/主流）** | 按 GPU 1:1 绑定单 NIC（例：rank $r$ 只暴露 `mlx5_r`） | `target->devices` 只有 1 张 NIC（`mlx5_r`），`selectDevice` 唯一选中它 | 目标 rail 唯一确定（`rail(mlx5_r)`），应路由到本机持有该 rail 的 relay rank（若是自己则 direct） |
| **场景 B（未按卡切分 NIC）** | 未配置或所有 rank 暴露全部 8 张 NIC | `discoverCpuTopology` 把同 NUMA 下 4 张 NIC 都列入 `cpu:N` 的 `preferred_hca` | `selectDevice` 会在 4 张 NIC 中随机/轮询；且二跳 `bridge_pump.cpp:415` 再调一次 `selectDevice` **不带 hint**，可能选出与一跳 `source_rail` **不同**的远端 NIC，反而重新跨轨！ |

### 4.4 后续改造需要定案的 3 个决策

1. **放行矩阵**：
   - `cuda -> cuda`：沿用现有逻辑（按 `cuda:N` ordinal 路由，或统一到 rail 路由）；
   - `cuda -> cpu` / `segments`：放行走 Bridge（保留 `WRITE` 限制；可讨论是否加最小 size 阈值，如 `bridge_min_bytes` 或仅依赖 `cpu -> cpu` 过滤）；
   - `cpu -> cpu`、`cpu -> cuda`：继续直接回退 direct（静默，不刷 fallback WARNING）。
2. **`dst = cpu:` 的本机 Relay 选路策略**：
   - **候选 1（按目标 NIC rail 匹配本机 relay）**：用 `target_rail = rail_resolver_->canonicalize(target->devices[device_id].name)` 查本机 `resources_->ownsRail(target_rail)`（命中则 `same_rail` direct），否则查注册表里持有 `target_rail` 的本机 relay rank（注意：`967a727` 后 `Registry::query` 当前是按 `rank_index` 查的，需要确认通过 rail 查 rank 或本地建立 rail→rank 映射）。
   - **候选 2（从目标 `SegmentDesc` 中已注册的 `cuda:D` buffer 反推目标 rank ordinal）**：HiSparse Decode 进程同时注册了 `cuda:D` 的 indexer buffer，但若未来有纯 CPU target（无 GPU buffer）则失效，通用性弱于候选 1；可作为辅助或兜底对比。
3. **二跳 `RdmaRelayBackend::resolveRoute` 的同轨对齐**：
   - 即使一跳正确选了与 `target_rail` 同轨的本机 relay rank，二跳 `bridge_pump.cpp:415` 目前调用 `RdmaTransport::selectDevice(descriptor, destination, 1, buffer_id, device_id)` 时**未传入 `source_rail` 对应的远端 NIC hint**。
   - 在场景 B（Decode 进程暴露多张 NIC）下，二跳必须优先挑与 `source_rail` 同 rail 的远端 `device_id`，才能保证一跳 NVLink + 二跳同轨 RDMA 的端到端拓扑正确性。

---

## 5. 流程图

```mermaid
flowchart LR
    subgraph Prefill["Prefill 节点（Rank P: GPU P / NIC P）"]
        P_AUX["Aux Metadata<br/>cpu:N (~KB)"]
        P_IDX["DSA Indexer / Draft KV<br/>cuda:P (VRAM)"]
        P_KV["主 KV Cache<br/>cuda:P (VRAM, 百MB~GB)"]

        subgraph Relay["本机 Relay Rank D（GPU D / NIC D）"]
            R_ARENA["GPU D Staging Arena<br/>Hop 1 NVLink 接收 / Hop 2 RDMA 发出"]
        end
    end

    subgraph Decode["Decode 节点（Rank D: GPU D / NIC D）"]
        D_AUX["MetadataBuffers<br/>cpu:N (DRAM)"]
        D_IDX["Indexer / Draft Pool<br/>cuda:D (VRAM)"]
        D_KV["HiSparse Host Pool<br/>cpu:0 / cpu:1 (Pinned DRAM)"]
    end

    P_AUX -->|"（1）src=cpu → cpu_to_cpu<br/>原生 RDMA Direct（保持静默直连）"| D_AUX

    P_IDX -->|"（2）cuda:P → cuda:D<br/>NVLink D2D（现已走 Relay）"| R_ARENA
    R_ARENA -->|"NIC D 同轨 RDMA WRITE"| D_IDX

    P_KV -.->|"（3）现状：dst=cpu:N 被 parseCudaRankIndex 拦截<br/>fallback 跨轨 Direct（打 target_memory WARNING）"| D_KV
    P_KV ==>|"（3'）改造后：src=cuda 且 dst=cpu:N<br/>按 target_rail 选本机 Relay → NVLink D2D（同轨则 Direct）"| R_ARENA
    R_ARENA ==>|"NIC D（rail_hint 锁定同轨）RDMA WRITE"| D_KV
```
