# vllm-plugin-FL — 项目交接

> 更新时间：2026-12-23

## Handoff for me

### BW1101 纯环与 RCCL 对齐

- **状态**：已完成
- **目标**：分离 TP8 单次发射与设备通信耗时。
- **当前**：已撤回教程 12 的两次快速发射缓存改动，保留性能对照和原测试入口。
- **时间**：2026-12-21 开始，2026-12-23 结束
- **全部记录**：
- [x] 核对单个 TP8 通信器的设备分配计数，每卡增加 246.92 至 333.05 MiB，不是纯环常驻量，2026-12-23
- [x] 已撤回两次快速发射改动，逐字节核对与缓存前一致，2026-12-21
- [x] 完整 fused 快速发射已合入，七组参考校验和 24 组动态对拍通过，2026-12-21
- [x] 本地教程 12 合入 ring_d 快速发射，七组通过，较原版省 7.04%，2026-12-21
- [x] 两批模型 trace 均为 Ring Simple，32 块每块 256 线程，2026-12-21
- [x] 八卡同场设备时长相差 0.51%，预绑定消除单次调用差距的 88.8%，2026-12-21

### 海光 DSV4 Prefill 的 mHC 接入

- **状态**：已完成
- **目标**：在交付版 plugin-fl 接入 TP8 RS+mHC+AG，验证 1P1D 四档性能。
- **当前**：四档测试完成并恢复原生服务，随后仅本地移除 HCU 旧核。
- **时间**：2026-12-21 开始，2026-12-22 结束
- **全部记录**：
- [x] 本地移除 HCU 旧单核，三段式和纯环通过离线编译及主机分发检查，2026-12-22
- [x] 标准四档各四轮，4096 个请求全部成功，未补测，2026-12-22
- [x] 首轮和补测各 256 请求成功，均值 13725.42 tok/s，原第二轮代理读错误中断，2026-12-22
- [x] 三段式复用交付 GEMM，七组对拍通过，交错量化微测耗时比原 S8 少 31.17%，2026-12-22
- [x] 单分片 16K 两轮 512 请求成功，吞吐比八分片高 0.83%，比原生低 2.85%，2026-12-21
- [x] 交付融合核编译产物确认八分片和单分片分别用 128 和 122 个向量寄存器，2026-12-21
- [x] 单分片和八分片各七组校验通过，单分片融合核单测变慢，交错量化整组变快，2026-12-21
- [x] 核对 GLM 5.2 的 1120 次融合调用，均为普通发射，与 mHC 协作启动不同，2026-12-21
- [x] 普通与协作标记机器码完全一致，后者执行前部分量化核已多约 55 微秒，2026-12-21
- [x] 16 份 trace 逐卡校验，每卡 20 步，AllReduce 从 87 降到 2 次，2026-12-21
- [x] 保留 m17 D 原进程，m16 P 仅关闭融合，移除旧日志目录，2026-12-21
- [x] 关闭融合两轮共 512 请求全部成功，端到端均值与开关证据已核验，2026-12-21
- [x] 完成主线对比和交付版备份，补丁仅应用于 m16，安装路径不变，2026-12-21
- [x] m17 移除旧 native 容器，按文档新建与 m16 同镜像的解码容器，2026-12-21
- [x] 16K 压测 256 请求全部成功，累计 512 次完整分块时无 ring 超时，2026-12-21

### 海光 DSV4 Prefill 的 mHC 融合设计

- **状态**：已完成
- **目标**：核对有无 Indexer 时的 TP8 边界和分片预算。
- **当前**：设计和离线核算完成，未上机验证。
- **时间**：2026-12-18 开始，2026-12-18 结束
- **全部记录**：
- [x] 核对 m16 八卡资源，离线编译六组投影配置，完整融合未实测，2026-12-18
- [x] 四种调用统一为单 kernel 设计，含 Split-K GEMM，尚未上机，2026-12-18
- [x] 精简专题笔记，核对四个原始 kernel 和 9.94% 的估算，2026-12-18
- [x] 设计文档新增四张融合前局部依赖图，离线渲染和节点边数校验通过，2026-12-18
- [x] 核对 20 步共 51960 次启动，每步有 43 处层内和 42 处跨层边界，2026-12-18
- [x] 通信不变且计算按行数缩放时每步估省 61.34 ms，2026-12-18

---

## Handoff for agent

### BW1101 纯环与 RCCL 对齐

- **Agent 做了什么**：核实 m16 DTK RCCL 2.22.3-HEAD:19c80f7，实测环序、grid 和已编译入口复用。仅独立实验，未部署。

#### 详细执行记录（完整保留）

- 2026-12-23 `liuda/bw1100-dpsk-optim/ring-ar/init/rccl-init-bytes.txt` 从 m16 `ring_ar.Q0yZsGa8/init/rccl.*.log` 八卡两次 Init COMPLETE 相减。单个 32 通道 TP8 通信器 rank 0、1–6、7 各增 269.05、333.05、246.92 MiB。used 为设备分配累计口径，含 Ring、Tree 等初始化，不能推导纯 Ring 常驻量或抵掉插件 224 MiB。

- 2026-12-21，按要求反向应用 fused.patch 和 ring_d.patch。教程 12 与 `ring-ar/integrated/before.py` 一致，MD5 `4aba5ca117615507ae8f8bb463df0298`。快速发射仅保留实验记录，后续 kernel 调试使用常规 Triton 入口。

- 2026-12-21，教程 12 MD5 `ec08acc5b582d7648d2f62fa52a266fd`。`_launch` 按 D_ONLY、DUMP 分缓存，调用时刷新权重、状态、流和通信代数。m16 隔离目录 `/workspace/liuda/fuse-bench/fused-check.VSPT44ve/v2/`，本地 `vllm-plugin-FL/liuda/bw1100-dpsk-optim/ring-ar/fused/`。TP8 T8192 BM8/S8，三轮各 50 次取每轮最慢卡中位数再取中位数，fused 1352.80→1193.76 µs，ring_d 1061.92→1064.32 µs。变权重、变地址、切流、切 DUMP、变 repeat 与旧版结果一致。仅单测，未改 m16 原仓库和服务。

- 2026-12-21，本地 FlagTree-ld `python/tutorials/tle/12-intra-node-rs-mhc-prenorm-big-ag.py` MD5 `b70871989892fb15ed4942d474a909e5`，m16 隔离目录 `/workspace/liuda/fuse-bench/ringd-check.CzmZ5GmZ/`。原仓库远端文件未覆盖。TP8 BM8/S8 T8192，HSA_FORCE_FINE_GRAIN_PCIE=1、HSA_NO_SCRATCH_RECLAIM=1，三轮各 50 次取各轮中位数的中位数，旧版 1046.08、新版 972.40、RCCL 942.00 µs。换地址、切流、错位拒绝和变长融合交替通过。只加速 D_ONLY，非固定地址原型；未改模型。证据 `vllm-plugin-FL/liuda/bw1100-dpsk-optim/ring-ar/integrated/`。

- 2026-12-21，`liuda/notes/3-bw1101-ring-d-vs-rccl.md`，本地 `liuda/bw1100-dpsk-optim/ring-ar/`，容器 `/workspace/liuda/fuse-bench/ring_ar.Q0yZsGa8/`。T8192 BF16，八卡每轮最大值中位数。原教程 `_time` 对 RCCL、原 ring_d、预绑定分别 939.76、1040.80、951.04 µs。`align.py` 固定地址并逐次更新 parity 和 fbase，变输入对拍通过。`final/paired.json` 为单独采集的八卡设备时长。公开同版本 RCCL 只作路径参考，未取得 DTK 分支源码。原模型 950.18 µs 与历史单测 1149.4 µs 口径不同。

### 海光 DSV4 Prefill 的 mHC 接入

- **Agent 做了什么**：在 m16 交付版 7d61c6c 上加默认关闭的 HCU 路径，P 用 eager、D 不改，接入前按要求跳过独立八卡复测，采集后用 TP8 分阶段和协作标记定位时序效应，隔离验证单分片及三组 16K 对照，另加 HCU 三段路径，完成 16K 及标准四档端到端测试并恢复原生服务，随后清理本地旧核。

#### 详细执行记录（完整保留）

- 2026-12-22 本地 `liuda/bw1100-dpsk-optim/vllm-1p1d/three-stage-1222/src/` 已移除 HCU 单核和专有调参、缓冲、协作入口。新版插件仅需 VLLM_FL_HYGON_RS_MHC_AG=1，三段式两核和发射函数 AST 未变。三份补丁均验证前向重建和反向检查，`scripts/capture/pair.py` 从 `original/rs_mhc_kernel.py` 加载 S8 对照。历史测量、启动脚本、远端 overlay 和交付版保持原状。m16 临时目录 gfx938 离线编译 7 组均为普通启动，主机模拟涵盖变长与空分片。未部署，未重新跑八卡或端到端。

- 2026-12-22 16:53:08 标准四档结束，1K/4K/16K/64K 总吞吐均值 2881.22/6923.66/13655.36/13272.44 tok/s。16K 对 12 月 21 日原生两轮吞吐 +5.90%，平均 TTFT −11.35%，其余档无同配置原生对照。16 轮 4096 请求无失败无补测，逐轮 token、SHA256 和均值复算通过。本地顶层保留 `benchmark.py` 和原始、汇总 CSV（`raw_runs_20261222_141703.csv`、`summary_20261222_141703.csv`）。`scripts/` 保留 `prefill-m16.sh`、`router-m16.sh` 和 `decode-m17.sh`。P 和 Router 与远端 `bench/` 哈希一致；D 沿用 m17 PID 24，`log/rsmhc-off-1813/decode-m17.sh` 与启动时仅日志路径不同，29 项参数与进程一致。原目录完整归档到 `~/Archives/vllm-plugin-FL/standard-1222-4runs.zip`，126 个文件试解压后逐一校验通过，远端路径不变。`run.log` 已写 RESTORED，m16 原生 P 374811 eager、开关 0、无 overlay，Router 395143 重新注册。三端 HTTP 200，P/D 队列空。

- 2026-12-22 标准 1P1D 启动记录：m16 容器 `/workspace/liuda/dpsk-v4-flash/vllm-1p1d/standard-1222-4runs/`，本地 `liuda/bw1100-dpsk-optim/vllm-1p1d/standard-1222-4runs/`。P 340612 使用已校验 three-stage-1222/overlay，D 仍 m17 PID 24，原生 P/Router 已暂停。`standard.sh` 以容器独立进程 341654 启动，14:17:01 三端就绪，14:17:08 已进入 1K 第 1/4 轮，依次跑 `bench/benchmark.py`，RUNS=4 SKIP_FIRST=0，输入 1024/4096/16384/65536，输出 1024，并发 64，256 请求。看 `run.log`、`bench/bench.log`、`bench/benchmark_results/raw_runs_20261222_141703.csv`，不要重复启动。首个样本 1K 256/256，2853.58 tok/s，14:20:38 进入 1K 第二轮。失败轮独立 retry，全部校验后自动恢复原生 P 与路由，完成标记 `RESTORED`。本地 `follow.py` 成功后调用 `collect.py` 回传校验并打包，两者已归档。

- 2026-12-22 早期 16K 结束状态（后已切换）：`three-stage-1222/restored/` 原生 P 320238、Router 340493，m17 D 24 未重启。P 参数哈希一致，eager、融合开关 0、无 overlay 和 profiler，8 个原生 43 层标记；三端 200，P/D running、waiting 均 0。容器下 `three-stage-1222/artifacts/` 有双端哈希一致的源码包、结果包和合并数据。

- 2026-12-22 `three-stage-1222/bench/benchmark_results/raw_runs_20261222_132752.csv` 首轮成功，第二轮 Router 的 `send_request_to_service` 抛 `httpx.ReadError`，两轮 Router 512 条而 P 511 条，D 剩 1 条 deferred，终止该轮 bench 客户端后 P/D 队列清空。保留 FAILED 行，不重启服务，`retry/benchmark_results/raw_runs_20261222_134203.csv` 仅改 RUNS=1，256/256 成功。三次合计 Router 768、P 767，客户端两次有效各 256/256；代理流式 200 不代表完整生成。`bench/evidence.log` 最后一次周期记录 1504 forwards、127840 次边界、0 ring timeout，非总步数。`audit-retry.json` 和 `SHA256SUMS` 已验。
- 两次有效吞吐 13716.87/13733.96 tok/s，`results.py` 从 4 组原始 CSV 生成 `comparison.json` 和 `results.txt`，16K/1K、并发 64，TP8 eager 无 profiler。三段式均值 13725.42 tok/s，较 12-21 OFF +6.45%，较 S8 +10.48%；平均 TTFT 37961.96 ms，TPOT +4.03%，单轮 P99 TTFT 均值 +4.37%。对照非同日交错，没有独立模型精度评测。源码与结果分别在 `three-stage-hcu.zip`、`three-stage-16k-results.zip`。

- 2026-12-22 `three-stage-1222/`，本地 `liuda/bw1100-dpsk-optim/vllm-1p1d/`，m16 容器 `/workspace/liuda/dpsk-v4-flash/vllm-1p1d/`。保留旧核，新增 RS + post 和 sqrsum 归并 + Sinkhorn + RMSNorm + AG，复用 AITER `mhc_pre_gemm_sqrsum_splitk_kernel` stage 0，T8192 本地 1024 行、16 个 K 分片、前后 BM16 64 CTA、共用一次 epoch。`VLLM_FL_HYGON_RS_MHC_AG=1 VLLM_FL_HYGON_RS_MHC_THREE_STAGE=1`，通过 overlay 指定新代码；原 .pth 不变。`plugin-full.patch` 相对交付 7d61c6c，`three-stage.patch` 相对已有 S8 补丁，`tutorial.patch` 相对 01e9b202 的教程 12。
- `bash run.sh check` 七组均 PASS；`bash run.sh pair` 对拍两版 residual/post/comb/y 超限数全零。`verify.py` 复查 rank0 20 组，三段式 780 次普通发射，无协作；原 S8 协作 20 次。32 次连续均摊，5 轮逐轮取八卡最大再取中位数，三段/S8 单边界 1143.06/1276.03 µs，插入 36 个量化核 3157.65/4587.57 µs。原始文件回传 `micro-raw/`，哈希已校验。

- 2026-12-21 `split1-2016/hcu-codegen.json` 来自 m16 交付插件完整融合核 TTIR 和 AMDGCN，非教程 DUMP 或纯环。S8/S1 的 dot 输出块分别为 64×32 和 16×32，VGPR 128/122，SGPR 均 98，SGPR spill count 42/26，VGPR spill count 均 0，shared 均 4096 B。静态元数据不等于运行时访存或占用率。
- 2026-12-21 `split1-2016/restored/` 已恢复 m16 原生 P 257604、Router 277976，m17 D 仍为 24。P eager 开关 0，无 profiler，8 个原生 43 层标记，三端均 200，P/D 队列全空。切换后端口 30000 和 8000 的 TIME_WAIT 可使临时 bind 报 Errno 98；确认无新监听，待释放后单独执行 `restore.sh`，不要重复停进程。
- 2026-12-21 `split1-2016/bench/benchmark_results/raw_runs_20261221_203338.csv`、`summary_20261221_203338.csv`，两轮各 256/256、16K/1K c64，不抓 trace。m16 P 命令哈希与原生相同，8 worker 均 BM16/S1，隔离副本；m17 D 原 PID 24。平均 12526.25 tok/s、TTFT 46326.51 ms、P99 TTFT 79960.42 ms、TPOT 33.12 ms。S8 基线仅一轮。`results.py` 由三组 CSV、微测与 trace 生成 `results.json`/`results.txt`。超时 0，CSV 和日志 SHA256 校验一致。
- 2026-12-21 `intervals.py` 连续步按相邻 embedding 起点计算，每组 8×19 个间隔。OFF/S8/S1 依次 617.036/644.190/639.123 ms，其中 hc_head 结束至下一 embedding 为 1.327/10.077/10.151 ms。三组步间各 8360 个核且同名计数一致。`native-launches.json` 的 8192 行厂商独立 GEMM 和后处理各 13760 次均普通发射，1024 行按 AITER get_block_info(1024,16384,64) 选 16 分片，拆分 Fuse1/GEMM/Fuse2 未实现。
- 2026-12-21 单分片 64/64 请求采集成功。`split1-2016/trace_ab.py` 按 8×20 步关联真实 HIP API，S1 13600 次全为普通发射，S8 全为协作发射。OFF、S8、S1 整步分别 616.217、634.569、629.469 ms；S1 对 S8 每步 85 处增加 57.426 ms，其他核减少 51.724 ms，净间隙减少 10.801 ms，仍比 OFF 慢 13.252 ms。`trace-comparison.json`、`on/traces` 已校验。
- 2026-12-21 `liuda/bw1100-dpsk-optim/vllm-1p1d/split1-2016/`，m16 容器对应 `/workspace/liuda/dpsk-v4-flash/vllm-1p1d/split1-2016/`。两端教程 12 SHA256 `01e9b202…5559e`，无快速发射缓存。`run.sh check` 7 档各 30 次，`run.sh pair` 实际交付核八卡对照。S1 BM16/普通和 S8 BM8/协作 T8192 连续每次 1854.68/1279.69 µs，交错 36 次 INT8 量化 3871.78/4588.29 µs（32 组均摊，5 轮各取 TP 最大后中位数）。`raw/` 有两份 rank0 交错 trace、八卡原始数据和 `split1.patch`。仅隔离副本修改选择参数与打印标记，未覆盖交付源码。
- 2026-12-21 对照 `liuda/bw1100-glm52-optim/torch_profiler/fuse/fuse.pt.trace.json`，rank0 5 步 Prefill 按 correlation 关联，`rs_norm_ag_kernel` 750 次、`qkv_norm_fp8_ag_kernel` 370 次全部为 `hipModuleLaunchKernel`，协作发射为 0。教程 10 的 `cuda_graph=True` 控制设备端 epoch，不等于教程 12 的 `launch_cooperative_grid=splits > 1`。
- 2026-12-21 `trace-1221-1914/diagnosis/` 下，`phase.sh` 同进程 8 卡 17 阶段，真实 ring 无超时，最终输出有限。每三核 Event 时间按卡取中位数再取中位数，普通标记 168.01 µs，IPC 映射 167.88，反复协作标记 278.27，真实 ring 278.43，每组后同步读回 167.90。单卡共用服务进程时的独立探针未复现，不外推到全部环境。
- 2026-12-22 本地 `liuda/bw1100-dpsk-optim/vllm-1p1d/` 已整理，远端原路径不变。旧目录 rsmhc-off-1813、rsmhc-1753、split1-2016 分别对应 plugin-fl-flaggems-first-benchmark、rsmhc-fuse-first-benchmark、rsmhc-split1-benchmark。脚本在各自 `scripts/`，三阶段源码在 `three-stage-1222/src/`，跑分输入在 `data/bench` 与 `data/retry`。24 份模型 trace 校验通过，离线复算一致。`diagnosis/schedule.py` 为本地四组版，原始 `ordering/` 是历史 12 组；原版脚本在 `.history/trace-1221-1914/diagnosis/original/`。
- 2026-12-22 仅本地：`three-stage-1222/src/` 的 Stage 3 改名为 `mhc_pre_norm_ag_ring_kernel`，插件、教程及三份补丁同步。`scripts/verify.py` 兼容旧 trace；补丁复原和新旧名离线验证通过。未部署，历史文件与远端仍用旧名。
- 2026-12-22 协作启动定位短文 `liuda/notes/4-bw1101-mhc-cooperative-launch.md`，含两组模型 trace、同机器码标记前后对照、CPU/GPU 时间点和单分片复核。
- 2026-12-21 `trace-1221-1914/diagnosis/marker-launch.json` 对照 m16 两份 mark.hsaco 逐字节相同，2 VGPR、10 SGPR、0 B shared。rank0 NC 第 7 组第 16 个量化核在后标记协作 API 返回后开始，早于标记 GPU 开始 1.856 ms 结束。排除二者同时执行争抢寄存器的解释，未确认 DTK 内部调度机制。
- `ordering/` 中 `schedule.sh` 对照同一无通信标记，前后普通 170.83 µs，仅前协作 169.30，仅后协作 240.34，后协作前先等流 170.42，同步代价不在窗口内。rank0 不插 Event 另抓 trace，后标记 API 返回后才开始的宽 4096/256 量化分别多 54.56/56.32 µs，调换顺序受影响的核改变。`summarize.py` 复算 `diagnosis.json`，真实 8×20 步前 42 层 FFN 26 核合计每层 +559.77 µs，末层最后一次协作发射后 +8.36 µs。未证明其解释所有额外耗时，不能直接禁用 Split-K 跨块等待所需的协作启动。
- `diagnosis/restore-off.sh` 恢复 `diagnosis/restored/`，m16 P 152777 eager、开关 0、无 profiler、argv 哈希一致，Router 173237 重新注册，m17 D 原 PID 24。三端均 200，P/D running、waiting 均 0，未改服务源码和 .pth。

- 2026-12-21 开关各 64/64 请求成功，off/on/traces 各 8 份 SHA256 一致，每卡 20 步。`analyze.py`、`compare.py`、`details.py` 产出 `comparison.json`、`details.json`。embedding 到 hc_head，8 卡逐步等权，ON−OFF 每步 ms：85 处 -48.917，末层 AG +1.847，其余 kernel +53.928，净间隔 +11.495，合计 +18.352。同名量化算子 236 次不变，多 10.21 ms。CPU item 等待与 GPU 重叠，不可加总。未归因到底层原因。`restore/` 已恢复 m16 P eager 开关 0，无 profiler 路由，D 和代理正常。

- 2026-12-21 采集路径：容器 `/workspace/liuda/dpsk-v4-flash/vllm-1p1d/trace-1221-1914/`，本地 `liuda/bw1100-dpsk-optim/vllm-1p1d/trace-1221-1914/`。复用 m17 D，m16 P 维持 eager，`off` 和 `on` 各 64 请求、并发 64、16K/1K。`capture.sh` 用 worker CPU+GPU、record_shapes、delay_iterations=13、max_iterations=20；无 warmup/wait 时 active_iterations 单独设置不能限步。`switch.sh` 切组及恢复，无负载时才停止指定实例。OFF 的 start_profile 返回 200。

- 2026-12-21 关闭融合 `benchmark_results/raw_runs_20261221_181907.csv`：12890.64、12897.92 tok/s，均值 12894.28 tok/s，TTFT 43880.79 ms、TPOT 33.23 ms。相同 P 命令、D 进程及流量参数，开启一轮相比关闭均值吞吐 -3.65%，TTFT +7.13%。P 主进程开关为 0，8 个 worker 均记录原版 43 层，安装与调用日志为 0。两份 CSV 和 bench.log 校验一致，本地 `liuda/bw1100-dpsk-optim/vllm-1p1d/rsmhc-off-1813/comparison.json`。未做精度评测或性能归因。

- 2026-12-21 关闭融合的对照轮：远端 `log/rsmhc-1753/` 已按要求删除，历史 CSV 与本地补丁保留。新目录 `log/rsmhc-off-1813/`，m17 PID 24 保留，decode.log 移入新目录，起点见 decode.start-offset。m16 P 启动命令哈希与上轮相同，进程环境 `VLLM_FL_HYGON_RS_MHC_AG=0`。远端 benchmark.py 只留 16K，RUNS=2、SKIP_FIRST=0。

- 2026-12-21 `benchmark_results/raw_runs_20261221_180350.csv`，m16 P eager + m17 D，256/256，358.72 s，总 12423.36 tok/s，输出 730.79 tok/s，平均 TTFT 47007.45 ms、TPOT 33.11 ms。TP0 日志累计 512 次完整 forward、43520 次调用、0 超时，含启动。与 12-15 m6 D、P 非 eager 的历史轮相比总吞吐低 3.79%，不能归因于融合。原始及汇总 CSV 和 bench.log 回传 SHA256 一致。`import_utils.py:408` 可选 DeepGEMM 警告不代表服务退出。

- 上机见 `liuda/bw1100-dpsk-optim/0-bw1100-mechine-usage.md`。m6 被 SGLang 占用，D 改 m17，旧 `liuda-dpsk-vllm-native` 已 stop+rm。两端 `liuda-dpsk-vllm` 同镜像 51702a98c5a7，`/public-flash:/workspace`，不挂 `/work` 或模型目录。模型在 `/workspace/models-share/DeepSeek-V4-Flash-0731-W8A8-INT8`。
- m16 直连及代理 fetch 失败，本地中转 git bundle 后在 `/workspace/liuda/vllm-plugin-FL` fetch，工作树仍 dbfe3be。相对 upstream/main 7f0e595，交付版两个 Hygon 目录新增 235 文件，未切主线。运行仓库 `/opt/flagos-bw1100/sources/vllm-plugin-FL`，备份 `/workspace/liuda/dpsk-v4-flash/backup-rsmhc-20261221-174903.WciD/` 含仓库、原脚本和 .pth，SHA256SUMS 校验通过。
- 运行目录 `/workspace/liuda/dpsk-v4-flash/vllm-1p1d`，脚本和日志 `log/rsmhc-1753/`。m17 用 decode-m17.sh，m16 用 prefill-m16.sh、router-m16.sh、bench-m16.sh --input-lens 16384；原 benchmark.py 默认仅 16384/1024/c64/n256。补丁 `plugin.patch` 反向检查通过，本地副本 `liuda/bw1100-dpsk-optim/vllm-1p1d/rsmhc-1753/`。新启动设 `VLLM_FL_HYGON_RS_MHC_AG=0` 可禁用。首版仅 T=8192，BM8/S8，每步 43+42 处，保留末层 MoE AR 和最后一次四路汇集，按交付版 RMSNorm 进行 BF16 舍入。此前 torch eager 单测不是交付基线。

### 海光 DSV4 Prefill 的 mHC 融合设计

- **Agent 做了什么**：比对 HTML 和同目录原始 rank 0 trace 的 kernel 名与时长，核对 1700 个不重叠窗口，写入 `liuda/bw1100-dpsk-optim/1-rs+mhc+ag-kernel-fuse.md:1`。

#### 详细执行记录（完整保留）

- `liuda/notes/2-dpsk4flash-optim-bw1100.md:223` 记录 m16 的 HIP、KFD、rocminfo 和六组离线编译结果。`liuda-dpsk-vllm` 中 Triton 3.5.0，gfx938。仅 GEMM + 平方和，64×32×32、4 份 K、4 wave 为 53 VGPR、11 SGPR、4 KiB LDS。未验证融合后的驻留和耗时。

- `liuda/notes/2-dpsk4flash-optim-bw1100.md` 以一次启动完成 RS、post、GEMM 与平方和、pre_norm、AG。1700 组原始 kernel 序列与 wrapper 输入形状和类型一致。9.94% 仍是分片估算。

- `liuda/notes/2-dpsk4flash-optim-bw1100.md:1` 原列出两端融合与独立 GEMM 的分工（已由单 kernel 方案取代），从 1700 处原始耗时复算分片收益，四张 Mermaid 图未改。

- `liuda/bw1100-dpsk-optim/mhc-kernel-graphs/index.html` 含 F0 的 L3、L4 层内图和 L2→L3、L3→L4 跨层图，图中长符号缩写，展开表格可查原名。Chrome 离线核对四图节点、边和标签宽度。

- `liuda/bw1100-dpsk-optim/vllm-1p1d/plugin-fl+flaggems/dsv4-prefill-kernels.html:16`，GPU0 stream 101，T=8192。每步排除 embedding、末层 MoE 的 AR 和 21 次索引 AG。只汇集单路 BF16，四路状态本地跨层传递。原窗口均值 1774.93 µs，旧 mHC 合计 70.10 ms/步。计时与预算见设计第 4 节。
- 本地 checkout 缺少图中 hygon 模型源码。部署侧须核实关闭 TP 归约位置、末层四路状态旁路和小分片 pre_norm 分派。没有运行设备测试。
