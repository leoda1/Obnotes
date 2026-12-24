# Starbridge Profiling & Metrics 接入文档

## 1. 架构与数据流

监控数据分两条路径汇聚到 SGLang 现有的 `/metrics`（`prometheus_client` 多进程存储）：

1. **引擎内部指标（`sglang:transfer_engine_*`）**：Starbridge 在 C++ 侧采集传输、路由、relay、lane、NIC 状态；SGLang 在 `log_stats()` 周期调用 `get_metrics_snapshot()` 拉取自描述的 `metrics` 列表，动态注册/更新 Prometheus Counter 与 Gauge。Starbridge 后续增删指标，SGLang 侧无需改动。
2. **调用侧 batch 指标（`sglang:transfer_batch_*`）**：SGLang 在 `mooncake/conn.py` 包裹 `batch_transfer_sync` 调用，通过 `BatchTransferMetrics` 直接向 Prometheus 上报单次同步调用的 slice 数、字节数、耗时与有效带宽（仅 Prefill 侧上报）。

```text
Starbridge C++ (metrics_enabled_ 门控)          SGLang conn.py (BatchTransferMetrics, Prefill)
  │ get_metrics_snapshot() -> {backend, metrics[]}                │
  ▼                                                               │
SGLang SchedulerMetricsCollector                                  │
  │ 动态创建/更新 Counter & Gauge (sglang:transfer_engine_*)        │ sglang:transfer_batch_*
  ▼                                                               ▼
prometheus_client 多进程存储 (MultiProcessCollector) ──> /metrics ──> Prometheus ──> Grafana
```

关键行为约定：

- **门控开销**：热路径上的 lane 积分与峰值采样受 `metrics_enabled_` 原子开关门控（默认关闭）。仅在调用 `enable_metrics()` 后开启；关闭时热路径只有一次 `relaxed` 原子读。
- **采集时机**：由 SGLang `log_stats()` 触发（Decode 默认每 40 次迭代，空闲默认每 30 秒）。Prometheus 抓取 `/metrics` 只读内存/多进程存储，不回调引擎，也不阻塞 GPU。
- **兼容性**：
  - 不支持 `enable_metrics` / `get_metrics_snapshot` 的旧引擎或 TENT 会自动跳过引擎指标采集（调用侧 `transfer_batch_*` 仍可独立工作）。
  - 本补丁**仅消费自描述 `snapshot["metrics"]` 协议**，不再兼容旧版扁平字典格式的 Starbridge（如 `origin/main@6750058`）；若引擎版本不匹配，SGLang 会静默跳过、`transfer_engine_*` 计数为 0。
- **指标命名与多进程语义**：引擎指标统一加前缀 `sglang:transfer_engine_<name>`，自动附加 `backend`、`model_name`、`engine_type` 和 rank 标签；多进程模式下 Counter 按标签累加，Gauge 使用 `multiprocess_mode="mostrecent"`。某次快照中消失的 Gauge label 组合会自动归零。
- **延迟口径**：引擎级 `duration_seconds_total` 统计单个引擎 batch 从提交到完成的耗时（不含 SGLang 排队），用于算平均 batch 延迟；调用级延迟与 p50/p95/p99 看 `transfer_batch_*` Histogram。

---

## 2. 接入步骤

### 2.1 前置：Starbridge 版本与构建要求

引擎侧需包含自描述 `metrics[]` 协议与 `metrics_enabled_` 门控（提交 `c2ddad4`，当前位于 `Infrawaves/Starbridge` 的 `support_hbm_to_dram` 分支，合并进 `main` 后直接拉 `main` 即可）：

- 必须启用 CUDA 构建（`-DUSE_CUDA=ON`），否则 `BridgeRdmaTransport` 相关的 `allocated_bytes`、`route_*`、`relay_*`、`lane_*` 指标不会导出。
- 需确保 SGLang 进程实际加载的是该版本编译出的 `bridge_transfer`（可通过 `mooncake` 软链指向 `build/python/bridge_transfer` 或替换安装路径）。

### 2.2 应用 SGLang 补丁

基于 SGLang `v1.0.0`（commit `168f85b3a1d85935da845cef2dd7fdd777329db1`）。完整补丁已内嵌在本文[附录 A](#附录-a完整-sglang-补丁sglang-dynamic-transfer-metricspatch)（本机工作区路径为 `Starbridge/liuda/hisparse-support/sglang-dynamic-transfer-metrics.patch`，该路径在 `.gitignore` 中被忽略，未随 Git 跟踪）。

将附录 A 内容保存为 `sglang-dynamic-transfer-metrics.patch` 后，在 SGLang 仓库根目录执行：

```bash
git apply --check sglang-dynamic-transfer-metrics.patch
git apply --index sglang-dynamic-transfer-metrics.patch
```

补丁涉及 4 个文件（均位于 `python/sglang/srt/`）：

| 文件 | 作用 |
| ---- | ---- |
| `distributed/device_communicators/mooncake_transfer_engine.py` | 根据 `get_observability().enable_metrics` 调用引擎 `enable_metrics()`，暴露 `get_metrics_snapshot()` |
| `observability/metrics_collector.py` | 在 `log_stats()` 中拉取快照，遍历 `snapshot["metrics"]` 动态创建并更新 Counter/Gauge |
| `disaggregation/mooncake/conn.py` | Prefill 侧初始化 `BatchTransferMetrics`，在 `batch_transfer_sync` 前后记录 slice、bytes、duration、bandwidth |
| `disaggregation/mooncake/metrics.py` | 定义 `BatchTransferMetrics` Histogram/Counter |

### 2.3 启动参数

Prefill 与 Decode 启动时均加上：

```bash
--disaggregation-transfer-backend mooncake \
--enable-metrics --enable-metrics-for-all-schedulers
```

- Prefill 按需设置 `BRIDGE_ENABLE=1`；Decode 通常设 `BRIDGE_ENABLE=0`（关闭 relay 仍正常上报 direct 与引擎基础指标）。
- `--enable-metrics-for-all-schedulers` 必须开启，否则非 rank0 的调度器进程不会上报指标。

### 2.4 验证 `/metrics`

服务启动并触发至少一次 `log_stats()`（或发一条短请求）后，在 P/D 节点分别确认指标已暴露：

```bash
# P / D 节点均应 > 0（若为 0，优先核对 Starbridge 是否包含 c2ddad4 及是否触发过 log_stats）
curl -s http://<ip>:<port>/metrics | grep -c '^sglang:transfer_engine_'

# Prefill 节点完成至少一次传输后应 > 0（Decode 侧无此指标）
curl -s http://<prefill_ip>:<port>/metrics | grep -c '^sglang:transfer_batch_'
```

---

## 3. 快照协议与指标清单

### 3.1 `get_metrics_snapshot()` 返回结构

引擎返回 Python `dict`，核心结构为 `backend` + 自描述列表 `metrics`：

```json
{
  "backend": "starbridge",
  "metrics": [
    {
      "name": "completed_batches_total",
      "kind": "counter",
      "help": "Transfer engine cumulative completed_batches.",
      "labels": {},
      "value": 10.0
    },
    {
      "name": "registered_bytes",
      "kind": "gauge",
      "help": "Registered memory bytes (may include engine-owned allocations).",
      "labels": {"location": "cuda:0"},
      "value": 1073741824.0
    },
    {
      "name": "lane_slot_seconds_total",
      "kind": "counter",
      "help": "Cumulative time-weighted relay lane slot occupancy (slot-seconds).",
      "labels": {"gpu": "0", "lane": "0", "state": "rdma_pending"},
      "value": 1.25
    },
    {
      "name": "lane_slots_peak",
      "kind": "gauge",
      "help": "Peak relay lane slot count since last snapshot.",
      "labels": {"gpu": "0", "lane": "0", "state": "rdma_pending"},
      "value": 4.0
    },
    {
      "name": "nic_inflight_bytes",
      "kind": "gauge",
      "help": "NIC inflight_bytes.",
      "labels": {"nic": "mlx5_bond_1"},
      "value": 65536.0
    }
  ]
}
```

每条记录字段约定：

- `name`：指标后缀，SGLang 导出为 `sglang:transfer_engine_<name>`（Counter 建议以 `_total` 结尾）
- `kind`：`"counter"` 或 `"gauge"`；Counter 传单调累计值，SGLang 侧自动按差值 `inc(delta)`
- `help`：Prometheus HELP 文本
- `labels`：附加标签字典（如 `location`、`gpu`、`lane`、`state`、`nic`），与基础标签合并
- `value`：数值（float）

### 3.2 引擎指标清单（`sglang:transfer_engine_*`）

| 指标后缀 | 类型 | 附加标签 | 含义 |
| -------- | ---- | -------- | ---- |
| `completed_batches_total` / `failed_batches_total` / `timed_out_batches_total` | Counter | — | 成功、失败、超时 batch 数（失败不含超时） |
| `completed_bytes_total` / `duration_seconds_total` | Counter | — | 成功 batch 的总字节数（B）与总耗时（s） |
| `registered_bytes` / `allocated_bytes` | Gauge | `location` | 注册内存与 relay GPU staging arena 占用（B） |
| `route_bridge_bytes_total` / `route_direct_bytes_total` | Counter | — | 路由分流给 relay、direct 的字节数 |
| `skip_not_write_total` / `skip_not_cuda_total` | Counter | — | 非 WRITE/空请求、非 CUDA 源地址的 task 数 |
| `skip_no_target_total` / `skip_no_device_total` | Counter | — | 目标元数据无效、无可用设备的 task 数 |
| `skip_same_rail_total` / `skip_no_relay_total` | Counter | — | 同轨直连分类、无匹配 relay 的 task 数 |
| `relay_ready_bytes_total` / `relay_submitted_bytes_total` / `relay_completed_bytes_total` | Counter | — | relay 就绪、提交 RDMA、完成三个阶段的字节数 |
| `relay_limit_blocked_total` | Counter | — | 因在途上限受阻的 piece 数（同 lane/sequence 去重） |
| `relay_inflight_bytes` / `relay_inflight` | Gauge | `gpu` | relay 当前在途字节数、piece 数 |
| `relay_limit` / `relay_high_watermark` | Gauge | `gpu` | 在途 piece 上限、生命周期内最高水位 |
| `lane_slot_seconds_total` | Counter | `gpu, lane, state` | `cuda_pending`/`rdma_pending` 的时间加权占用积分（slot·s），除以 `lane_active_seconds_total` 得活跃期平均占用槽数 |
| `lane_active_seconds_total` | Counter | `gpu, lane, state` | `cuda_pending`/`rdma_pending` > 0 的累计活跃时间（s），`rate(...[1m])` 即 lane 活跃时间占比 |
| `lane_slots_peak` | Gauge | `gpu, lane, state` | 两次快照之间 `cuda_pending`/`rdma_pending` 的最大占用槽数，每次快照读取后原子清零 |
| `lane_slots` | Gauge | `gpu, lane, state` | 快照采样瞬时各 lane 的 `empty`/`cuda_pending`/`rdma_pending` 槽数 |
| `nic_inflight_bytes` / `nic_bandwidth_bytes_per_second` | Gauge | `nic` | 本进程各 NIC 当前在途字节、平滑带宽（B/s） |

### 3.3 调用侧 Batch 指标清单（`sglang:transfer_batch_*`，仅 Prefill）

由 `BatchTransferMetrics` 在每次 `batch_transfer_sync` 返回时直接写入 Prometheus。基础标签为 `model_name`、`engine_type="prefill"`、`tp_rank`、`pp_rank`、`cp_rank`、`dp_rank`（含 `extra_metric_labels`），附加 `path` 标签：

| 指标名 | 类型 | 附加标签 | 含义 |
| ------ | ---- | -------- | ---- |
| `sglang:transfer_batch_calls_total` | Counter | `path, outcome` | 同步调用返回次数（`outcome` 为 `ok` / `failed`，含异常） |
| `sglang:transfer_batch_slices` | Histogram | `path` | 单次调用的地址条数（含失败调用） |
| `sglang:transfer_batch_bytes` | Histogram | `path` | 单次调用请求的 payload 字节数（含失败调用） |
| `sglang:transfer_batch_duration_seconds` | Histogram | `path` | 成功调用耗时（s，不含地址准备与 metrics 开销） |
| `sglang:transfer_batch_bandwidth_bytes_per_second` | Histogram | `path` | 单次成功调用的有效带宽（`bytes / duration`，非网卡聚合吞吐） |

`path` 标签常见取值：`_transfer_data/kv_per_layer`、`_transfer_data/kv_all_layers`、`_transfer_data/kv_chunked`、`_transfer_data/state_per_layer`、`_transfer_data/state_all_layers`、`_transfer_data/state_chunked`、`_transfer_data/staging`、`_transfer_data/aux_or_state`、`process_layer_tp_aware`。

### 3.4 口径注意事项

- **内存不可相加**：`registered_bytes` 与 `allocated_bytes` 可能重叠。
- **流量不可相加**：`relay_ready/submitted/completed_bytes_total` 是同一份流量在不同阶段的计数；sender 侧完成量与 relay 侧转发量也不能相加。
- **Lane 占用优先看活跃期平均与峰值**：高速 RDMA（如 400G RoCE）排空单个 lane 常在亚毫秒级，瞬时采样 `lane_slots` 容易漏掉突发；直接对 `lane_slot_seconds_total` 做 `rate` 会被空闲时间稀释。看真实负载应使用 `rate(lane_slot_seconds_total[1m]) / rate(lane_active_seconds_total[1m])`（剔除空闲时间的活跃期平均占用槽数）、`rate(lane_active_seconds_total[1m])`（活跃时间占比）与 `lane_slots_peak`（窗口峰值）。
- **多机区分**：Prometheus 抓取配置需保留 `instance` 标签，避免不同节点的同名 rank 混叠。

---

## 4. Grafana 面板接入

> 本节仅导出 Starbridge 引擎 + SGLang Batch 传输的 21 张面板，不含宿主机 RoCE PFC / PCIe / DRAM exporter 面板。

### 4.1 导出面板 JSON

获取 `transfer_dashboard.py`：来源仓库为 `https://github.com/leoda1/PTD` 的 `src/transfer_dashboard.py`（注意：需包含 4 张 Lane Slots 面板的最新版本；若该改动尚未推送至远端 `main`，请直接取最新工作区文件）。

将 `transfer_dashboard.py` 与下方 `export_dashboard.py` 放在同一目录，直接用 Python 3 运行（无第三方依赖）：

```python
"""生成可导入 Grafana 的 Starbridge 传输面板：python3 export_dashboard.py"""
import json

from transfer_dashboard import append_engine_panels, append_batch_panels

DS = {"type": "prometheus", "uid": "${DS}"}
dashboard = {
    "title": "Starbridge Transfer",
    "uid": "starbridge-transfer",
    "refresh": "10s",
    "time": {"from": "now-30m", "to": "now"},
    "templating": {"list": [
        {"name": "DS", "label": "Prometheus", "type": "datasource", "query": "prometheus"},
    ]},
    "panels": [],
}


def panel(title, unit, queries, description=""):
    index = len(dashboard["panels"])
    dashboard["panels"].append({
        "id": index + 1, "type": "timeseries", "title": title,
        "description": description, "datasource": DS,
        "gridPos": {"x": (index % 2) * 12, "y": (index // 2) * 8, "w": 12, "h": 8},
        "fieldConfig": {"defaults": {"unit": unit, "min": 0}, "overrides": []},
        "options": {"legend": {"displayMode": "table", "placement": "bottom",
                               "calcs": ["lastNotNull", "max", "mean"]}},
        "targets": [{"refId": chr(65 + i), "datasource": DS,
                     "expr": expr, "legendFormat": legend}
                    for i, (expr, legend) in enumerate(queries)],
    })


append_engine_panels(panel, "sglang")
append_batch_panels(dashboard, panel, "sglang")
for var in dashboard["templating"]["list"]:
    if var["name"] == "batch_path":
        var["datasource"] = DS

with open("starbridge-dashboard.json", "w") as f:
    json.dump(dashboard, f, indent=1)
print(f"写出 starbridge-dashboard.json，共 {len(dashboard['panels'])} 个面板")
```

执行：

```bash
python3 export_dashboard.py
```

输出 `共 21 个面板`（17 张引擎面板 + 4 张 Batch 面板）并生成 `starbridge-dashboard.json`。

### 4.2 导入 Grafana

- **UI 导入**：Dashboards → New → Import → 上传 `starbridge-dashboard.json` → 在左上角下拉框选择目标 Prometheus 数据源。
- **API 导入**：

```bash
python3 -c 'import json; print(json.dumps({"dashboard": json.load(open("starbridge-dashboard.json")), "overwrite": True}))' \
  | curl -s -X POST -H "Content-Type: application/json" -u admin:admin \
    --data-binary @- http://127.0.0.1:3000/api/dashboards/db
```

### 4.3 面板一览（共 21 张）

图例按进程（rank）展开，引擎面板格式为 `backend instance engine_type tp= pp=` + 面板特有标签；Batch 面板额外带 `cp=`、`dp=` 与 `path`。

| # | 面板 | 观测目标 |
| - | ---- | -------- |
| 1 | Engine Completed Throughput | 每秒完成字节速率；含同角色所有 rank 的 `total` 汇总 |
| 2 | Engine Completed Bytes | 累计完成字节数 |
| 3 | Mean Successful Batch Latency | 成功 batch 从提交到完成的平均耗时（ms） |
| 4 | Batch Completion and Failure Rates | 成功、失败、超时 batch 速率（正常情况下后两条为 0） |
| 5 | Mean Successful Batch Size | 平均单次成功 batch 大小 |
| 6 | Registered and Allocated Memory | 每 rank 注册显存与 Starbridge relay arena 占用 |
| 7 | Starbridge Route Bytes per Second | Prefill 走 bridge（relay）与 direct 的字节速率 |
| 8 | Starbridge Relay Stage Bytes per Second | relay ready / submitted / completed 三个阶段的速率 |
| 9 | Starbridge Relay Inflight Bytes | relay 当前在途字节数 |
| 10 | Starbridge Relay Occupancy and Limit | relay 在途 piece 数、上限与历史最高水位 |
| 11 | Starbridge Lane Slots (Active Avg Occupancy) | 活跃传输期间平均占用槽数（`rate(lane_slot_seconds_total[1m]) / rate(lane_active_seconds_total[1m])`），剔除空闲时间 |
| 12 | Starbridge Lane Active Ratio | lane 处于活跃状态（有 pending slot）的时间占比（`rate(lane_active_seconds_total[1m])`） |
| 13 | Starbridge Lane Slots (Interval Peak) | 采样窗口内每条 lane 最大占用槽数（`lane_slots_peak`） |
| 14 | Starbridge Lane Slots (Instantaneous) | 采样瞬时每条 lane 的 `empty`/`cuda_pending`/`rdma_pending` 槽数 |
| 15 | Starbridge Relay Skip and Limit Rates | 未走 relay 的各类原因与受限速率（`skip_same_rail` 为正常同轨直连） |
| 16 | NIC Inflight Bytes | 各 NIC 当前在途字节 |
| 17 | NIC Reported Bandwidth | 各 NIC 引擎估算的平滑带宽（Gauge，勿套 `rate()`） |
| 18 | [Batch] Slices | Prefill `batch_transfer_sync` 地址条数的均值与 p50/p95/p99 |
| 19 | [Batch] Bytes | Prefill `batch_transfer_sync` 请求字节数的均值与 p50/p95/p99 |
| 20 | [Batch] Call Latency | Prefill `batch_transfer_sync` 成功调用耗时的均值与 p50/p95/p99 |
| 21 | [Batch] Effective Bandwidth | Prefill `batch_transfer_sync` 单次有效带宽的均值与 p50/p95/p99；顶部 `Batch Path` 可按路径筛选 |

---

## 附录 A：完整 SGLang 补丁（`sglang-dynamic-transfer-metrics.patch`）

基线：SGLang `v1.0.0`（`168f85b3a1d85935da845cef2dd7fdd777329db1`）。将下方代码块原样保存为 `sglang-dynamic-transfer-metrics.patch` 即可使用 `git apply`。

```diff
diff --git a/python/sglang/srt/disaggregation/mooncake/conn.py b/python/sglang/srt/disaggregation/mooncake/conn.py
index d99ea74..544d845 100644
--- a/python/sglang/srt/disaggregation/mooncake/conn.py
+++ b/python/sglang/srt/disaggregation/mooncake/conn.py
@@ -298,6 +298,21 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
         super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
         self.init_engine()
         self.register_buffer_to_engine()
+        self._batch_metrics = None
+        if get_observability().enable_metrics and disaggregation_mode == DisaggregationMode.PREFILL:
+            from sglang.srt.disaggregation.mooncake.metrics import get_batch_metrics
+            from sglang.srt.runtime_context import get_serving
+
+            labels = {
+                **(get_observability().extra_metric_labels or {}),
+                "model_name": get_serving().served_model_name,
+                "engine_type": "prefill",
+                "tp_rank": args.engine_rank,
+                "pp_rank": self.pp_rank,
+                "cp_rank": self.attn_cp_rank,
+                "dp_rank": self.system_dp_rank,
+            }
+            self._batch_metrics = get_batch_metrics(tuple(labels.items()))
         self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
         self.max_transfer_batch_indices = (
             envs.SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES.get()
@@ -839,7 +854,7 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
                 )
                 for src_idx, dst_idx in pairs
             ]
-        ret = self._transfer_data(mooncake_session_id, transfer_blocks)
+        ret = self._transfer_data(mooncake_session_id, transfer_blocks, kind="staging")
         if ret != 0:
             raise RuntimeError(
                 f"[Staging] Bulk RDMA transfer failed with ret={ret}. "
@@ -849,13 +864,27 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
             )
         return ret
 
-    def _transfer_data(self, mooncake_session_id, transfer_blocks):
+    def _timed_batch_transfer(self, path, session, src, dst, lengths, intent):
+        metrics = self._batch_metrics
+        if metrics is None:
+            return self.engine.batch_transfer_sync(session, src, dst, lengths, intent)
+        size = sum(lengths)
+        result = None
+        start = time.perf_counter_ns()
+        try:
+            result = self.engine.batch_transfer_sync(session, src, dst, lengths, intent)
+            return result
+        finally:
+            metrics.observe(path, len(lengths), size, time.perf_counter_ns() - start, result == 0)
+
+    def _transfer_data(self, mooncake_session_id, transfer_blocks, *, kind="aux_or_state"):
         if not transfer_blocks:
             return 0
 
         src_addrs, dst_addrs, lengths = zip(*transfer_blocks)
         # The decode side is blocked on this KV, so it rides the foreground lane.
-        return self.engine.batch_transfer_sync(
+        return self._timed_batch_transfer(
+            f"_transfer_data/{kind}",
             mooncake_session_id,
             list(src_addrs),
             list(dst_addrs),
@@ -1241,6 +1270,7 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
         even on a non-MLA backend, for K-only state buffers (e.g. MiniMax sparse
         index) whose per-layer list must not be half-split into K/V.
         """
+        kind = "kv" if state_type is None else "state"
         # Host and device buffers may use different destination page spaces.
         # Build both transfer plans once, then select per destination buffer.
         prefill_kv_blocks, dst_kv_blocks = group_concurrent_contiguous(
@@ -1393,14 +1423,14 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
         # Worker function for processing a single layer
         def process_layer(src_ptr: int, dst_ptr: int, item_len: int) -> int:
             transfer_blocks = set_transfer_blocks(src_ptr, dst_ptr, item_len)
-            return self._transfer_data(mooncake_session_id, transfer_blocks)
+            return self._transfer_data(mooncake_session_id, transfer_blocks, kind=f"{kind}_per_layer")
 
         # Worker function for processing all layers in a batch
         def process_layers(layers_params: List[Tuple[int, int, int]]) -> int:
             transfer_blocks = []
             for src_ptr, dst_ptr, item_len in layers_params:
                 transfer_blocks.extend(set_transfer_blocks(src_ptr, dst_ptr, item_len))
-            return self._transfer_data(mooncake_session_id, transfer_blocks)
+            return self._transfer_data(mooncake_session_id, transfer_blocks, kind=f"{kind}_all_layers")
 
         if (
             self.enable_custom_mem_pool
@@ -1448,7 +1478,7 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
                         dst_addr = dst_ptr + int(decode_index[0]) * item_len
                         length = item_len * len(prefill_index)
                         transfer_blocks.append((src_addr, dst_addr, length))
-                return self._transfer_data(mooncake_session_id, transfer_blocks)
+                return self._transfer_data(mooncake_session_id, transfer_blocks, kind=f"{kind}_chunked")
 
             for start in range(
                 0,
@@ -2084,7 +2114,8 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
             dst_addr_list = dst_slice_addrs.reshape(-1).tolist()
             total_slices = len(src_addr_list)
             length_list = [heads_bytes_per_token_to_send] * total_slices
-            return self.engine.batch_transfer_sync(
+            return self._timed_batch_transfer(
+                "process_layer_tp_aware",
                 mooncake_session_id,
                 src_addr_list,
                 dst_addr_list,
diff --git a/python/sglang/srt/disaggregation/mooncake/metrics.py b/python/sglang/srt/disaggregation/mooncake/metrics.py
new file mode 100644
index 0000000..d1c9304
--- /dev/null
+++ b/python/sglang/srt/disaggregation/mooncake/metrics.py
@@ -0,0 +1,85 @@
+"""Prometheus observations of Python batch_transfer_sync calls."""
+
+from functools import lru_cache
+
+
+class BatchTransferMetrics:
+    def __init__(self, labels, registry=None):
+        # Import only after SGLang has configured PROMETHEUS_MULTIPROC_DIR.
+        from prometheus_client import REGISTRY, Counter, Histogram
+
+        registry = REGISTRY if registry is None else registry
+        names = [*labels, "path"]
+        self.label_values = tuple(labels.values())
+        self.calls = Counter(
+            "sglang:transfer_batch_calls_total",
+            "Returned synchronous transfer calls, including exceptions.",
+            [*names, "outcome"],
+            registry=registry,
+        )
+        specs = (
+            (
+                "slices",
+                "Address-list entries per returned call, including failures.",
+                (1, 4, 16, 64, 256, 1024, 4096, 16384),
+            ),
+            (
+                "bytes",
+                "Requested payload bytes per returned call, including failures.",
+                (
+                    1024,
+                    4096,
+                    16384,
+                    65536,
+                    262144,
+                    1048576,
+                    4194304,
+                    16777216,
+                    67108864,
+                ),
+            ),
+            (
+                "duration_seconds",
+                "Successful synchronous call duration, excluding preparation and metrics.",
+                (0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 1),
+            ),
+            (
+                "bandwidth_bytes_per_second",
+                "Successful batch bytes divided by call duration; not NIC aggregate throughput.",
+                (1e6, 1e7, 1e8, 1e9, 5e9, 1e10, 2.5e10, 5e10, 1e11, 2e11),
+            ),
+        )
+        self.histograms = tuple(
+            Histogram(
+                f"sglang:transfer_batch_{name}",
+                description,
+                names,
+                buckets=buckets,
+                registry=registry,
+            )
+            for name, description, buckets in specs
+        )
+
+    @lru_cache(maxsize=None)
+    def _path_metrics(self, path):
+        values = (*self.label_values, path)
+        return (
+            self.calls.labels(*values, "ok"),
+            self.calls.labels(*values, "failed"),
+            *(metric.labels(*values) for metric in self.histograms),
+        )
+
+    def observe(self, path, slices, byte_count, elapsed_ns, success):
+        ok, failed, sizes, byte_sizes, durations, bandwidths = self._path_metrics(path)
+        (ok if success else failed).inc()
+        sizes.observe(slices)
+        byte_sizes.observe(byte_count)
+        if success and elapsed_ns > 0:
+            durations.observe(elapsed_ns / 1e9)
+            bandwidths.observe(byte_count * 1e9 / elapsed_ns)
+
+
+@lru_cache(maxsize=1)
+def get_batch_metrics(label_items):
+    # Role switches rebuild the KV manager in the same scheduler process.
+    return BatchTransferMetrics(dict(label_items))
diff --git a/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py b/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
index 4c508c7..999ff00 100644
--- a/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
+++ b/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
@@ -14,6 +14,7 @@ from sglang.srt.runtime_context import (
     get_disagg,
     get_exec,
     get_memory,
+    get_observability,
 )
 from sglang.srt.utils.common import run_with_deadline
 from sglang.srt.utils.network import NetworkAddress, get_free_port, get_local_ip_auto
@@ -133,6 +134,7 @@ class MooncakeTransferEngine(KVTransferEngine):
             ) from e
 
         self.engine = TransferEngine()
+        self.metrics_enabled = False
         self.hostname = hostname
         self.gpu_id = gpu_id if gpu_id is not None else 0
         # MC_FORCE_TCP=1 makes mooncake install TcpTransport instead of RDMA,
@@ -303,6 +305,9 @@ class MooncakeTransferEngine(KVTransferEngine):
             )
         return ret
 
+    def get_metrics_snapshot(self):
+        return self.engine.get_metrics_snapshot() if self.metrics_enabled else None
+
     def get_session_id(self):
         return self.session_id
 
@@ -401,7 +406,7 @@ def maybe_init_shared_mooncake_transfer_engine(*, gpu_id: int) -> None:
                 "disaggregation only; elastic EP and expert backup drive the "
                 "classic mooncake.engine object directly."
             )
-        init_mooncake_transfer_engine(
+        shared_engine = init_mooncake_transfer_engine(
             hostname=get_local_ip_auto(),
             gpu_id=gpu_id,
             ib_device=(
@@ -410,6 +415,15 @@ def maybe_init_shared_mooncake_transfer_engine(*, gpu_id: int) -> None:
             ),
         )
 
+        if (
+            get_observability().enable_metrics
+            and isinstance(shared_engine, MooncakeTransferEngine)
+            and not shared_engine.metrics_enabled
+            and hasattr(shared_engine.engine, "enable_metrics")
+            and hasattr(shared_engine.engine, "get_metrics_snapshot")
+        ):
+            shared_engine.metrics_enabled = shared_engine.engine.enable_metrics()
+
         if get_exec().moe.elastic_ep_backend == "mooncake":
             try:
                 from mooncake.pg import set_transfer_engine
diff --git a/python/sglang/srt/observability/metrics_collector.py b/python/sglang/srt/observability/metrics_collector.py
index 3db2479..47a308e 100644
--- a/python/sglang/srt/observability/metrics_collector.py
+++ b/python/sglang/srt/observability/metrics_collector.py
@@ -362,6 +362,14 @@ class SchedulerMetricsCollector(_StatLoggerDIMixin):
         Summary = self._summary_cls or _PromSummary
 
         self.labels = labels
+        self._transfer_engine_base_labels = [
+            key for key in labels if key != "priority"
+        ] + ["backend"]
+        self._transfer_engine_counter_cls = Counter
+        self._transfer_engine_gauge_cls = Gauge
+        self._transfer_engine_metrics = {}
+        self._transfer_engine_previous = {}
+        self._transfer_engine_seen_gauges = {}
         self.enable_lora = enable_lora
         self.enable_hierarchical_cache = enable_hierarchical_cache
         self.enable_streaming_session = enable_streaming_session
@@ -1707,7 +1715,84 @@ class SchedulerMetricsCollector(_StatLoggerDIMixin):
                 num_write_bytes_per_gpu
             )
 
+    def _get_or_create_transfer_engine_metric(
+        self, name: str, kind: str, help_text: str, extra_label_names: tuple[str, ...]
+    ):
+        metric = self._transfer_engine_metrics.get(name)
+        if metric is not None:
+            return metric
+        prom_name = f"sglang:transfer_engine_{name}"
+        labelnames = [*self._transfer_engine_base_labels, *extra_label_names]
+        if kind == "counter":
+            metric = self._transfer_engine_counter_cls(prom_name, help_text, labelnames)
+        else:
+            metric = self._transfer_engine_gauge_cls(
+                prom_name, help_text, labelnames, multiprocess_mode="mostrecent"
+            )
+        self._transfer_engine_metrics[name] = metric
+        return metric
+
+    def _log_transfer_engine_metrics(self) -> None:
+        from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
+            get_mooncake_transfer_engine,
+        )
+
+        engine = get_mooncake_transfer_engine()
+        if not hasattr(engine, "get_metrics_snapshot"):
+            return
+        snapshot = engine.get_metrics_snapshot()
+        if not snapshot:
+            return
+        base_labels = {
+            key: value for key, value in self.labels.items() if key != "priority"
+        }
+        base_labels["backend"] = snapshot["backend"]
+
+        entries = snapshot.get("metrics")
+        if not entries:
+            return
+
+        current_gauges: dict[str, set[tuple[tuple[str, str], ...]]] = {}
+        for item in entries:
+            name = item["name"]
+            kind = item.get("kind", "gauge")
+            help_text = item.get("help", f"Transfer engine {name}.")
+            extra_labels = {
+                str(k): str(v) for k, v in (item.get("labels") or {}).items()
+            }
+            extra_items = tuple(sorted(extra_labels.items()))
+            extra_names = tuple(k for k, _ in extra_items)
+            metric = self._get_or_create_transfer_engine_metric(
+                name, kind, help_text, extra_names
+            )
+            full_labels = {**base_labels, **extra_labels}
+            value = float(item["value"])
+            if kind == "counter":
+                series_key = (name, extra_items)
+                previous = self._transfer_engine_previous.get(series_key, 0.0)
+                delta = value - previous if value >= previous else value
+                if delta > 0:
+                    metric.labels(**full_labels).inc(delta)
+                else:
+                    metric.labels(**full_labels)
+                self._transfer_engine_previous[series_key] = value
+            else:
+                metric.labels(**full_labels).set(value)
+                current_gauges.setdefault(name, set()).add(extra_items)
+
+        # Zero out previously seen gauge label sets that disappeared (e.g. unregistered memory).
+        for name, seen_sets in self._transfer_engine_seen_gauges.items():
+            active_sets = current_gauges.get(name, set())
+            metric = self._transfer_engine_metrics.get(name)
+            if metric is None:
+                continue
+            for missing in seen_sets - active_sets:
+                metric.labels(**base_labels, **dict(missing)).set(0)
+        for name, active_sets in current_gauges.items():
+            self._transfer_engine_seen_gauges.setdefault(name, set()).update(active_sets)
+
     def log_stats(self, stats: SchedulerStats) -> None:
+        self._log_transfer_engine_metrics()
         # Basics
         self._log_gauge_queue_count(self.num_running_reqs, stats.num_running_reqs)
         self._log_gauge_queue_count(self.num_queue_reqs, stats.num_queue_reqs)
```
