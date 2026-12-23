# Starbridge Profiling & Metrics 接入文档

## 1. 架构与数据流

监控数据分两条路径汇聚到 SGLang 现有的 `/metrics`（`prometheus_client` 多进程存储）：

1. **引擎内部指标**：Starbridge 在 C++ 侧采集传输、路由、relay、lane、NIC 状态；SGLang 在 `log_stats()` 周期调用 `get_metrics_snapshot()` 拉取自描述的 `metrics` 列表，动态注册/更新 Prometheus Counter 与 Gauge。Starbridge 后续增删指标，SGLang 侧无需改动。
2. **调用侧 batch 指标**：SGLang 在 `mooncake/conn.py` 包裹 `batch_transfer_sync` 调用，通过 `BatchTransferMetrics` 直接向 Prometheus 上报单次同步调用的 slice 数、字节数、耗时与有效带宽。

```text
Starbridge C++ (metrics_enabled_ 门控)          SGLang conn.py (BatchTransferMetrics)
  │ get_metrics_snapshot() -> {backend, metrics[]}                │
  ▼                                                               │
SGLang SchedulerMetricsCollector                                  │
  │ 动态创建/更新 Counter & Gauge (sglang:transfer_engine_*)        │
  ▼                                                               ▼
prometheus_client 多进程存储 (MultiProcessCollector) ──> /metrics ──> Prometheus ──> Grafana
```

关键行为约定：

- **门控开销**：热路径上的 lane 积分与峰值采样受 `metrics_enabled_` 原子开关门控（默认关闭）。仅在调用 `enable_metrics()` 后开启；关闭时热路径只有一次 `relaxed` 原子读。
- **采集时机**：由 SGLang `log_stats()` 触发（Decode 默认每 40 次迭代，空闲默认每 30 秒）。Prometheus 抓取 `/metrics` 只读内存/多进程存储，不回调引擎，也不阻塞 GPU。
- **指标命名与多进程语义**：引擎指标统一加前缀 `sglang:transfer_engine_<name>`，自动附加 `backend`、`model_name`、`engine_type` 和 rank 标签；多进程模式下 Counter 按标签累加，Gauge 使用 `multiprocess_mode="mostrecent"`。某次快照中消失的 Gauge label 组合会自动归零。
- **延迟口径**：引擎级 `duration_seconds_total` 统计单个引擎 batch 从提交到完成的耗时（不含 SGLang 排队），用于算平均 batch 延迟；调用级延迟与 p50/p95/p99 看 `transfer_batch_*` Histogram。

---

## 2. 接入步骤

### 2.1 应用 SGLang 补丁

基于 SGLang `v1.0.0`（commit `168f85b3a1d85935da845cef2dd7fdd777329db1`），应用单文件补丁 `liuda/hisparse-support/sglang-dynamic-transfer-metrics.patch`：

```bash
git apply --index sglang-dynamic-transfer-metrics.patch
```

涉及 4 个文件（均位于 `python/sglang/srt/`）：

| 文件 | 作用 |
| ---- | ---- |
| `distributed/device_communicators/mooncake_transfer_engine.py` | 根据 `get_observability().enable_metrics` 调用引擎 `enable_metrics()`，暴露 `get_metrics_snapshot()` |
| `observability/metrics_collector.py` | 在 `log_stats()` 中拉取快照，遍历 `snapshot["metrics"]` 动态创建并更新 Counter/Gauge |
| `disaggregation/mooncake/conn.py` | 初始化 `BatchTransferMetrics`，在 `batch_transfer_sync` 前后记录 slice、bytes、duration、bandwidth |
| `disaggregation/mooncake/metrics.py` | 定义 `BatchTransferMetrics` Histogram/Counter |

### 2.2 启动参数

Prefill 与 Decode 启动时均加上：

```bash
--disaggregation-transfer-backend mooncake \
--enable-metrics --enable-metrics-for-all-schedulers
```

- Prefill 按需设置 `BRIDGE_ENABLE=1`；Decode 通常设 `BRIDGE_ENABLE=0`（关闭 relay 仍正常上报 direct 与引擎基础指标）。
- `--enable-metrics-for-all-schedulers` 必须开启，否则非 rank0 的调度器进程不会上报指标。

### 2.3 验证 `/metrics`

服务启动后在 P/D 节点确认指标已暴露：

```bash
curl -s http://<ip>:<port>/metrics | grep -c 'sglang:transfer_engine_'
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

### 3.2 指标清单（`sglang:transfer_engine_*`）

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

### 3.3 口径注意事项

- **内存不可相加**：`registered_bytes` 与 `allocated_bytes` 可能重叠。
- **流量不可相加**：`relay_ready/submitted/completed_bytes_total` 是同一份流量在不同阶段的计数；sender 侧完成量与 relay 侧转发量也不能相加。
- **Lane 占用优先看活跃期平均与峰值**：高速 RDMA（如 400G RoCE）排空单个 lane 常在亚毫秒级，瞬时采样 `lane_slots` 容易漏掉突发；直接对 `lane_slot_seconds_total` 做 `rate` 会被空闲时间稀释。看真实负载应使用 `rate(lane_slot_seconds_total[1m]) / rate(lane_active_seconds_total[1m])`（剔除空闲时间的活跃期平均占用槽数）、`rate(lane_active_seconds_total[1m])`（活跃时间占比）与 `lane_slots_peak`（窗口峰值）。
- **多机区分**：Prometheus 抓取配置需保留 `instance` 标签，避免不同节点的同名 rank 混叠。

---

## 4. Grafana 面板接入

### 4.1 导出面板 JSON

将 `PTD/src/transfer_dashboard.py` 与下方 `export_dashboard.py` 放在同一目录，直接用 Python 3 运行（无第三方依赖）：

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

输出 `共 21 个面板` 并生成 `starbridge-dashboard.json`。

### 4.2 导入 Grafana

- **UI 导入**：Dashboards → New → Import → 上传 `starbridge-dashboard.json` → 在左上角下拉框选择目标 Prometheus 数据源。
- **API 导入**：

```bash
python3 -c 'import json; print(json.dumps({"dashboard": json.load(open("starbridge-dashboard.json")), "overwrite": True}))' \
  | curl -s -X POST -H "Content-Type: application/json" -u admin:admin \
    --data-binary @- http://127.0.0.1:3000/api/dashboards/db
```

### 4.3 面板一览

图例按进程（rank）展开，格式为 `backend instance engine_type tp= pp=` + 面板特有标签。

| 面板 | 观测目标 |
| ---- | -------- |
| Engine Completed Throughput | 每秒完成字节速率；含同角色所有 rank 的 `total` 汇总 |
| Engine Completed Bytes | 累计完成字节数 |
| Mean Successful Batch Latency | 成功 batch 从提交到完成的平均耗时（ms） |
| Batch Completion and Failure Rates | 成功、失败、超时 batch 速率（正常情况下后两条为 0） |
| Mean Successful Batch Size | 平均单次成功 batch 大小 |
| Registered and Allocated Memory | 每 rank 注册显存与 Starbridge relay arena 占用 |
| Starbridge Route Bytes per Second | Prefill 走 bridge（relay）与 direct 的字节速率 |
| Starbridge Relay Stage Bytes per Second | relay ready / submitted / completed 三个阶段的速率 |
| Starbridge Relay Inflight Bytes / Occupancy and Limit | relay 在途字节、在途 piece 数、上限与历史最高水位 |
| Starbridge Lane Slots (Active Avg Occupancy) | 活跃传输期间平均占用槽数（`rate(lane_slot_seconds_total[1m]) / rate(lane_active_seconds_total[1m])`），剔除空闲时间 |
| Starbridge Lane Active Ratio | lane 处于活跃状态（有 pending slot）的时间占比（`rate(lane_active_seconds_total[1m])`） |
| Starbridge Lane Slots (Interval Peak) | 采样窗口内每条 lane 最大占用槽数（`lane_slots_peak`） |
| Starbridge Lane Slots (Instantaneous) | 采样瞬时每条 lane 的 `empty`/`cuda_pending`/`rdma_pending` 槽数 |
| Starbridge Relay Skip and Limit Rates | 未走 relay 的各类原因与受限速率（`skip_same_rail` 为正常同轨直连） |
| NIC Inflight Bytes / NIC Reported Bandwidth | 各 NIC 在途字节与平滑带宽 |
| [Batch] Slices / Bytes / Call Latency / Effective Bandwidth | Prefill `batch_transfer_sync` 调用的均值与 p50/p95/p99，顶部 `Batch Path` 可按路径筛选 |
