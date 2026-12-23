## 1. 流程

a. 引擎记录starbridge 内部的数据，SGLang 定期来拿，再通过现有 `/metrics` 暴露出去。
b. mooncake 的 conn.py 内记录 batch_transfer_sync的数据 ，提前注册BatchTransferMetrics进 prometheus，直接暴露到 `/metrics`

```text
Starbridge 的 C++ 埋点                                  BatchTransferMetrics（注册进prometheus_client）
    ↓ get_metrics_snapshot()                                    |
SGLang worker                                                   |
    ↓ 更新 Python Counter / Gauge                                |
prometheus_client 多进程存储<-------------------------------------
    ↓
MultiProcessCollector → /metrics → Prometheus → Grafana
```

调用 `get_metrics_snapshot()`，返回 dict，用 `backend="starbridge"` 标明来源。SGLang 只加读取和更新指标的代码，多进程存储与 `/metrics` 直接复用。

| 统计内容                                             | 上报方式                     |
| ------------------------------------------------ | ------------------------ |
| 完成字节、成功/失败/超时 batch 数、成功 batch 耗时总和              | Counter，累计量，每次只加新增部分     |
| 注册内存、引擎分配内存                                      | Gauge，直接设当前值；两者可能重叠，不能相加 |
| Starbridge 路由、跳过 relay 的次数、relay 各阶段字节           | Counter                  |
| Starbridge relay 在途量、上限、最高水位、lane 状态、NIC 在途字节和带宽 | Gauge                    |
读取不会清零或等待 GPU。指标名用 `sglang:transfer_engine_*`，带 backend 和 rank 标签。不同 rank 分开保留；标签相同时，Counter 相加，Gauge 取最近更新的值。

**采集时间**：每次 SGLang 的 `log_stats()` 读一次。decode 默认每 40 次迭代，idle 通常每 30 秒。Prometheus 抓取只读已有数据，不会再去调引擎。不支持快照的旧引擎和 TENT 跳过采集。

**延迟**：按引擎 batch 统计，从提交到确认完成。一层一发算多个 batch，all layers 合发算一个；只看平均 batch 延迟，不算请求延迟，也没有 p95/p99。

## 2. 使用
> **开源 SGLang + Starbridge 可以直接接入第三方 MaaS 监控：给 SGLang 加采集补丁，再给 Grafana 加额外面板即可**

### 2.1 给 SGLang 加采集补丁
git apply 代码 diff ：
![[add_metrics.patch]]
或者
```bash
git fetch https://github.com/leoda1/sglang.git metrics_mc_512
git cherry-pick bf47ec70c298f07bdc88c8c6d6b086993bfdce8b  4d48655ea785f0ebcf1a66903e079f090d218dca
```

补丁改了5个文件：

| 文件，均位于 `python/sglang/srt/`                                    | 加了什么                                                                                                              |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `model_executor/model_runner.py`                               | 初始化引擎时传入 metrics 开关                                                                                               |
| `distributed/device_communicators/mooncake_transfer_engine.py` | 调用 `enable_metrics()`，增加快照读取接口                                                                                    |
| `observability/metrics_collector.py`                           | 读取快照，更新 Prometheus Counter/Gauge                                                                                  |
| `python/sglang/srt/disaggregation/mooncake/conn.py`            | 初始化了 `BatchTransferMetrics`（注册进 prometheus）， 统计 batch_transfer_sync 内传输的 size 范围，elapse 和 lengths 等观察每个 batch 的带宽 |
| `python/sglang/srt/disaggregation/mooncake/metrics.py`         | 定义了 `BatchTransferMetrics`类                                                                                       |

### 2.2 确认引擎并开启统计

> Starbridge 需要 pull 到 main 分支最新。

Prefill、Decode 都加上以下启动参数使补丁生效：

```bash
--disaggregation-transfer-backend mooncake \
--enable-metrics --enable-metrics-for-all-schedulers \
```

Prefill 按需设 `BRIDGE_ENABLE=1`，Decode 通常保持 `BRIDGE_ENABLE=0`；关闭 relay 仍可统计 direct 传输。all-schedulers 用于保留所有 rank 的指标。

## 3. 对外提供什么格式

**引擎内部返回 Python dict，对外通过 SGLang `/metrics` 提供标准 Prometheus 文本。** 第三方监控抓 `/metrics` 即可。

`getMetricsSnapshot()` 的 Python 名称是 `get_metrics_snapshot()`，返回结构如下，示例仅列部分字段：

```json
{
  "backend": "starbridge",
  "completed_batches": 10,
  "completed_bytes": 10485760,
  "duration_seconds": 0.02,
  "registered_bytes": {"cuda:0": 1073741824},
  "allocated_bytes": {"cuda:0": 117440512},
  "bridge": {
    "gpu": 0,
    "counters": {"relay_completed_bytes": 8388608},
    "gauges": {"relay_inflight": 1},
    "lanes": [{"active": 1, "empty": 255, "cuda_pending": 0, "rdma_pending": 1}]
  },
  "nics": {"mlx5_bond_1": {"inflight_bytes": 65536, "bandwidth_bytes_per_second": 1000000000.0}}
}
```

SGLang 把这些字段转换成下面的指标，统一加前缀 `sglang:transfer_engine_`：

| 指标后缀                                                                                  | 类型      | 含义                                                       |
| ------------------------------------------------------------------------------------- | ------- | -------------------------------------------------------- |
| `completed_batches_total`、`failed_batches_total`、`timed_out_batches_total`            | Counter | 成功、失败、超时 batch 数，失败不含单列的超时                               |
| `completed_bytes_total`、`duration_seconds_total`                                      | Counter | 成功 batch 的字节数与耗时总和，单位 B、s                                |
| `registered_bytes`、`allocated_bytes`                                                  | Gauge   | 注册内存与 relay GPU arena 容量，单位 B                            |
| `route_bridge_bytes_total`、`route_direct_bytes_total`                                 | Counter | 初始分给 relay、direct 的字节数                                   |
| `skip_not_write_total`、`skip_not_cuda_total`                                          | Counter | 非 WRITE/空请求、非 CUDA 路径的 task 数                            |
| `skip_no_target_total`、`skip_no_device_total`                                         | Counter | 目标元数据/位置无效、设备不可选的 task 数                                 |
| `skip_same_rail_total`、`skip_no_relay_total`                                          | Counter | 正常直连分类、无匹配 relay 的 task 数；`latest_pcie` 下同 ordinal 也计入前者 |
| `relay_ready_bytes_total`、`relay_submitted_bytes_total`、`relay_completed_bytes_total` | Counter | relay 已就绪、已提交、成功完成的字节数                                   |
| `relay_limit_blocked_total`                                                           | Counter | 因在途上限受阻的 piece 数，同 lane/sequence 去重                      |
| `relay_inflight_bytes`、`relay_inflight`                                               | Gauge   | relay 当前在途字节数、piece 数                                    |
| `relay_limit`、`relay_high_watermark`                                                  | Gauge   | 在途 piece 上限、生命周期内高水位                                     |
| `lane_slots`                                                                          | Gauge   | 各 lane 的 `empty`、`cuda_pending`、`rdma_pending` 槽数        |
| `nic_inflight_bytes`、`nic_bandwidth_bytes_per_second`                                 | Gauge   | 本进程各 NIC 的在途字节、平滑带宽 B/s                                  |

指标带 `backend`、`model_name`、`engine_type` 和 rank 标签；内存另带 `location`，relay 状态另带 `gpu`，槽位另带 `lane/state`，NIC 另带 `nic`。采集平台补充 `instance` 等实例标签，避免不同机器的同名 rank 混在一起。

注意三个口径：batch 延迟不包含此前 SGLang 排队；sender 完成量和 relay 转发量不能相加；槽位只是采样时的状态，未使用 lane 也会计 empty。

# 4. MaaS 和 Grafana 怎么接

> 按 4.2 生成 Grafana 面板，按 4.3 导入，就能在 Grafana 看到 Starbridge 的传输数据。

数据是这样一路流到 Grafana 的：

```text
SGLang /metrics ──定时抓取──> Prometheus ──PromQL 查询──> Grafana 面板
  （第 2、3 章）                 （4.1 确认）               （4.2 生成、4.3 导入）
```

### 4.1 先确认数据已经进了 Prometheus

SGLang 已按第 2 章打好补丁，并带 `--enable-metrics --enable-metrics-for-all-schedulers` 启动。在 P、D 机器上看 `/metrics` 有没有我们的指标：

```bash
curl -s ip:port/metrics | grep -c transfer_engine_
```

### 4.2 生成面板文件

在任意有 Python 3 的机器上建一个目录，放两个文件：

- `transfer_dashboard.py`：内容是 4.6 的源码，负责"每个面板该写什么 PromQL"。
- `export_dashboard.py`：内容如下，负责把这些 PromQL 包成 Grafana 能导入的 JSON。

```python
"""生成可导入 Grafana 的 Starbridge 传输面板：python3 export_dashboard.py"""
import json

from transfer_dashboard import append_engine_panels, append_batch_panels

DS = {"type": "prometheus", "uid": "${DS}"}  # 导入后在页面顶部选自己的 Prometheus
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
    """两个函数每生成一个面板就调一次：把 PromQL 包成 Grafana 折线图。"""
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
        var["datasource"] = DS  # 源码里写的是 PTD 自己的数据源，换成导入时选的

with open("starbridge-dashboard.json", "w") as f:
    json.dump(dashboard, f, indent=1)
print(f"写出 starbridge-dashboard.json，共 {len(dashboard['panels'])} 个面板")
```

然后运行：

```bash
python3 export_dashboard.py
```

看到 `共 18 个面板` 就生成好了，当前目录多出 `starbridge-dashboard.json`。不需要装任何第三方包。

### 4.3 导入 Grafana

方式一，页面操作：

1. Grafana 左侧菜单 Dashboards → New → Import。
2. 点 Upload dashboard JSON file，选 `starbridge-dashboard.json`，点 Import。
3. 打开 Starbridge Transfer，在页面左上角 Prometheus 下拉框选你的 Prometheus 数据源。

方式二，命令行（地址和账号换成自己的）：

```bash
python3 -c 'import json; print(json.dumps({"dashboard": json.load(open("starbridge-dashboard.json")), "overwrite": True}))' | curl -s -X POST -H "Content-Type: application/json" -u admin:admin --data-binary @- http://127.0.0.1:3000/api/dashboards/db
```

返回 `"status":"success"` 就导入成功，打开返回里的 `url` 即可。

### 4.4 面板说明

每条线是一个进程（一个 rank），图例格式是 `backend instance engine_type tp= pp=`，后面跟面板自己的标签。

| 面板                                                          | 看什么                                                                                       |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Engine Completed Throughput                                 | 引擎每秒完成多少字节；`total` 是同一角色所有 rank 的总和                                                       |
| Engine Completed Bytes                                      | 累计完成字节，只增不减                                                                               |
| Mean Successful Batch Latency                               | 成功 batch 从提交到完成的平均耗时（ms）                                                                  |
| Batch Completion and Failure Rates                          | 每秒成功、失败、超时的 batch 数；后两条长期为 0 才正常                                                          |
| Mean Successful Batch Size                                  | 平均每个 batch 多大                                                                             |
| Registered and Allocated Memory                             | 每个 rank 注册给引擎的显存、Starbridge relay 自己申请的显存；两者会重叠，不能相加                                      |
| Starbridge Route Bytes per Second                           | Prefill 每秒走 relay（bridge）和直连（direct）的字节，看 relay 有没有命中                                     |
| Starbridge Relay Stage Bytes per Second                     | relay 就绪、提交、完成三个阶段的速率；是同一份流量，不能相加                                                         |
| Starbridge Relay Inflight Bytes / Occupancy and Limit       | relay 当前在途的字节、个数、上限和历史最高；在途贴着上限说明 relay 排满了                                               |
| Starbridge Lane Slots                                       | 每条 lane 空闲、等 CUDA、等 RDMA 的槽数                                                              |
| Starbridge Relay Skip and Limit Rates                       | 每秒有多少请求没走 relay 以及原因；`skip_same_rail` 是正常直连，不是错误                                          |
| NIC Inflight Bytes / NIC Reported Bandwidth                 | 每张网卡的在途字节和引擎估算的带宽                                                                         |
| [Batch] Slices / Bytes / Call Latency / Effective Bandwidth | Prefill 每次 `batch_transfer_sync` 的地址条数、字节数、耗时、带宽，给平均值和 p50/p95/p99；页面顶部 Batch Path 可按路径筛选 |
grafana 图表：如下![image.png](https://liuda-1370225914.cos.ap-beijing.myqcloud.com/obsidian/picgo/20261026155331444.png)