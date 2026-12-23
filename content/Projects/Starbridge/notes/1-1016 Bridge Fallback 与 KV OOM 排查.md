## 1. 主要原因：Bridge 没走，且正好没打印

日志里面全部 `used=0`，bridge 入队、relay 提交和完成字节均为 0；51 条 lane 快照全部为 `-`。`total_empty=0` 表示没有 active lane，不是槽位占满。说明在前面 bridge 就初始化全部失败了。

| 分类                |              传输任务数 |
| ----------------- | -----------------: |
| 路由选择 `hit+miss`   |            432,878 |
| `same_rail`       |             54,520 |
| `not_cuda`        |             18,890 |
| **没有 skip 原因的任务** | **359,468，83.04%** |

另一份日志内：
![image.png](https://liuda-1370225914.cos.ap-beijing.myqcloud.com/obsidian/picgo/20261026155857895.png)

所以核心问题可能如下：
* 初始化时选网卡的时候出问题
* p 和 d 的机器上 nic 名不一致导致的传输时 mappeer 失败

### 解决方案

主要见下面这个 commit 内的改动，核心就是支持使用 BRIDGE_NIC_MATCH_RULE=<same_name|latest_pcie,deaflut=same_name>
```
commit 7d788972d2cb635bcc5573a6c0a6adc3854dc0b0
Author: leoda1 <liud33787@gmail.com>
Date:   Tue Oct 20 21:22:51 2026 +0800

    add 2 rules to match src/relay/dst gpu and nic
```

## 2. 积压导致的 OOM

当前本地调度分两条路径：

| 路径            | 行为                                                          |
| ------------- | ----------------------------------------------------------- |
| waiting 新请求   | `add_one_req()` 检查预算，锁 prefix 后再检查；未加入 `can_run_list` 的请求留队 |
| 已有 chunk 续算   | 先调用 `add_chunked_req()`，存在零预算仍继续的例外                         |
| 实际 allocation | 返回 None 后直接抛 RuntimeError，不自动回滚并 requeue                    |

inflight 持有的 KV 已降低 allocator 空闲量，不需要再按队列长度重复扣。request slot 和 KV token/page slot 是两种资源，本次耗尽的是后者。

怀疑点：[add_chunked_req()](</Users/joker/Desktop/project/baai/sglang/python/sglang/srt/managers/schedule_policy.py>) ：

```python
# python/sglang/srt/managers/schedule_policy.py
    def add_chunked_req(self, req: Req):
    # The chunked_req must be added to the list; otherwise, it will cause a memory leak.
    # Therefore, in certain cases where _rem_tokens <= 0, it should be replaced with rem_chunk_tokens.
    if _rem_tokens <= 0:
        if self.is_hybrid_swa:
            return req
        _rem_tokens = self.rem_chunk_tokens
```

部署日志另有 `short-req reserve`，需核对其预算；

```
{"_time":"2026-10-16T11:52:39.964741688Z","pod":"tob-glm-5p3-cc-test-prefill-5656fd8bc7-cp5jm","node_name":"bj06-h200-node019","_msg":"[2026-10-16 11:52:39 ATTN_CP6 TP6 EP6] short-req reserve intent: cap=31680 reserved=1088 n_short=1 starved=1 qlen=21 scan=8 rid=traffic-mirror-202610161150519944-2026101109584633a083b5839f4a1e_20261016115201.120_pdyf"}
{"_time":"2026-10-16T11:52:42.346544207Z","pod":"tob-glm-5p3-cc-test-prefill-5656fd8bc7-cp5jm","node_name":"bj06-h200-node019","_msg":"[2026-10-16 11:52:42 ATTN_CP0 TP0 EP0] short-req reserve actual: admitted=1/1 tokens=1152 rid=traffic-mirror-202610161150519944-2026101109584633a083b5839f4a1e_20261016115201.120_pdyf"}
```

补充：`NO_TOKEN` 也可能在成功加入最后一个 req 后由 `budget_state()` 返回，表示停止加后续请求；判断当前 req 是否被拒绝，要看 `can_run_list`。
## 3. 功能日志升级

### 3.1 完整传输步骤与日志位置

| 步骤                   | 代码位置                                                                                       | 日志内容与级别                                                                                                             |
| -------------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| 1. 引擎启动              | `config.cpp`                                                                               | **INFO** 每进程一次：版本、构建 revision/dirty、构建 CUDA 版本、实际加载库路径、PID、有效配置                                                     |
| 2. RDMA 初始化          | `RdmaTransport::install`、`RdmaContext::construct`                                          | 复用已有 NIC/GID、QP/CQ、RPC 日志，不再新增就绪消息                                                                                  |
| 3. 绑定 GPU            | `maybeBindBridge`、`bindBridgeToDevice`                                                     | 复用 GPU 绑定及 NIC/rail 日志；初始化失败保留 WARNING 和原始错误                                                                        |
| 4. 创建本机 relay buffer | `StagingArena::initialize`、`LocalResources::Create`                                        | 分配日志含地址/大小/GPU/PCI bus；publish 后一次 INFO `relay_buffer_ready`，含 group/epoch、IPC/control 状态                           |
| 5. 建立本机 peer         | `Registry::discover/mapPeer`、`claimLane/attachArena`、`LocalResources::mapPeer`             | 成功信息汇入路由表；失败带完整原因返回到 fallback 日志                                                                                    |
| 6. 创建 sender lane    | `CudaSenderBackend::createLane`                                                            | 实际通知方式、lane 和 copy API 汇入路由表，不单独打印成功日志                                                                              |
| 7. 选择路由              | `selectBridgeLane`、`logRoute`                                                              | **INFO** 汇总首次观察到的七条跨轨路径；失败转 direct 为 **WARNING**                                                                    |
| 8. Sender 拷贝并发布      | `SenderLane::enqueue/progressOne/publish`、`CudaSenderBackend::recordReady/publish`         | 正常逐 piece 不打印；credit 超时、quarantine、sequence 异常、descriptor/copy/doorbell 失败需 **WARNING** 或 **ERROR**，按是否能转 direct 区分 |
| 9. Relay 消费并发 RDMA   | `RelayPipeline::collectInboundOne/progressInbound`、`RdmaRelayBackend::prepare/submitBatch` | descriptor 校验、目标 MR/rail 解析、slice pool 或提交失败 **ERROR**，含 sender、lane、sequence、session；不能只返回一个 `ERR_CONTEXT`         |
| 10. RDMA 建链与发送       | `RdmaEndPoint::setupConnectionsByActive/Passive`、`submitPostSend`、`WorkerPool`             | 成功路径汇入路由表；重连/换 rail **WARNING**；verbs 失败 **ERROR**，保留 rc/WC/vendor_err                                              |
| 11. 完成返回             | `SenderLane::reap`、fallback RDMA poll                                                      | 成功不打印；失败记录 lane/epoch/seq 或子 batch/task，复用已有 WC 错误                                                                  |
| 12. 释放资源             | `shutdown`、IPC close、MR deregister、QP destroy                                              | 复用现有清理失败 ERROR，不增加正常关闭消息                                                                                            |
### 3.2 首次打印的路由表说明
> **`notify` 列**：直接取 lane 选定的 `cuStreamWriteValue64` 或 `cpu_query`。

**每个发送 rank 一张**，用一个进程内 map 按目标 host 保存首次观察到的 `(session, rail)` 路由，满 `bridge_lane_count` 条后输出，重复路径不打印。8-rank 单 rail 场景即每表七行；

```text
INFO BRIDGE route_table src_rank=0 dst_host=10.0.0.2 rank_basis=cuda_ordinal state=selected
copy=cudaMemcpyBatchAsync source_ready=cudaStreamWaitEvent
dst_rank  dst_session             relay_rank  lane  relay_rail          dst_nic_candidate   notify
1         10.0.0.2:15001           1           2     mlx5_1              mlx5_1              cuStreamWriteValue64
2         10.0.0.2:15002           2           0     mlx5_2              mlx5_2              cuStreamWriteValue64
3         10.0.0.2:15003           3           1     mlx5_3              mlx5_3              cuStreamWriteValue64
4         10.0.0.2:15004           4           3     mlx5_4              mlx5_4              cuStreamWriteValue64
5         10.0.0.2:15005           5           0     mlx5_5              mlx5_5              cuStreamWriteValue64
6         10.0.0.2:15006           6           4     mlx5_6              mlx5_6              cuStreamWriteValue64
7         10.0.0.2:15007           7           1     mlx5_7              mlx5_7              cuStreamWriteValue64
```

- relay rank/lane 来自现有 registry 和实际认领结果；`relay_rail` 为 canonical rail。目标同 rail 只有一个 NIC 时显示名称，有多个时显示 `multiple`。

### 3.3 Runtime 回退与失败

| 位置           | 必须记录的原因                                                                                                                       | 级别                                                                                          |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| 路由选择         | bridge 未 ready、same rail、非 CUDA source、非 WRITE/空请求、目标 metadata/device 无效、discover 失败、无匹配 relay、mapPeer/addPeer/buildPieces 失败 | 转 **WARNING**，区分 `expected_direct` 与 `unexpected_fallback`；显式 `BRIDGE_ENABLE=0` 仅启动 INFO 一次 |
| sender 已入队   | credit timeout、lane quarantined、sequence 耗尽、descriptor/地址校验、CUDA wait/copy/doorbell 失败                                        | 转 **WARNING**；缺失/失败 ready fence、无法确认源数据就绪就 **ERROR**                                        |
| relay 与 RDMA | descriptor/completion 校验、目标 MR/rail、握手、post_send、CQ/WC、重试耗尽、最终超时                                                              | 受影响操作失败 **ERROR**；<br>仍在恢复的重连/换 rail **WARNING**                                            |

运行时每次实际 fallback 决策都记录；路由选择阶段按本次 submit 的 `(session, rail, stage, error)` 合并，带受影响 task 数和 batch。异步 sender 按 piece 决策记录，不在每次 poll 打同一条，不用全局 `LOG_FIRST_N` 永久隐藏后续失败。

```text
WARNING BRIDGE fallback batch=B session=D src_rank=1 peer_pid=4160 rail=rail3 stage=map_peer cause="mapPeer/importArena/cudaIpcOpenMemHandle: <CUDA code + text>" action=direct tasks=78
ERROR BRIDGE transfer_failed session=D peer_pid=4120 relay_epoch=E lane=2 seq=17 stage=rdma_completion cause="ibv_wc: <status/vendor_err>" action=fail
```

底层将 `函数/阶段 + 原始 Status/CUDA/errno/verbs 错误` 向上传递，决策层打印一次；glog 自带 file:line，跨线程用 lane/seq 关联 relay 原因。
