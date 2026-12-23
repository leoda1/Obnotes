# PD的KV传输失败分类与有界请求迁移

<!-- fetch-tech:evidence-892c53cc309714b223:begin -->
## 2026-12-13 · fix(trtllm): make decode KV cache transfer failures migratable

来源：[原文](https://github.com/ai-dynamo/dynamo/pull/20734) | 原始日期：2026-12-12T08:38:26Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-13|2026-12-13]]

### 问题与结论

2026-12-13 阅读 Dynamo #20734 全部五个文件的实际 diff、Python handler 和 Rust 转换器固定版本上下文。PR 原始日期 2026-12-12，采集状态 open，head `c7a36ec921b7a114928e3e5674d041de7f6a617d`，base `8387d457957c4a4d8657c52622f901a461bede25`。

故障报告来自 GLM-5.3、OCI GB300、TensorRT-LLM PD 分离和 NIXL KV 传输。decode 将传输错误作为普通错误 chunk 上报，frontend 得到不可迁移的 HTTP 500。补丁把特定远端 KV 错误转成 Disconnected，使现有迁移机制能够重新执行 prefill 与 KV 传输。改善的是请求错误分类和恢复入口，传输 session 失败根因仍待定位。迁移关闭的默认配置返回 503，成功恢复依赖显式配置和下一次传输成功。

### 技术实现

Python handler 在 decode、带 disaggregated_params 且未 bypass_remote_prefill 时设置 receives_remote_kv。RequestError 分支先判断 engine death/fatal health，再通过 reports_kv_transfer_failure 检查三个前缀 `Error in kv cache transfer for generation requests`、`Disagg KV cache transfer error`、`Request timed out (KV transfer)`。匹配后链式抛出 Disconnected，保留 worker 可用性与 frontend request ID 日志。

Rust ResponseState 根据 Stream phase 中 handoff 是否存在传递 receives_remote_kv。engine_error 仅在远端 KV 条件成立时，将 KvTransferFailed 或 INTERNAL 中相同三个前缀归类为 BackendError::Disconnected。KvSessionNotFound 保留原分类，InvalidArgument 等继续走各自处理。字符串前缀随 TensorRT-LLM 版本变化可能漏匹配，typed code 是更稳定的接口。

每次迁移会重新消耗 prefill 算力、KV 网络带宽与排队时间。DYN_MIGRATION_LIMIT 限制尝试次数，不能仅用最终 200 判断尾延迟改善。应与域约束迁移一起分析，见 [[agent/research/inference/调度与系统/PD缩容时的域约束与请求迁移|PD缩容与域约束]]。

### 调用逻辑

```text
decode 请求接收远端 prefill handoff
  ├─ Python handler 计算 receives_remote_kv
  │    └─ TensorRT-LLM RequestError
  │         ├─ engine fatal → 原有 engine-death 路径
  │         └─ KV 失败前缀匹配 → raise Disconnected
  └─ Rust sidecar ResponseState.convert()
       └─ engine_error(error, handoff.is_some())
            └─ KV typed code / INTERNAL 明确前缀 → BackendError::Disconnected
                 └─ frontend 迁移策略
                      ├─ limit 允许 → fresh prefill → 新 KV 传输 → decode
                      └─ 迁移关闭或耗尽 → 返回失败
```

### 证据与实验

固定 handler 的 1786–1803 行包含 fatal 优先级与远端 KV 失败抛出，Rust convert.rs 的 1282–1310 行包含 typed/message 分类。已阅读新增 Python 五个参数化用例、已有用例增加的两个场景与 Rust 分类回归 diff，覆盖 generic timeout、aggregated worker 和 session-not-found 等边界。

作者报告实际注入试验为两张 A100、1P1D、Qwen3-0.6B、migration limit=3，将已完成 KV receive 注入错误状态。单次注入从 500 变为一次迁移后 200，关闭迁移得到 503。正常流式请求两侧均 200/200。该小模型用于验证公共错误通路，目标 GLM-5.3/GB300 的真实 NIXL 故障尚未复现。输入输出长度、并发和真实网络拓扑未给出，无法外推吞吐或 p99。作者附 CI 成功链接，本次未独立核验 CI 日志。Mac 上完成源码核验，未运行 GPU 测试。本项无需要下载的实验原图。

### 适用性与局限

与 GLM PD 部署的故障现象直接相关，DeepSeek/Kimi 的可迁移性依赖同一 TensorRT-LLM/Dynamo 远端 handoff 路径。P 端承受重算和重传成本，D 端获得恢复机会。持续传输失败、没有健康路由、迁移预算耗尽都可能继续失败。PR 为开放提案，部署前需核对合入版本。

### 待验证

在原 GLM/GB300 拓扑复现实际传输失败，记录 NIXL session 生命周期、失败计数和 worker health。对照 migration 0/1/3 的成功率、prefill 重算量、网络字节与 p50/p99，并分别注入 generic timeout、session-not-found、engine death 检查分类边界。补充流式响应已输出 token 后的重试行为与请求去重契约。

### 可追溯证据
- [code_verified] 远端 KV 明确失败抛 Disconnected，fatal 优先：[证据](https://github.com/ai-dynamo/dynamo/blob/c7a36ec921b7a114928e3e5674d041de7f6a617d/components/src/dynamo/trtllm/request_handlers/handler_base.py)，锚点：L1786-L1803
- [code_verified] Rust 通过远端 handoff 与 typed/message 双条件分类：[证据](https://github.com/ai-dynamo/dynamo/blob/c7a36ec921b7a114928e3e5674d041de7f6a617d/lib/backends/trtllm/src/convert.rs)，锚点：L1282-L1310
- [author_reported] 两张 A100 注入试验与原 GLM/GB300 根因尚未复现：[证据](https://github.com/ai-dynamo/dynamo/pull/20734)，锚点：Failure behavior / Validation

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-892c53cc309714b223:end -->
