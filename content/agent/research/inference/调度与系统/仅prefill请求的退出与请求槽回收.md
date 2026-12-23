# 仅prefill请求的退出与请求槽回收

<!-- fetch-tech:evidence-6d6a9f2c4b1a538e5f:begin -->
## 2026-12-07 · [Fix] scheduler: Keep prefill-only batches out of decode

来源：[原文](https://github.com/sgl-project/sglang/pull/54830) | 原始日期：2026-12-02T23:07:21Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-07|2026-12-07]]

### 问题与结论
SGLang 提案让仅需 prefill 的请求退出 decode 批，并在请求槽实际释放后重新开放准入。

### 技术实现
get_next_batch_to_run 过滤上一批，遇到 is_prefill_only 时清理满批标志并跳过合并。已经发射的前向可能仍在读 LoRA，因此保护集合还要涵盖未退休的请求快照。retirer 释放槽位后清理共享请求池的 PP 微批标志；session 保留行时不触发释放回调。

### 调用逻辑
```text
get_next_batch_to_run
  ├─ prefill-only → 跳过 running_batch.merge_batch
  └─ 结果退休 → 检查空闲请求行是否增加
       └─ 通知 scheduler → 重新准入等待请求
```

### 证据与实验
12 月 2 日 UTC 提出。作者在 H100 overlap、最多两条运行请求下同时提交长生成、零输出打分与第三条请求。打分归还行后，下一次调度即可接纳第三条，无须等待长生成结束。另有 85 项 CPU 测试；合成 Llama 对照仅两组、CPU 负载变化较大。 [固定版本代码](https://github.com/sgl-project/sglang/blob/25906fc45d34041eb060095429e8386cc08cfc06/python/sglang/srt/managers/scheduler.py#L4574-L4605)

### 适用性与局限
这是零生成步请求的资源管理，与 PD 跨机 KV 是否传完是两个独立条件。尚无 DeepSeek、Kimi 或 GLM 的生产吞吐对照。

### 待验证
检查打分与长生成混跑时的等待时间，分开统计行真正释放和 session 保留。 原始证据以代码或表格呈现，无关键原图。

### 可追溯证据
- [code_verified] get_next_batch_to_run 过滤上一批，遇到 is_prefill_only 时清理满批标志并跳过合并。已经发射的前向可能仍在读 LoRA，因此保护集合还要涵盖未退休的请求快照。retirer 释放槽位后清理共享请求池的 PP 微批标志；session 保留行时不触发释放回调。：[证据](https://github.com/sgl-project/sglang/blob/25906fc45d34041eb060095429e8386cc08cfc06/python/sglang/srt/managers/scheduler.py#L4574-L4605)，锚点：python/sglang/srt/managers/scheduler.py L4574-L4605
- [author_reported] 12 月 2 日 UTC 提出。作者在 H100 overlap、最多两条运行请求下同时提交长生成、零输出打分与第三条请求。打分归还行后，下一次调度即可接纳第三条，无须等待长生成结束。另有 85 项 CPU 测试；合成 Llama 对照仅两组、CPU 负载变化较大。：[证据](https://github.com/sgl-project/sglang/pull/54830)，锚点：PR 正文与测试变更

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-6d6a9f2c4b1a538e5f:end -->
