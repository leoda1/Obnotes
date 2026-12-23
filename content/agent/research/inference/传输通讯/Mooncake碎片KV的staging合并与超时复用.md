# Mooncake碎片KV的staging合并与超时复用

<!-- fetch-tech:evidence-14c9f3f4a5989ecb6f:begin -->
## 2026-11-25 · [Store] Coalesce multi-buffer gets and puts on NVLink replicas through a device staging buffer

来源：[原文](https://github.com/kvcache-ai/Mooncake/pull/5439) | 原始日期：2026-11-11T21:39:08Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-25|2026-11-25]]

### 问题与结论

Mooncake Store #5439（2026-11-11 创建，当前未合并）针对 layer-major KV 的碎片提交成本：一个 cache key 可能有上百个跨层 region，NVLink transport 为每个 part 提交一次 copy entry；小块数量带来的 CPU/API 成本可能比传输字节本身更大。固定 head 为 `6389275738adbda31c068bc3db5bd19dbcc1d733`。

方案在 Store client 增加 device staging：get 把每个对象先读成一个连续 slice，再用 GPU kernel scatter；put 先 gather，再按一个 slice 写对象。它不改变持久对象的字节顺序，也没有重写底层 NVLink transport。作者报告的合成对象 get 约 9× 改善不能直接作为 DeepSeek/Kimi/GLM 端到端加速。

最重要的实现边界是超时：失败且耗时达到 55 秒时把所在半缓冲区隔离 300 秒。这是有限时长的延迟复用措施，不是 DMA 已取消或已完成的证明；不能把 PR 中“晚到 copy 不会污染后续 batch”的动机直接当作任意故障下的安全保证。

### 技术实现

`RealClient::setup_internal()` 创建两个 `GpuStaging` 对象，get/put 各一个，只有 `MC_NVLINK_COALESCE=1`、CUDA build 且没有 local hot cache 才启用。每个方向首次使用时分配并注册默认 256 MiB device buffer，分成两个按 256 字节对齐的半区；两个方向都启用并实际分配时，staging 合计约 512 MiB，还不含 descriptor arrays。每个 staging 实例用 mutex 串行化调用，get 与 put 是不同实例。

`BuildPlan()` 按 key 选择可合并对象：多于一个 part；每段非零、整对象可放入半区；所有 parts 必须落在已注册 device buffer 且归属同一个 staging device。通过 registered region 范围检查和 `cudaPointerGetAttributes` 判断，不只依赖裸指针。region cache 同时利用有序地址表与上一 key 相同 part 位置的最近 region，降低 layer-major 布局的重复查询开销。

get 还要求传入的 QueryResult 中恰有一个 NVLink memory replica，并且对象字节数与所有目标 parts 的总长度相等。调用者在此前已经 `FilterQueryResult` 选择 replica，因此此处“一个 replica”指过滤后的候选，不代表原始 Store key 全局只有一份副本。读路径先对重复 key 去重，合并传输后沿既有路径 fan-out。put 则要求 client protocol 为 nvlink、合法 key hints/session IDs，重复 key 或 `stage_nonlocal` 走原路径；批次子集用 `config.ForKeySubset(indices)`，保持每 key 的配置对应。

`Pack()` 把多个 key 放进半区，每 key 起点 256 字节对齐。`Launch()` 先等待该半区上次 kernel event，再准备 pinned-host descriptor array、异步拷贝到设备，在 nonblocking stream 上运行 `LaunchGpuStagingCopies()`，最后记录 event。CUDA copy kernel 最多 128 blocks、每 block 256 threads，一个 block 循环处理若干 descriptors；源、目的和长度都 16 字节对齐时用 `uint4`，否则逐字节拷贝。限制 block 数不等于为推理保留固定数量 SM，也不等于没有 HBM 争用。

get 的 `Read()` 先完成某半区的 transfer callback，再只对成功 key 发起 scatter；下一半区的 transfer 可与前一个 scatter 重叠。put 的 `Write()` 先 gather 当前半区，提前发起另一半区 gather，然后等待当前 gather event，才把当前半区送入同步返回结果的 transfer callback。`Coalesce()` 返回前等待两个 kernel events，因此不能把高层 API 描述为“返回后 scatter 还随意进行”的 fire-and-forget 模式。推理 kernel 写源数据/读目标数据的跨 stream 排序仍须调用者保证，这里没有自动插入应用 producer stream 的 event。

错误处理必须分层看。失败 transfer 的 staged get key 不参与 scatter；CUDA launch/event 错误会关闭该 client 的 staging，并把尚不能确认的数据标失败。若两半区都在隔离期，余下 key 回到原 per-part 路径。析构时若仍在隔离期则保留大 buffer，避免立即释放；没有解除尚在飞 DMA 的统一完成协议。

已核 `TransferEngineOperationState::wait_for_completion()` 在约 60 秒时设置失败返回，当前路径没有相应取消动作；`Send()` 只根据 callback 耗时与失败结果设置隔离截止时间。隔离过期后 `PickHalf()` 即可再次使用，不查询原传输完成状态；小于 55 秒的失败也不自动隔离。状态查询失败时提前返回的路径与仍在飞请求之间是否有底层保证，仍需故障注入确认。不能把“等一段时间”当成内存生命周期的最终证明。

### 调用逻辑

```text
RealClient::batch_get_into_multi_buffers_internal()
  ├─ 校验目标长度、选择replica → duplicate key去重
  └─ coalesce_nvlink_get()
       └─ GpuStaging::Read() → Coalesce()
            ├─ BuildPlan()：分出staged / per-part key
            ├─ Prepare()：首次分配注册双半区buffer
            ├─ Direct()：不合格key走原BatchGet
            └─ 每个staged batch
                 ├─ PickHalf() → 等上次scatter event → Pack()
                 ├─ Send(read) → Client::BatchGet(每key一个slice)
                 ├─ 按key结果只给成功项Launch(scatter)
                 │    └─ descriptor H2D → copy kernel → record event
                 └─ 下一半区transfer与上一scatter重叠
            └─ 等两个kernel events → 恢复原key结果位置 → duplicate fan-out

RealClient::batch_put_from_multi_buffers_internal()
  └─ coalesce_nvlink_put() → GpuStaging::Write()
       ├─ BuildPlan() → Pack(A) → Launch(gather A)
       └─ 处理ready batch A
            ├─ 在另一半区先Launch(gather B)
            ├─ 等A的gather event
            ├─ Send(write A) → BatchWriteFromMultiBuffers / BatchPut
            └─ 下一轮处理B；晚失败则隔离对应半区
```

图中 transfer callback 与 kernel event 是两种不同的完成条件；只等 staging stream 不能证明别的 transport 的超时 DMA 已停止。

### 证据与实验

完整 10 文件 diff 已读，包括 553 行 `gpu_staging.cpp`、44 行 copy kernel、352 行测试以及 RealClient 接入。另读相同 SHA 的 `real_client.cpp` 调用前后校验、去重和结果映射，`transfer_task.cpp` 826-1049 行状态与超时实现。

作者实验：GB300 节点、reader 同 socket 的 EGM provider；每对象 64 层 × (64 KiB + 8 KiB)，即 128 parts、4.5 MiB/key；每次调用 1024 keys，约 4.8 GB。get 为 5 次中位数并逐字节核对，put 为进程第二次调用。stock get 318 ms/15.2 GB/s，staging 35 ms/139 GB/s；stock put 315 ms，staging 46 ms。连续单 part 参考为 get 29 ms/165 GB/s、put 34 ms。第二台 GB300 机器也测到类似 get 结果，但“在另一节点上测试”不能解释成跨节点网络传输评测。

作者给出的测试环境为 CUDA 13.1、aarch64、NVIDIA PyTorch 25.12；五个 GTest 使用真实 GPU allocation/kernel 配合 FakeStore 的同步 cudaMemcpy，不是实际 NVLink 故障模拟。测试覆盖随机对齐/非对齐布局、失败位置、未注册对象和双半区隔离 fallback。隔离测试把 `late_failure_ms=0`、隔离设为 600 秒，只验证早期失败后的选路，未制造隔离过期仍迟到的 DMA，也未测真实取消协议。

另有作者报告的 stock/coalescing 互读与 vLLM 生成 token/logprob 一致性，但模型未明确披露，而且 serving 检查发生在后续 staging refactor 之前。没有目标三模型吞吐/TTFT 对照，没有在本 Mac 复现 GPU 实验。本次来源没有可下载的关键原图，保留调用图和固定代码证据。

### 适用性与局限

适合对象总量不变、每 key 被拆成许多小片段且 NVLink 提交成本占主导的 Store KV 加载/保存；不等于 Mooncake 所有 P→D 直接 RDMA 发送都会获益。不能与 [[agent/research/inference/传输通讯/同轨KV迁移与proxy GPU中转|Classic TE 同轨中转]] 混为一项：后者改变网络路径，本项在 Store client 合并提交。

相对修改 vLLM block layout，staging 保留既有对象和 attention layout，代价是额外显存、一次 GPU gather/scatter、descriptor 构造及同步。原本连续的 key、很大 key、非 NVLink、hot cache 等场景会 fallback。TP/DP、dtype 和层数如何影响收益需要模型测试；量化压缩后每 part 更小，提交成本占比可能更大，但这是推断。

还应与 [[agent/research/inference/传输通讯/KV向量传输的协作式proxy调度与MR生命周期|在飞传输与MR生命周期]]、[[agent/research/inference/传输通讯/NIXL barrier 的 PUT 完成语义与状态复用|PUT 完成与源复用]] 联合检查。高层失败返回、kernel event 完成、transport DMA 完成、内存可复用是四个不能互相替代的状态。

### 待验证

- 用真实 transport 注入超过 300 秒的迟到完成、早期 status-query 错误、client teardown 和重试；验证 buffer 不会在旧 DMA 完成前复用或释放，优先采用完成/取消握手而非仅计时。
- 在 DeepSeek/Kimi/GLM 的实际 MooncakeStoreConnector、不同层数/量化/并发下测 end-to-end TTFT、TPOT、GPU HBM流量和CPU binding成本，单独列 cold allocation 与 steady state。
- 覆盖 get 多副本筛选、重复key fan-out、put session/key hint子集、混合设备以及调用者stream未同步等边界。
- 量化额外约512 MiB显存与GPU copy kernel对decode并发的代价；不要只优化传输GB/s。

### 可追溯证据
- [code_verified] 双半区、event等待、每key结果及按时间隔离均存在；隔离过期按时钟复用，未查询原DMA完成。：[证据](https://github.com/kvcache-ai/Mooncake/blob/6389275738adbda31c068bc3db5bd19dbcc1d733/mooncake-store/src/gpu_staging.cpp)，锚点：BuildPlan, Launch, Send, Coalesce, Read, Write and destructor (553 lines)
- [code_verified] get使用筛选后的NVLink replica并去重；put核protocol/重复key/子集配置，不能把Get单replica解释为全局唯一副本。：[证据](https://github.com/kvcache-ai/Mooncake/blob/6389275738adbda31c068bc3db5bd19dbcc1d733/mooncake-store/src/real_client.cpp)，锚点：coalesce_nvlink_get/put; batch_get_into_multi_buffers_internal lines 8683-8790 and 9005-9065
- [code_verified] 约60秒wait timeout设置失败返回，该路径没有取消握手；提前status-query失败也需检查在飞操作生命周期。：[证据](https://github.com/kvcache-ai/Mooncake/blob/6389275738adbda31c068bc3db5bd19dbcc1d733/mooncake-store/src/transfer_task.cpp)，锚点：TransferEngineOperationState lines 826-1049
- [code_verified] callback等待future并校验checksum；hot cache异步处理slices与staging复用有生命周期冲突，因此禁用有依据。：[证据](https://github.com/kvcache-ai/Mooncake/blob/6389275738adbda31c068bc3db5bd19dbcc1d733/mooncake-store/src/client_service.cpp)，锚点：BatchGet lines 2039-2077; WaitForTransfers 3094-3121
- [code_verified] 测试用真实CUDA内存与FakeStore同步copy，隔离测试不包含超期迟到DMA，不能证明任意故障安全。：[证据](https://github.com/kvcache-ai/Mooncake/blob/6389275738adbda31c068bc3db5bd19dbcc1d733/mooncake-store/tests/gpu_staging_test.cpp)，锚点：five GTest cases; FakeStore; TransferThatFailsLateQuarantinesItsHalf
- [author_reported] GB300同socket EGM、128parts/key、1024keys调用下作者报告get318→35ms、put315→46ms；serving检查为历史refactor前且模型未披露。：[证据](https://github.com/kvcache-ai/Mooncake/pull/5439)，锚点：Results and How Has This Been Tested

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-14c9f3f4a5989ecb6f:end -->
