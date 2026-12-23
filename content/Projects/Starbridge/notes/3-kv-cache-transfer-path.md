按当前 SGLang `mooncake/conn.py` 说明：一个 KV chunk 到达 `transfer_worker` 后传输路径

## 路由顺序



worker 对 chunk 中每个 Decode session 取目标页索引，再按下列顺序选路:

| 条件                                           | 调用                                                         | 实际含义                                             |
| -------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------ |
| Prefill 页索引为空                                | 不传输                                                        | 返回成功，继续处理请求                                      |
| Prefill 是 MLA，或两端 attention TP 相同            | 目标开 HiSparse 时走 `send_kvcache_hisparse`，否则走 `send_kvcache` | 通用 KV 路径；是否跨层合批由 custom memory pool 决定           |
| attention TP 不同，且 staging、策略、目标 staging 区都可用 | `_do_staging_transfer`                                     | 先 gather 到 staging buffer，再整块传输，由 Decode scatter |
| 以上都不满足                                       | `send_kvcache_slice`                                       | 按目标 TP rank 切 head，逐层 K/V 发送                     |



注意判断顺序：HiSparse 只在“MLA 或两端 attention TP 相同”分支内检查；attention TP 不同的普通 MHA/GQA 不会因为 Decode 开了 HiSparse 就直接走 HiSparse 函数。Staging 若暂不可用会把 chunk 放回队列稍后重试；若 staging buffer 容量不够，则回退 `send_kvcache_slice`。空页只跳过主 KV；若这是最后一个 chunk，state 和 aux 仍会走各自发送流程。



## 四个机制



**MLA** 改变 KV 的存储形态：每层传的是压缩 latent，而非 MHA 的 K/V head 切片。SGLang 用 KV pool 类型判断 MLA；一旦为 MLA，即使两端 attention TP 不同也走 `send_kvcache` 通用路径。



**DSA/NSA** 在当前实现里使用 `NSATokenToKVPool`，它继承 `MLATokenToKVPool`，所以主 KV 同样走 MLA 通用路径。Indexer 的 K/scale 是独立的 `StateType.NSA`：在最后一个 chunk 由 `maybe_send_extra` 另发，不是主 KV 的 head slice。



**HiSparse** 是 NSA KV 的稀疏缓存路径；Decode host pool 按 token（page size=1）组织数据。`send_kvcache_hisparse` 把 Prefill 页索引和目标 chunk 范围都展开成 token 索引，再复用通用发送；它解决页粒度/索引映射，不做 TP head 切片。



**Custom memory pool** 是 Mooncake 使用的自定义 CUDA 内存池；它不决定走不走 slice，只在已经进入 `send_kvcache`/`_send_kvcache_generic` 后改变提交粒度。通用路径先用 `group_concurrent_contiguous` 把源、目标索引都连续的页并成 span；MHA/GQA 的 K、V 分开列出，所以是每层 K 和 V 各一个、共 `2L` 个 batch；MLA 每层一个 latent 条目，共 `L` 个 batch。



![[3-kv-cache-transfer-path 2026-10-26 19.57.49.excalidraw.svg]]
%%[[3-kv-cache-transfer-path 2026-10-26 19.57.49.excalidraw.md|🖋 Edit in Excalidraw]]%%