> ref: https://z.ai/blog/scaling-pain
## 1. LayerSplit

ori：prefill 侧发送 1/cp 个 tokens 的 all layers 给 decode（假设 prefill 和 decode tp切分一致，不一致的话就是 scatter 过去）。
layersplit：prefill 发送all tokens 的 1/cp layers 给 decode

计算量没变化，好处就是kv cache 传输量不变的前提下，prefill 算完后长期保存的==全 token × 1/cp 层==的 kv。之前的实现里面 ag 结束后是==全 token x 全 layers 的 kv==。

![image.png](https://liuda-1370225914.cos.ap-beijing.myqcloud.com/obsidian/picgo/20261023144757732.png)

## 2. DSA 开 LayerSplit 后怎么发

[Scaling Pain 第 4 节](https://z.ai/blog/scaling-pain)的 LayerSplit 让各 CP rank 只持久保存部分层的完整序列 KV，计算时由该层 owner 广播。

发送责任从 **全部层 × 1024 tokens** 改为 **自己持有的层 × 全部 4096 tokens**。

DSA/MLA 保存压缩 KV，Decode 虽按 query heads 做 TP，每卡仍需要完整 latent。主 KV 走 `send_kvcache → _send_kvcache_generic`，将源目标同时连续的页合并为区间，==默认跨层合为一次 batch==。见 [conn.py:581](/Users/joker/Desktop/project/baai/sglang/python/sglang/srt/disaggregation/mooncake/conn.py:581)。

适配 LayerSplit 还要同步处理 indexer K+scale、全局层号与指针映射、owner 完成计数，并保证源缓存存活到 RDMA 完成。现有 indexer 状态通过 `StateType.NSA` 在最后 chunk 另发，见 [conn.py:1044](/Users/joker/Desktop/project/baai/sglang/python/sglang/srt/disaggregation/mooncake/conn.py:1044)。LayerSplit 本身不规定 batch 大小，也不保证跨机流量按显存节省比例下降。

传输的数据量如下，是不变的。![[2-cp-layer-split 2026-10-23 16.49.13.excalidraw.svg]]
%%[[2-cp-layer-split 2026-10-23 16.49.13.excalidraw.md|🖋 Edit in Excalidraw]]%%

## 结论
* 传输路径和大小和原神一致 不会影响 starbridge