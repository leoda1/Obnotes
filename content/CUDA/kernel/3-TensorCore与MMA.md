> 管什么：Tensor Core 指令怎么演进、矩阵片段在寄存器和 smem 里怎么摆、各种精度怎么选。

## 指令演进
mma.sync / wmma（sm80）→ wgmma（sm90）→ tcgen05（sm100）

## 数据布局

### ldmatrix

### 片段布局

CUTE 的 `TiledMMA` 描述输出矩阵元素如何分到线程及线程内的 accumulator 槽位。线程里的 `acc(i)` 是第 i 个逻辑片段元素，不能把 i 直接当矩阵行优先下标，也不等于机器寄存器编号。

`make_identity_tensor(make_shape(BM, BN))` 是坐标张量：`ids(m,n) = (m,n)`。它不是单位矩阵，不分配 BM×BN 个坐标的存储；底层 counting iterator 与 identity layout 按需计算坐标。

```cpp
auto ids = make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{}));
auto coords = mma.get_thread_slice(tid).partition_C(ids);
auto c = coords(i);  // acc(i) 对应的 tile 内 (row, col)
```

`get_thread_slice(tid)` 把线程编号转成 MMA 线程布局中的位置；`partition_C` 按 MMA atom 的 CLayout、线程平铺及 permutation 重排索引，再固定线程维度。对真实 C 张量做 partition 得到该线程的数据视图；对坐标张量做同样 partition，就得到该线程各元素的坐标。

这要求 accumulator 使用相同 TiledMMA 和 tile 形状，并保持原片段顺序。`partition_fragment_C(mma, shapeMN)` 与 `partition_C` 都通过 `thrfrg_C` 推导分片，因而值与坐标可用同一 i 对齐。仅断言两者 size 相等不能证明任意两个布局的顺序一致。

坐标是 tile 内坐标；全局位置还要加 tile 起点。边界 tile 的坐标张量仍覆盖完整 BM×BN，越界判断需另外处理。将 `acc(i)` 写到 `smem[row*BN+col]` 才是真实的数据重排；生成坐标视图本身不搬运矩阵数据。

## 精度与数据类型
