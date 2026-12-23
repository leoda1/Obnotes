# NCCL任务分桶顺序与symmetric回退调优

<!-- fetch-tech:evidence-e5639f186966161a70:begin -->
## 2026-11-15 · Restore size-bin order after symmetric fallback

来源：[原文](https://github.com/NVIDIA/nccl/pull/2594) | 原始日期：2026-11-13T08:07:27Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-15|2026-11-15]]

### 问题与结论

2026-11-15补读NCCL #2594（11月13日创建，当前open）。固定head `b4c156d29510bf2051aea36f18663041cf0edd4a`，base `ad2d192c1f279aefcaf340f67e07880b65a1116b`。完整两文件diff，固定SHA的enqueue/comm sorter/symmetric scheduler上下文，以及#2593完整复现与host测试源码均静态核读，未执行。

问题在CPU planner的任务排序：symmetric候选使用LIFO分组，fallback回legacy后可能不再按size-bin降序；下游再LIFO反转却假设得到升序。一旦大任务在前，单边`nextBytes < 4*firstBytes`会把很小任务纳入同一tuning batch，改变协议、channel和chunk划分。

修复重排fallback剩余列表，保留每bin输入相对顺序。**这是排序约束修复，不是数据损坏证明或普遍加速。** 合法FP32归约顺序不同本可出现roundoff，作者用取消相加放大可见性来定位planner变化，没有崩溃、hang或非有限输出。

### 技术实现

#### 两次LIFO使下游依赖顺序

`ncclTaskCollSorterDequeueAll`先取出按大小bin降序的链表，并清空sorter。`ncclMakeSymmetricTaskList`把候选按(fn,op,type,registration)压入LIFO；最终无法选symmetric kernel或有sysmem segment等情况，将相应列表追加回remain。remain里的先后顺序未必保持最初大小bin次序。

`ncclPrepareTasks`随后按(fn,op,type)再次LIFO分组。它期待输入降序，得到近似升序。聚合时以第一个任务为anchor，只检查后继 `<4×anchor`，并尊重`aggIsolate`。如果降序约束已坏，大任务先出，小任务必然满足这个单边界，导致它们共享`ncclGetAlgoInfo`计算出的protocol/nMaxChannels/nWarps等。

#### 新sort是按bin稳定，不是精确字节排序

新增`ncclTaskCollSorterStableSort`先反转remain，再用原`Insert`按trafficBytes入bin，最后DequeueAll。Insert在每bin头插，前一次反转抵消bin内LIFO，保持**symmetric处理之后输入列表**的bin内顺序；不保证恢复所有任务最初提交tie顺序。

原sorter以1KiB为单位、1GiB上限、每2次幂区间4个bin做粗排序。小于1KiB或clamp到1GiB的任务会合bin，不能把注释“size descending”理解为严格按每个字节降序。sorter自引用指针不可memcpy移动；新helper复用已清空对象，调用前空的前提由前次DequeueAll满足。

只在`comm->symmetricSupport && !comm->p2pCrossClique`的symmetric处理后调用，重排剩余legacy列表，不碰已选中的collSymTaskQueue，不改任务计数、GPU kernel、公开API和同步。额外操作是host链表反转/入bin/出队，没有新分配。

### 调用逻辑

```text
ncclGroupStart/End累积collective任务
  └─ ncclPrepareTasks
       ├─ collSorter.DequeueAll → 原size-bin降序，sorter清空
       ├─ symmetricSupport && !crossClique
       │    └─ ncclMakeSymmetricTaskList
       │         ├─ 候选按类别LIFO → 选择symmetric queue
       │         └─ fallback追加remain（顺序可能变化）
       │    └─ 新StableSort(remain)
       │         ├─ 反转链表
       │         └─ 原Insert按bin头插 → DequeueAll
       ├─ 按(fn,op,type)再次LIFO → 近似大小升序
       └─ 相邻任务<4×anchor且非aggIsolate → aggregate
            └─ ncclGetAlgoInfo → 回写protocol/channel/warps
                 └─ 后续schedule和设备launch（本patch未改）
```

### 证据与实验

代码：`src/enqueue/enqueue.cc` L477-565；`src/include/comm.h` L411-499；`src/scheduler/symmetric_sched.cc` L94-144、210-284。#2593的源码和日志已读，但作者保存的完整原始样本未全部取得。

| 作者条件 | 结果/边界 |
| --- | --- |
| 平台 | 单节点8H200、NV18、CUDA13.0.48、GCC13.3；driver570.148.08+compat580.65.06；NCCL2.29.7与2.32.6源码构建 |
| 复现 | C API、未注册in-place FP32 SUM；group内5160元素加26936704或107416448元素，Ring、NVLS/MNNVL/IB关闭，cuMem0/1，SYM_KERNEL unset |
| 输入 | ranks常量[0,1e-8,1,-1,0,0,0,0]；不同plan约1e-8差异，各arm3次可重复且所有rank一致 |
| 日志 | 小AllReduce由LL/channel0变Simple/channel23；大AllReduce仍Ring/Simple但partition不同，说明最终不是symmetric kernel也可被前序选择影响 |
| patch | 两版本、两尺寸grouped cuMem0/1与原cuMem0逐位匹配；separate-call controls不变；不是全计划bitwise保证 |
| host回归 | 实际comm.h的507case：空/单节点链表、同bin、clamp、pointer守恒、复用、500随机列表；PR不新增测试文件，源码在issue |
| 性能 | 每臂10warm+50测量，3种交错顺序共150sample；2.29.7 cuMem1原2.2991→2.2813ms（-0.77%），2.32.6原2.2918→2.3121ms（+0.88%） |

计时为两grouped calls的最大rank CUDA-event interval，包含可能的host提交间隙/到达等待，非纯kernel时间。变化与run间波动相当，无统计成立的提速或普遍性能中性结论。未覆盖registered symmetric buffers、混合成功symmetric/fallback、多节点或所有collectives。

源码没有可用原图，不把日志数字绘成伪性能图。NCCL_SYM_KERNEL空字符串绕过在2.29.7有效、2.32.6无效，不能作为通用部署建议。

### 适用性与局限

DeepSeek/Kimi/GLM的TP/EP若在group内包含不同尺寸collective，值得检查此planner路径；本复现无模型，不报告任何模型吞吐/精度收益。P/D网络或NIXL不由此改变，cuMem/symmetric功能也没有整体关闭。

它与 [[agent/research/inference/kernel计算/MegaMoE的Graph重放代际与combine完成语义|MegaMoE旧ready]] 不同：后者可能提前读未完成数据；本条是host调度约束与浮点执行顺序，不应合并称为通信数据损坏。

### 待验证

- 同时包含成功symmetric与fallback任务，检查指针守恒、计数及选中queue不变；补registered buffers和多节点。
- 在目标模型真实group流量中记录size-bin、protocol、channel/chunk及TTFT/ITL，避免从synthetic数值差异推断模型质量。
- 测不同collective/dtype/redop、同bin不同byte数、clamp大任务与aggIsolate，确认排序前提完整。
- 取得原始150样本及重复run统计后再判性能；保留原base与fixed head，不把open PR当正式release功能。

### 可追溯证据
- [code_verified] 复用空sorter反转后入bin，恢复稳定bin降序；下游LIFO与4x单边聚合依赖该顺序。：[证据](https://github.com/NVIDIA/nccl/blob/b4c156d29510bf2051aea36f18663041cf0edd4a/src/enqueue/enqueue.cc#L477)，锚点：L477-565；src/include/comm.h L411-499
- [code_verified] 候选处理可打乱remain，补丁不动已选symmetric queue和计数。：[证据](https://github.com/NVIDIA/nccl/blob/b4c156d29510bf2051aea36f18663041cf0edd4a/src/scheduler/symmetric_sched.cc#L94)，锚点：L94-144候选LIFO；L210-284 fallback追加与已选queue
- [author_reported] 8H200/FP32 SUM grouped复现，507host cases；无模型或跨节点测试，不把1e-8差异写成数据损坏。：[证据](https://github.com/NVIDIA/nccl/issues/2593)，锚点：完整synthetic C API与host_sort_test源码、sanitized日志
- [author_reported] 150samples/arm最大rank两call CUDA interval，-0.77%/+0.88%在重复波动内，无统计确证加速。：[证据](https://github.com/NVIDIA/nccl/pull/2594)，锚点：Validation / Performance Impact

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-e5639f186966161a70:end -->
