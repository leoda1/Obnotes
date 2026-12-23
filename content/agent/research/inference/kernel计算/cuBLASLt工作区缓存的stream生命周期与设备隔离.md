# cuBLASLt工作区缓存的stream生命周期与设备隔离

<!-- fetch-tech:evidence-2fceadaf35dfa022bf:begin -->
## 2026-11-19 · Fix unbounded cuBLASLt workspace cache for ephemeral streams

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/505) | 原始日期：2026-11-15T06:21:32Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-19|2026-11-19]]

### 问题与结论

2026-11-19完成归档，接续17日至18日已读代码。DeepGEMM #505原始日期2026-11-15，分析固定head `805259ac61f1c20b36e021586e4a56b8e0a83643`，提案仍需验证。旧实现为每个`c10::cuda::CUDAStream`永久缓存16MiB cuBLASLt workspace，频繁使用新stream会持续持有tensor及相关allocator块。

补丁引入最多16项LRU、capture时临时workspace，以及last-use event等待回收。方向是限制长期持有量，但新的raw `cudaStream_t`键丢掉device身份：进程级Runtime在多设备default stream句柄相同时可能命中另一设备的tensor。这是固定代码可推导的风险路径，尚未GPU复现；不应把提案作为可直接上线的修复。

### 技术实现

`get_cublaslt_workspace(stream)`先根据`stream.device()`建立分配options。环境开关`DG_USE_TEMP_CUBLASLT_WORKSPACE=1`直接临时分配；处于CUDA Graph capture也临时分配，不进入长期cache。否则以raw stream handle查表，命中则splice到LRU头并返回已有tensor。未命中且已满16项时，取LRU尾部、extract对应entry、同步它的last-use event，随后entry析构释放tensor持有关系，再分配新workspace。

`call_cublaslt_api`在current CUDA stream提交`cublasLtMatmul`后，才调用`record_cublaslt_workspace_use(stream)`记录event。这样正常成功路径上的回收等待的是最后一次使用，而不是尝试同步可能已销毁的stream句柄。满容量且尾部仍busy时CPU会阻塞，不能把LRU写成完全异步回收。Runtime析构先排空LRU再销毁自建cuBLASLt handle。

容量含义是`16 * 16MiB = 256MiB`长期cache中tensor的逻辑字节上限，不是进程总显存或allocator reserved上限。临时tensor、Graph私有pool、其他workspace/barrier cache和外部引用仍可能占内存。临时分支也不记录cache-entry event，安全性依赖相应stream allocator和Graph生命周期契约，补丁测试并未证明所有重放/销毁组合。

#### 设备身份风险

原map键是带device和stream ID的`c10::cuda::CUDAStream`；新map仅有raw handle。`runtime.hpp`末尾是一个inline `LazyInit<Runtime>`。固定DeepJIT子模块`2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43`的LazyInit只持有单个shared_ptr，并非按device建立Runtime。

设GPU0、GPU1都在默认stream调用该入口，raw handle同为默认值。GPU0首次分配后，GPU1查表会在新分配之前命中GPU0 tensor；即使options已经按GPU1构造，命中分支没有验证tensor.device，也不会使用这些options。若上层允许同进程跨设备调用，这可能形成wrong-device workspace/event路径。应测试并考虑`(device_index, raw_stream)`键或显式device隔离；此处不宣称现有完整多GPU部署已复现崩溃。

### 调用逻辑

```text
call_cublaslt_api(...)
  ├─ getCurrentCUDAStream() → stream
  ├─ Runtime.get_cublaslt_workspace(stream)
  │    ├─ temp环境开关 / capture → 临时tensor，不入cache
  │    ├─ raw stream命中 → LRU移到头 → 返回tensor（未核device）
  │    └─ 未命中
  │         ├─ cache满 → evict_lru_cublaslt_workspace()
  │         │    └─ extract尾entry → last_use.synchronize() → 释放持有
  │         └─ 当前stream设备分配16MiB → 插入map和LRU
  ├─ cublasLtMatmul(..., workspace, stream) → GPU异步使用workspace
  └─ record_cublaslt_workspace_use(stream)
       └─ 非capture/非temp → 同stream记录last_use event
Runtime析构
  └─ 逐项等待last-use并释放 → 销毁自建cuBLASLt handle
```

### 证据与实验

完整四文件diff及固定上下文已读，父版本`5081f8513af57e61696de4f4f04b0e707ffb503e`。主要证据是[runtime.hpp L90起](https://github.com/deepseek-ai/DeepGEMM/blob/805259ac61f1c20b36e021586e4a56b8e0a83643/csrc/runtime/runtime.hpp#L90)、[进程级LazyInit L168](https://github.com/deepseek-ai/DeepGEMM/blob/805259ac61f1c20b36e021586e4a56b8e0a83643/csrc/runtime/runtime.hpp#L168)、[cuBLASLt提交与记录 L73起](https://github.com/deepseek-ai/DeepGEMM/blob/805259ac61f1c20b36e021586e4a56b8e0a83643/csrc/jit_kernels/impls/smxx_cublaslt.hpp#L73)，以及`tests/test_lazy_init.py`新增子进程测试。

测试设计用BF16输入A(32,64)、B(48,64)，输出(32,48)：复用stream后cache为1；创建cap+8个stream后cache不超过16；temp模式cache为0。它没有比对输出数值，没有Graph capture/replay、多设备默认stream、峰值allocated/reserved或busy eviction延迟断言。PyTorch stream pool可复用原生stream，`del stream`不证明底层stream真的销毁。

作者明确表示没有CUDA toolkit/GPU，未编译extension、未跑这些测试、未复现原始OOM。Issue #504约每轮增加0.5GiB的描述是报告者观察，硬件、allocator及工作负载条件不足，不能当成修复后的节省数据。本Mac同样没有执行外部GPU代码。原来源无可用于该机制的关键图片，不附无关图。

### 适用性与局限

作用在调用cuBLASLt fallback的运行时scratch，不改变DeepGEMM主kernel数学、模型权重或KV精度。对DeepSeek/Kimi/GLM的适用性取决于真实是否使用该入口、stream churn及每进程设备数；不能推导固定吞吐收益或统一256MiB显存上限。PD两侧都可能受影响，但Graph-heavy decode尤其需要重放与销毁时序验证。

关联[[agent/research/inference/kernel计算/MegaMoE的Graph重放代际与combine完成语义|Graph重放代际与完成语义]]：这里event保护workspace回收，那里ready tag标识本轮结果，两者都是生命周期问题但不能互相替代。

### 待验证

- 首先跑双GPU同进程default stream测试，记录workspace.device和当前device，检查wrong-device命中；再测显式外部stream句柄复用。
- 对真实原生stream创建/销毁与PyTorch池化stream分别测试，确认LRU触发与OOM原因，不只看map大小。
- 覆盖capture、多次replay、graph析构、跨stream并发、busy eviction和运行时退出，验证输出数值、CUDA错误及同步开销。
- 记录allocated、reserved、Graph pool和总HBM峰值，固定GPU/驱动/CUDA/PyTorch/DeepGEMM版本；补正常cache、temp、补丁三组对照。
- 检查多host线程访问的同步契约，以及matmul成功但event record失败的异常清理；无证据前不把这些进一步称为已复现bug。

### 可追溯证据
- [code_verified] 16项LRU按raw stream查找，capture/temp bypass，event同步后回收；命中分支无device核对。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/805259ac61f1c20b36e021586e4a56b8e0a83643/csrc/runtime/runtime.hpp)，锚点：L90-139 get/record/evict workspace，L168 inline runtime
- [inferred] LazyInit持有单个shared_ptr而非device表；结合raw handle键可推导跨设备default stream碰撞风险，未GPU复现。：[证据](https://github.com/deepseek-ai/DeepJIT/blob/2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43/include/deep_jit/utils/lazy.hpp)，锚点：LazyInit::ptr与operator->
- [code_verified] 正常成功提交后记录同stream event；busy LRU回收会CPU等待，非无阻塞方案。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/805259ac61f1c20b36e021586e4a56b8e0a83643/csrc/jit_kernels/impls/smxx_cublaslt.hpp)，锚点：L73-106 workspace获取、cublasLtMatmul与record
- [author_reported] 作者没有编译或运行CUDA测试；新增测试只数cache项，缺多设备/Graph replay/输出值/峰值显存证据。：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/505)，锚点：作者验证声明；tests/test_lazy_init.py新增测试

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-2fceadaf35dfa022bf:end -->
