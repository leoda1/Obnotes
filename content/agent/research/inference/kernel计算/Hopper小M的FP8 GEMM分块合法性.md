# Hopper小M的FP8 GEMM分块合法性

<!-- fetch-tech:evidence-8a92b8b2976e4dd21c:begin -->
## 2026-12-23 · [Fix] SM90 heuristic offers block M 16/32 to the FP8 1D1D kernel (JIT failure for M <= 32)

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/455) | 原始日期：2026-09-22T00:31:06Z | 状态：closed | 日报：[[agent/research/weekly/2026-Q4#2026-12-23|2026-12-23]]

### 问题与结论
9月22日的 DeepGEMM #455 在 H200 上发现，M 很小并不意味着内核允许同样小的 BLOCK_M。作者的例子是 M/N/K=27/5744/7936：代价模型选中 32×56 分块，但 1D1D 模板无法编译。12月14日的记录仅为代码核对；本次按保存的固定版本补读。此前记录为关闭未合入，未核查今日分支。

### 技术实现
固定版本的 SM90ArchSpec::get_layout_candidates 为 Normal、Batched 和 KGroupedContiguous 建立 M 方向候选。原先只要 M≤32 就添加 32；M≤16 时还添加 16。补丁在两次添加外检查 kernel_type != Kernel1D1D。对于 FP32 输出的 1D1D 路径，余下 64 和 128 分别对应一组、两组 math warpgroup。其他支持小 tile 的分支保留原有选择，未改 block N 的枚举。这里改变的是 JIT 输入合法域，不是补零、切分输入矩阵或修改量化格式。

### 调用逻辑
```text
SM90 FP8 GEMM 描述符（形状、输出类型、kernel 类型）
  └─ SM90ArchSpec::get_layout_candidates
       ├─ Kernel1D1D → 不添加 BLOCK_M=16/32
       └─ 其他支持的小 M 路径 → 保留紧凑候选
            ↓ 合法 layout 参与代价比较
          JIT 实例化 → 通过分块静态检查后执行
```

### 证据与实验
已核对固定 head `95880a39794f6e2b1569dd8a2674ed453074ebd0` 的启发式源码与两个文件的完整 diff。回归增加 M=16/32、N=4096、K=7168 的 FP32 累加用例，以及 SM90 专用的 8 组、M=16、N=2048 的 k-grouped 形状。作者报告 H200、CUDA 13.0、PyTorch 2.11.0+cu130 下，前两例分别为 19.2 和 17.8 µs，仅为 cuBLAS 性能的 0.81 和 0.90 倍；原路径在该形状下编译失败，没有可比较的修复前执行时间。证据来自代码和测试日志，无关键原图；本机未运行 GPU 实验。

### 适用性与局限
回归覆盖权重梯度和 k-grouped GEMM，不是模型服务基准。对 DeepSeek、Kimi、GLM 的 decode，必须先确认使用相同的架构、kernel 类型、累加格式和矩阵形状。不要把这个问题与 [[agent/research/inference/kernel计算/低负载MoE专家的masked GEMM分块|masked GEMM 的空专家调度]] 混为一谈：后者解决已经可执行的工作如何分配给 CTA。

### 待验证
先确认目标发布版是否已用其他改动排除非法分块，再从实际推理 trace 对照 M 与 kernel 类型。若命中，分别测首次 JIT 成功率、缓存命中后的执行时间以及服务端 TPOT；三者不能互相替代。

### 可追溯证据
- [code_verified] 1D1D 分支过滤 16/32 行候选。：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/95880a39794f6e2b1569dd8a2674ed453074ebd0/csrc/jit_kernels/heuristics/sm90.hpp#L16-L36)，锚点：get_layout_candidates
- [author_reported] M=16/32 测得 19.2/17.8 µs，不能据此宣称快于 cuBLAS。：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/455)，锚点：Testing (H200)

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-8a92b8b2976e4dd21c:end -->
