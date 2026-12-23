# MoE输出归约与decoder残差链的责任边界

<!-- fetch-tech:evidence-ed7f219d36190fcfca:begin -->
## 2026-11-22 · [Bugfix] deepseek_v32: honor the decoder's deferred MoE all-reduce on the naive all2all path

来源：[原文](https://github.com/vllm-project/vllm/pull/62947) | 原始日期：2026-10-21T17:11:27Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-11-22|2026-11-22]]

### 问题与结论

2026-11-22历史补读vLLM #62947，原始2026-10-21，当前open；固定head `896315ae5b38c5a3da2526344cd4565c2756e42e`。完整两文件diff、新增180行测试、decoder/model末层、MoE factory/runner/config和naive prepare/finalize上下文已读，另核issue #62945报告。

DeepSeek_v32 NVIDIA decoder要求MoE返回未TP归约的结果，把all-reduce融合进下一层RMSNorm；naive allgather/reducescatter组合却可能让runner再做一次late all-reduce。第一次得到跨TP总和后，下一层再次对相同总和归约，MoE进入残差的贡献可乘TP大小。补丁只恢复naive非SP路径的defer标志，不修改collective数值算法。

直接GPU证据是旧vLLM0.32 wheel上的等价单行修改，GLM-5.3-NVFP4、TP4×PCP2从20题GSM8K 0.00回到0.85；不是当前head实测，也不是完整benchmark。新增测试明确保留self-reducing combine在decoder侧的已知后续问题，不能把20项通过称为全并行配置修复。

### 技术实现

#### reduction属于哪一层

`DeepseekV32DecoderLayer`创建`DeepseekV2MoE(reduce_results=False)`。非SP且不是首层时，input norm调用`fused_allreduce_rms_norm`来归约上一层MoE输出；模型末层也在final norm执行它。attention o_proj同样返回未归约输出，post-attention norm负责自己的归约，两种归约不能混淆。

factory旧公式`skip_final_all_reduce = !reduce_results && !use_all2all_kernels && !SP && zero_expert_type is None`。但`use_all2all_kernels`由EP与DP/PCP/SP组合决定，不等于combine一定完成TP归约。naive prepare/finalize的`output_is_reduced()`返回False；token dispatch/combine的allgather/reducescatter不能只因名字带reduce，就推断与decoder下一层的TP归约同义。

新增`_defer_moe_allreduce(moe_cfg)`仅在`use_ag_rs_all2all_kernels && !is_sequence_parallel`置True，MoE构建后调用一次。no-all2all本就由factory defer；SP由自身布局处理；DeepEP/NIXL/MoonEP/NVLink等自归约combine不能无条件设置skip，因为runner有`skip_final_all_reduce`不得与pre-reduced fused output共存的断言。

runner的`_maybe_reduce_final_output`只在非SP、未skip、有TP或EP、结果尚未归约时all-reduce。补丁令naive路径跳过此步，后续decoder norm仍按原契约归约一次。不涉及权重、KV-cache量化或PD KV传输格式。

#### 已知未覆盖角落

测试矩阵中的NVLink TP>1非SP一格，注释明确：runner不重复归约并不意味着decoder不会再次归约已reduce输出，仍需zero_mlp_output等后续处理。helper保守保留该路径原行为，不解决它。测试里output_is_reduced的backend值部分是按源码镜像的stub，不执行真实EP通信。

naive路径已有的`_comm_region`在无DBO时使用调用stream；Graph capture也保留capture stream；DBO eager才切comm并在退出时等待compute同步，且该能力只报告ROCm验证。此次NVIDIA修复没有新增async event或改变这些同步点，不能顺带宣称NVIDIA DBO已验证。

### 调用逻辑

```text
构造NVIDIA DeepseekV32DecoderLayer
  └─ DeepseekV2MoE(reduce_results=False)
       ├─ factory按parallel config计算skip_final_all_reduce
       └─ _defer_moe_allreduce()
            └─ naive AG/RS且非SP → 恢复skip=True
层i forward
  ├─ attention → post-attention fused_allreduce_rms_norm
  └─ MoE prepare/experts/finalize
       ├─ naive token dispatch/combine，output_is_reduced=False
       └─ runner._maybe_reduce_final_output
            ├─ 修复前该配置可能late all-reduce
            └─ 修复后skip → 返回未TP归约结果
层i+1 input norm（或末层final norm）
  └─ fused_allreduce_rms_norm → 归约一次并合并residual
```

这里刻画归约责任，不把所有backend的combine视为同一通信。GPU完成仍依赖现有collective/stream顺序。

### 证据与实验

固定[model.py](https://github.com/vllm-project/vllm/blob/896315ae5b38c5a3da2526344cd4565c2756e42e/vllm/models/deepseek_v32/nvidia/model.py) helper/构造/forward/final norm；[runner](https://github.com/vllm-project/vllm/blob/896315ae5b38c5a3da2526344cd4565c2756e42e/vllm/model_executor/layers/fused_moe/runner/moe_runner.py) L483-517；factory L245-250及config L1035/L1074；`prepare_finalize/naive_dp_ep.py`中`output_is_reduced=False`、dispatch/combine。

测试10种(tp,pcp,dp,ep,backend,sp)配置×2类断言共20项，使用真实config构造与runner late-reduce函数、stub group和counting all-reduce。验证helper flag与没有runner重复调用；states为零tensor，不能验证非零结果或真实collective数值。作者CPU main `4a3ee9a0`/Torch2.14.1+cpu报告20过；未修main导入helper失败，不同于真实GPU红测。

issue GPU对照：单机8×RTX PRO6000 Blackwell Server，Ubuntu22.04.5，Torch2.13.0+cu130，CUDA runtime13.0.88，driver580.159.03，FlashInfer0.7.0.post1，vLLM0.32.0。GLM-5.3-NVFP4、TP4 PCP2 DCP1 EP on、MRV2、enforce-eager，max-model-len65536、max-seqs16、max-batched-tokens8192、KV请求fp8_e4m3在SM120转fp8_ds_mla。GSM8K20题、5shot、max-output256，greedy；同节点原版0.00，等价单行site edit0.85。FP8 dtype/attention backend更换未救复现。autotune bypass在A/B两边相同，但需补不绕过的对照。

另有0.31/B200失败记录，环境未完整保留；TP4 PCP关闭0.70、TP1 PCP4 0.90、TP2 PCP2 0.60不是同条件大型统计。只有20题，未给时延/吞吐改善，不称精度达标或性能提升。报告的pip/conda/NCCL版本多处不同，不从环境变量挑一个声称实际加载库已确认。本Mac未执行外部代码，无关键原图。

### 适用性与局限

直接关联使用该NVIDIA decoder的GLM-5.3与DeepSeek DSA路径；不等于GLM-5.3-Flash所有特化实现，也没有Kimi或H3证据。P/D两侧若采用不同TP/PCP/EP布局，应分别检查reduce责任，不能用单卡/TP1通过放行多卡部署。关联[[agent/research/inference/调度与系统/MoE通信缓冲区的SP容量与Graph分桶|MoE SP与Graph分桶]]，容量契约与归约契约均须由模型、factory和backend一致表达。

### 待验证

- 固定当前head进行真实naive AG/RS GPU回归，比较非零hidden states与reference，补Graph和PP边界。
- 针对self-reducing combine单独验证decoder后续归约，不能只看runner assert未触发。
- 扩完整任务集、长prompt与不同并发，记录量化权重/KV/TP/PCP/DP/EP和实际backend；保留小样本对照局限。
- 长期让factory结合reduce_results及output_is_reduced表达所有权，核避免model-specific helper与未来runner重构失配。

### 可追溯证据
- [code_verified] 仅naive AG/RS非SP恢复skip，下一层或最后norm继续执行deferred归约；不修改KV/权重。：[证据](https://github.com/vllm-project/vllm/blob/896315ae5b38c5a3da2526344cd4565c2756e42e/vllm/models/deepseek_v32/nvidia/model.py)，锚点：_defer_moe_allreduce、MoE构造、层间forward及final norm
- [code_verified] factory use_all2all不等于output已TP归约；naive输出False，runner skip不能与自归约输出共存。：[证据](https://github.com/vllm-project/vllm/blob/896315ae5b38c5a3da2526344cd4565c2756e42e/vllm/model_executor/layers/fused_moe/runner/moe_runner.py)，锚点：L483-517；同SHA layer.py L245、config.py L1035/1074、naive_dp_ep.py
- [code_verified] 20case使用stub backend/collective，测试注释保留NVLink TP>1非SP decoder重复归约角落；不是完整GPU输出证明。：[证据](https://github.com/vllm-project/vllm/blob/896315ae5b38c5a3da2526344cd4565c2756e42e/tests/models/deepseek_v32/test_moe_deferred_allreduce.py)，锚点：完整180行，_GRID与runner计数断言
- [author_reported] 8RTX PRO6000、GLM5.3 NVFP4、TP4PCP2EP eager，20题GSM8K从0到0.85；等价wheel site edit，非当前head完整验证。：[证据](https://github.com/vllm-project/vllm/issues/62945)，锚点：同节点0.32.0 A/B及Caveats

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-ed7f219d36190fcfca:end -->
