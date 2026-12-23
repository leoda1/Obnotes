# FP4逐token量化的零行形状契约

<!-- fetch-tech:evidence-9e419981df6449d077:begin -->
## 2026-12-13 · Handle zero-row inputs in per-token FP4 quantization

来源：[原文](https://github.com/deepseek-ai/DeepGEMM/pull/522) | 原始日期：2026-11-25T07:37:20Z | 状态：open | 日报：[[agent/research/weekly/2026-Q4#2026-12-13|2026-12-13]]

### 问题与结论

2026-12-13 补读 DeepGEMM #522，原始 2026-11-25、11月29日更新，状态 open。head `22808d9611b6d6a2709df5d49e918b45b68845bb`，base `09e7d8e7edfb12b84042526bff814844b2c1dbbf`。实际 diff 仅修改 per_token_cast_to_fp4 的一行 reshape，已阅读固定 math.py 全文，核对 FP8 对照、FP4 packing 与反量化。

对于输入 [m,n]，m=0 时 view(0,-1,gran_k) 无法从总元素0唯一推出未知维度。输入准备因此会早于后续 GEMM 的空行路径失败。补丁将已有的 padded_n//gran_k 显式传入 view，得到完整的 [0,groups,gran_k] 形状。该结果支持空 token 分片的输入正确性分析，吞吐收益需要独立计时。

### 技术实现

设 g=gran_k，padded_n=ceil(n/g)×g，groups=padded_n/g。显式 view(m,groups,g) 在 m=0 时仍有确定的分组数。已有约束 n 为偶数，packed UE8M0 要求 use_ue8m0。输入补零至 padded_n 后沿 g 维取 amax，clamp 至1e-4，sf=amax/6，并按配置向上编码 UE8M0。

归一化值通过 _quantize_to_fp4_e2m1 映射到带符号4bit code，偶/奇元素打包到低/高 nibble。输出裁剪为 [m,n/2]。普通 scale 为 [m,groups]，packed scale 在 groups 不足4倍数时先用1.0补齐，再把4个 UE8M0 字节组成 int32，因此 shape 为 [m,ceil(groups/4)]。m=0 时这些 shape 仍须保留。该一行补丁保留原 packing 操作及布局。

cast_back_from_fp4 先恢复 nibble 与符号，再按 channel//g 读取对应 scale。padded groups 与真实 n 的关系需配套检查，尤其 small head 的 scale padding。FP8 converter 已在34行使用相同的显式 groups 形式，可作为仓内一致性依据。

### 调用逻辑

```text
per_token_cast_to_fp4(x, use_ue8m0, gran_k, use_packed_ue8m0)
  ├─ 计算 padded_n / groups → 补零到 [m,padded_n]
  ├─ view(m,groups,gran_k) → amax → sf → 可选 UE8M0
  ├─ _quantize_to_fp4_e2m1() → 两个 nibble 打包
  └─ 可选 scale padding / pack_ue8m0_to_int → packed values 与 scales
       └─ cast_back_from_fp4() 核验路径
            ├─ 可选 unpack_ue8m0_from_int
            └─ 解包 nibble → _dequantize_from_fp4_e2m1 → 乘分组 scale
```

该树表示已读工具函数的数据依赖，native FP4 GEMM 的调用方尚未在本次核实。

### 证据与实验

math.py 99–125行包含准备、显式 view、量化与输出布局，84–96行为 E2M1 code，155–167行为反量化。完整 diff 仅107行由推断 group 改为 padded_n//gran_k，没有新增测试文件。

作者报告 CPU/CUDA、rows=0/1/7、四种 width/granularity、packed/unpacked UE8M0 共48种通过，原分支16种零行失败。额外18种非空 CUDA case 的 values/scales 与原分支完全相同，MQA helper 空 query 的 head_dim64/128 形状符合预期。PR 描述未给全部四组宽度、GPU型号、PyTorch版本和可执行测试补丁，数字属于作者报告。本次没有执行下载代码或 GPU 测试。作者明确验证范围为 PyTorch input preparation，native FP4 GEMM 未启动。无性能数字及可下载实验原图。

### 适用性与局限

MoE 专家负载为空、DP 分片暂时零 token 等情景可产生 m=0，属于 DeepSeek/Kimi/GLM 采用该 FP4 输入工具时的潜在集成点。模型是否走此工具及 native kernel 对零行的完整契约尚未确认。该补丁没有提供模型量化精度、KV 压缩、PD 带宽或视频生成速度的证据。普通 torch E2M1 打包与具体 NVIDIA 原生 GEMM 的格式匹配仍需按调用入口核查。

### 待验证

固定环境重跑 m=0/1/7 的 width/granularity 组合，涵盖 n=0、非 gran_k 对齐但为偶数的 n、packed scales 的 padding。随后追踪真实 native FP4 GEMM 调用入口，在目标 NVIDIA GPU 上验证零行返回、非空数值与 graph capture，并在 serving 的空专家分片中检查端到端行为。

### 可追溯证据
- [code_verified] 显式 group 维度消除零行 reshape 歧义并保留 packing：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/22808d9611b6d6a2709df5d49e918b45b68845bb/deep_gemm/utils/math.py)，锚点：L99-L125
- [code_verified] 反量化按通道 group 访问 scales：[证据](https://github.com/deepseek-ai/DeepGEMM/blob/22808d9611b6d6a2709df5d49e918b45b68845bb/deep_gemm/utils/math.py)，锚点：L155-L167
- [author_reported] 作者48种准备路径通过与18种非空一致性，native FP4 GEMM 未运行：[证据](https://github.com/deepseek-ai/DeepGEMM/pull/522)，锚点：Validation

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-9e419981df6449d077:end -->
