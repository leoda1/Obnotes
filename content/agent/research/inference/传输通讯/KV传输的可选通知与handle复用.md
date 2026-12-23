# KV传输的可选通知与handle复用

<!-- fetch-tech:evidence-642b1e0569f21db07b:begin -->
## 2026-11-14 · [UCCL] send transfer notification only when requested (#2429)

来源：[原文](https://github.com/ai-dynamo/nixl/commit/fed120d87ed46ff21a9973a16bfb14b10b5cfdd1) | 原始日期：2026-10-28T13:18:07Z | 状态：default_branch_commit | 日报：[[agent/research/weekly/2026-Q4#2026-11-14|2026-11-14]]

### 问题与结论

2026-11-14补读NIXL #2429的主干commit `fed120d87ed46ff21a9973a16bfb14b10b5cfdd1`（2026-10-28），parent `280c3a1cd8ae674449a9bf8b3d33b5479c37682b`。完整两文件diff、同SHA UCCL backend的post/check/getNotifs/genNotif及core的post/getXferStatus上下文已读。该改动已经在主干，不等于已确认某个正式wheel包含它。

UCCL插件原来在每次传输完成后都发消息：未请求通知时发空字符串，复用handle时可能重发旧消息。上层vLLM HiSparse把GPU和host KV拆成多个不带通知的READ，最后再发自己的`<req_id>:<n>`协议消息，多出的空通知会使解析失败。修复把“无通知”和“有通知但消息可为空”拆开，且每次成功post重置后端消息状态。

这是P/D的**控制消息正确性与请求可用性**，不改变RDMA数据布局、网络带宽或KV压缩。作者说明写“新增bool has_notif”，但实际合入代码是`std::optional<nixl_blob_t>`；本条以代码为准。

### 技术实现

#### absent、空消息与旧消息是三种状态

`nixlUcclReqH.notif_msg`从blob变为optional。successful vector READ/WRITE提交后，`postXfer`保存transfer_id，先`notif_msg.reset()`，再仅在`opt_args && opt_args->hasNotif`时赋值。后端未请求通知时状态为空；显式请求空字符串时optional仍有值，应照常发送。不能用`string.empty()`实现同样语义。

重置发生在底层提交成功之后，validation或UCCL错误返回之前不做该重置。修复保证的是成功repost不沿用旧后端通知；失败后的handle恢复、并发post/check不在两文件diff的证明范围。

#### core参数继承不能省略

`nixlAgent::postXfer`首先继承request创建时/前次记录的通知。传入extra_params且没有notif/hasNotif会清`req_hndl->hasNotif`；**extra_params本身缺省并不等于取消继承的通知**。随后core把归一化后的opt_args交给插件。应用层想关闭通知应按其API显式覆盖，而不是假设省略参数必然关闭。

core还禁止在前次status仍为IN_PROG时直接repost；它会先check，仍进行中则返回ERR_REPOST_ACTIVE。远端registration generation失效也会拒绝提交。这些是既有上层保护，不是本commit新增功能。

#### 数据完成与通知发送分别完成

`checkXfer`先调用`uccl_engine_xfer_status(conn,transfer_id)`。数据未完成返回IN_PROG；数据完成且optional absent直接SUCCESS；有值则通过SerDes的`msg`字段封装，再调用`uccl_engine_send_notif_v`，发送失败返回ERR_BACKEND。`getNotifs`负责反序列化消息，`genNotif`是独立显式发送接口。

后端发送成功后没有清optional，因此直接多次调用backend `checkXfer`可能再次发送。正常core `getXferStatus`只在IN_PROG时进backend并缓存返回状态；一旦SUCCESS，后续查询直接返回缓存结果。这说明幂等观察依赖调用层，不能把backend说成自行实现exactly-once。发送失败后的重试及网络侧重复/丢失也未获得exactly-once保证。

与 [[agent/research/inference/传输通讯/KV传输描述符批量与完成轮询|描述符批量与轮询]] 关联：减少轮询次数和控制通知次数是不同问题。与 [[agent/research/inference/传输通讯/无序RDMA的完成计数与逐层KV迁移|底层完成计数]] 对照：这里的可选应用通知不是GPUDirect可见性的替代品。

### 调用逻辑

```text
nixlAgent::postXfer(request, extra_params)
  ├─ 检查远端registration generation / 前次IN_PROG
  ├─ 继承request通知，显式extra_params可覆盖或关闭
  └─ nixlUcclEngine::postXfer(..., opt_args)
       ├─ 校验descriptor / MR → uccl_engine_{read,write}_vector
       ├─ 成功后保存transfer_id
       └─ optional.reset() → hasNotif则赋本次消息 → IN_PROG

nixlAgent::getXferStatus(request)
  ├─ 已终态 → 直接返回缓存status
  └─ IN_PROG → nixlUcclEngine::checkXfer
       ├─ uccl_engine_xfer_status == false → IN_PROG
       └─ true
            ├─ optional absent → SUCCESS，不发通知
            └─ optional有值（含空串）→ SerDes → send_notif_v
                 ├─ 失败 → ERR_BACKEND
                 └─ 成功 → SUCCESS → core缓存
远端 getNotifs → SerDes取msg → 上层请求协议解析
```

### 证据与实验

固定代码：`src/plugins/uccl/uccl_backend.cpp` L600-736提交/轮询，L751-799通知；`.h` optional字段；`src/core/nixl_agent.cpp` L1220-1310参数归一化与repost、L1353-1390终态缓存。只读必要上下文，不声称审计完整UCCL引擎。

| 作者报告 | 结果与边界 |
| --- | --- |
| 两agent混合READ通知 | UCX收到4条、空0；旧UCCL10条、空6；修复UCCL4条、空0 |
| vLLM disaggregated-prefill + HiSparse | GPU/host混合KV下prefill不再因空通知崩溃，模型、GPU、网络和完整配置未给出 |
| 代码测试证据 | 当前commit只改backend头与实现，无新增测试文件；描述提到的test script未随该diff提供 |
| 性能 | 没有吞吐/TTFT/ITL、通知时延或网络开销测量，不报告速度收益 |

本机未运行外部代码。源材料没有相关原始技术图，调用图说明已核对的控制流，不编造benchmark图片。

### 适用性与局限

DeepSeek/Kimi/GLM若用NIXL-UCCL、且一个逻辑KV请求拆成多个不带通知的READ，再由上层发送聚合通知，正好需要该语义。作者未说明实测模型，因此目标模型兼容性仍属按调用协议推断。其他backend不会自动因本commit改变；显式空消息仍可触发不接受空消息的应用，需要应用自身约束。

不能从此项推导远端写已对GPU可见、MR可注销、取消安全或断连恢复。通知“已提交发送”也不等于远端应用已消费。该patch修复成功post的状态遗留，保留现有错误返回与外部生命周期管理。

### 待验证

- 固定版本做同一handle的有消息A→无通知→消息B→显式空消息，分别测READ/WRITE、GPU/host混合descriptor。
- 经正常core重复getXferStatus验证不重复通知，再独立测试backend接口边界，避免两层性质混写。
- 注入提交失败、通知发送失败、远端重注册与超时，明确重试是否可能重复及哪些状态允许repost。
- 在三目标模型实际P/D引擎记录逻辑请求到多READ/聚合通知的映射与buffer生命周期。

### 可追溯证据
- [code_verified] 实际合入用optional，成功post后重置；absent跳过send，显式空消息保留；backend未自行清已发状态。：[证据](https://github.com/ai-dynamo/nixl/blob/fed120d87ed46ff21a9973a16bfb14b10b5cfdd1/src/plugins/uccl/uccl_backend.cpp#L681)，锚点：L681-736 post/check；L751-799 getNotifs/genNotif；header optional字段
- [code_verified] extra_params省略可能继承request通知；core只在IN_PROG进backend，终态缓存防正常重复通知。：[证据](https://github.com/ai-dynamo/nixl/blob/fed120d87ed46ff21a9973a16bfb14b10b5cfdd1/src/core/nixl_agent.cpp#L1259)，锚点：L1220-1310 repost及通知继承/覆盖；L1353-1390 getXferStatus
- [author_reported] 两agent UCX4/0、旧UCCL10/6、新UCCL4/0；缺模型/硬件配置和随diff测试脚本，无性能结论。：[证据](https://github.com/ai-dynamo/nixl/commit/fed120d87ed46ff21a9973a16bfb14b10b5cfdd1)，锚点：commit Testing表和vLLM HiSparse描述

### 本地图片
本次未获取可用关键图；不以装饰图替代证据。
<!-- fetch-tech:evidence-642b1e0569f21db07b:end -->
