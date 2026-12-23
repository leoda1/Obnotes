## basic component
> ppu 的人确定编译器里面是只控制到put或者get，所以 flagtree 内不能提供 bulk copy 功能

bulk 的指令由 FlagCX 的 `PlatformTraits<PpuPlatform>::Intrin` 提供，FlagTree 只负责把它链接进来、在 TLE 里包一层 builtin。
### flagcx

要新增：

| 文件 | 内容 |
|---|---|
| `flagcx/adaptor/include/device_api/ppu_platform_traits.h` | `PlatformTraits<PpuPlatform>`：`Intrin`、`Atomic`、`CoopOps`、`Clock`，照 `iluvatar_platform_traits.h` 写 |
| `flagcx/adaptor/include/device_api/ppu_comm_traits.h` | `using DeviceAPI = CommTraits<DefaultBackend<PpuPlatform>>;`（同 `iluvatar_comm_traits.h`） |
| `flagcx/adaptor/include/device_api/comm_traits.h` | 加 `#elif defined(USE_PPU_ADAPTOR)` → `#include "ppu_comm_traits.h"` |
| `bindings/ir/flagcx_device_wrapper_impl.h` / `flagcx_device_wrapper.h` / `public_symbols.txt` | 导出 bulk 的 `extern "C"` 接口 |
| `bindings/ir/ppu/Makefile` | 用 PPU clang 出 `libflagcx_device.bc`；模板 `bindings/ir/iluvatar/Makefile` |
| `makefiles/ppu.mk` | 接上 bitcode 的构建与安装 |

`Intrin` 里数据面的 4 条 bulk（rs kernel 用）：

| Intrin                   | 底层指令                                | 导出的 C 接口                                                                   |
| ------------------------ | ----------------------------------- | -------------------------------------------------------------------------- |
| `loadBulk16<CG>`         | `__ppu_global_ldcg_bulk_b32x4`      | `flagcxDevLoadBulk16Cg{Lo,Hi}(long long src)`                              |
| `loadBulk16<CV>`         | `__ppu_global_ldcv_bulk_b32x4`      | `flagcxDevLoadBulk16Cv{Lo,Hi}(long long src)`                              |
| `storeBulk16`            | `__ppu_global_stcg_bulk_b32x4`      | `flagcxDevStoreBulk16(long long dst, long long lo, long long hi)`          |
| `remoteStoreBulk16<NCP>` | `__ppu_remote_store_bulk_ncp_b32x4` | `flagcxDevRemoteStoreBulk16Ncp(long long dst, long long lo, long long hi)` |

- 地址和 16B 数据都用 int64 传：Triton 的 `extern_elementwise` 只收标量，load 一次只能返回一个标量，所以拆 Lo/Hi 两个函数（同 FlagGems `_ld_lo/_ld_hi`）。
- 810E 是 ppu001（`__HGGC_ARCH__=100`），intrinsic 不带 RTMD 参数；ppu0015 多一个 RTMD，用 `#if __HGGC_ARCH__ < 150` 分支（同 pccl `common_kernel.h:1076`）。
- 构建 bitcode 时要去掉函数上的 `target-cpu/target-features` 并加 `alwaysinline`（同 FlagGems `build_bulk_lib`），否则 Triton 里每 16B 都是一次真函数调用。
- 约束（写进接口注释）：一个 warp 的 32 个 lane 必须一起调用、地址落在同一块 512B 对齐的区域、不能带 mask；不带任何同步，写完的可见性由后面的 release 原子保证。

`Intrin` 的基础部分（FlagCX 控制面 signal/barrier/NetPut 在 PPU 上编得过、能工作的前提，照 iluvatar 那份）：

`simtWidth`、`fullMask`、`lane`、`lanemaskLt`、`activemask`、`syncwarp`、`popc`、`namedBarrierSync`、`spinBackoff`、`threadfenceSystem`（`__ppu_threadfence_system_uncache`，同 pccl）、`threadfenceDevice`（`__threadfence`）。

并列的 `Atomic`（load/store/fetchAdd/fetchOr/exchange/CAS/scopedFence，release+sys 必须编出 `smem.fence.sys` + `vmem.wbinv`）、`CoopOps::copy`（以后节点内 `flagcxDevNetPut` 用：循环 `loadBulk16<CG>` + `remoteStoreBulk16<NCP>`）、`Clock`。

两个 kernel 本身不经过 `NetPut` / `CoopOps::copy`：纯拷贝的步骤用 `load_bulk` + `remote_store_bulk` 和 `CoopOps::copy` 内部做的事一样，算完再发的步骤只能逐元素从寄存器发。

## flaggem kernel abstract to flagtree tle xx kernel

当前代码：`python/tutorials/tle/10-intra-node-rs-norm-ag.py`（commit `a31d23fc7`）。两个 kernel：`rs_norm_ag_ring_kernel`（:91）、`qkv_norm_ag_ring_kernel`（:206），共用 `RingComm`（:393）。

### use tl.store

```
kernel   nxt = _peer_ptr(peers, nxt_rank, dt, off)          # PPU：从 IPC 地址表 load，再强转成指针
         # nxt = tle.remote(ctx, shard_id=nxt_rank, ...)    # NVIDIA：→ flagcxGetIntraPointerC
         tl.store(nxt + offs, v, mask=m)
           │ PPU 后端 StoreOpConversion（LoadStoreOpToLLVM.cpp:446）
           ▼ TIX  ppu.st.global
           ▼ ppu-llc  vmem.st
signal   tl.atomic_xchg(flag, v, sem="release", scope="sys")
           ▼ ppu.atom.global.sys.release.exch → smem.fence.sys + vmem.wbinv + vmem.atm.swap
wait     tl.atomic_cas(flag, -1, -1, sem="acquire", scope="sys")
```

指针来源由 `USE_TLE` 选（:134 / :255）：PPU 现在 `RingComm(peer="auto")` 落到 ipc（cudaMalloc + CUDA IPC 地址表，`_CudaRT` :339）。读 peer 写进来的数据用 `.cg`：PPU 的 `ppu.ld` 只认 `.ca/.cg`（`LoadStoreOpToLLVM.cpp:376`），`.cv` 会被静默丢掉。

当前性能：
![image.png](https://liuda-1370225914.cos.ap-beijing.myqcloud.com/obsidian/picgo/20261109190644655.png)

### use bulk

这个实现里面存在一个问题就是 norm 计算完之后的数据在寄存器，需要一次写入远端。内存到内存的 put 做不到（数据得先写回本地才有 src 地址），所以用逐元素的 `remote_store_bulk` 直接从寄存器发，同 FlagGems `_rbulk_st`。

```
kernel   nxt = tle.remote(ctx, shard_id=nxt_rank, space="device", dtype=dt, offset=off)
         v   = tle.load_bulk(mine + o, cache="cv")            # 读 peer 写进来的 slot
         x   = tle.load_bulk(x_ptr + o)                        # 读本地 x/residual/w（cg）
         y   = v + x ...                                       # 逐元素计算
         tle.store_bulk(out + o, y)                            # 写本地
         tle.remote_store_bulk(nxt + o, y)                     # 写对端
         tl.atomic_xchg(flag, v, sem="release", scope="sys")   # signal 不变
           │
TLE builtin（python）
         检查形状：tile = V×16B，o = (arange(V)//32)*512 + ...，不带 mask
         pack/unpack：bf16 ↔ (lo, hi) int64
         按后端分派：PPU  → extern_elementwise("flagcxDevRemoteStoreBulk16Ncp", addr, lo, hi)
                    其他 → 普通 16B tl.store
         tle.remote：PPU 后端 lower 成 flagcxGetIntraPointerC（去掉 compiler.py:47 的拒绝）
           │
FlagTree PPU 后端
         distributed.py：extern_libs 加 libflagcx_device.bc
         compiler.py:532 link_extern_libs → irformatter + bulk ir fix → ppu-llc
           │
FlagCX bc（bindings/ir/flagcx_device_wrapper_impl.h）
  extern "C" flagcxDevLoadBulk16Cg{Lo,Hi}(src)          → Intrin::loadBulk16<CG>(src)
  extern "C" flagcxDevLoadBulk16Cv{Lo,Hi}(src)          → Intrin::loadBulk16<CV>(src)
  extern "C" flagcxDevStoreBulk16(dst, lo, hi)          → Intrin::storeBulk16(dst, U4(lo, hi))
  extern "C" flagcxDevRemoteStoreBulk16Ncp(dst, lo, hi) → Intrin::remoteStoreBulk16<NCP>(dst, U4(lo, hi))
           │
PlatformTraits<PpuPlatform>::Intrin（ppu_platform_traits.h）
  loadBulk16<CG>          → __ppu_global_ldcg_bulk_b32x4      → vmem.ld.bulk.b32x4（cg）
  loadBulk16<CV>          → __ppu_global_ldcv_bulk_b32x4      → vmem.ld.bulk.b32x4（cv）
  storeBulk16             → __ppu_global_stcg_bulk_b32x4      → vmem.st.bulk.b32x4.kp2
  remoteStoreBulk16<NCP>  → __ppu_remote_store_bulk_ncp_b32x4 → vmem.rmt.st.bulk.b32x4.kp2
```

## 升级需要增加的地方：从 tl.store 到 use bulk

### 1. FlagCX

1. 新建 `ppu_platform_traits.h` / `ppu_comm_traits.h`，`comm_traits.h` 加 `USE_PPU_ADAPTOR` 分支（见上面 flagcx 一节）。
2. `Intrin` 加 4 条 bulk，导出 C 接口并登记 `public_symbols.txt`。
3. `bindings/ir/ppu/Makefile` 产出 `libflagcx_device.bc`（去 target 属性、加 alwaysinline），`ppu.mk` 接进构建，安装到 `~/.flagtree/flagcx/`（或用 `FLAGCX_MODULE_PATH` 指定）。
4. 验证：在 lsa window 拿到的对端指针上跑 bulk 实测。之前的实测用的是 `cudaDeviceEnablePeerAccess` 的指针；pccl 自己的 symmetric kernel 在 lsa 指针上用 rmt bulk（`sym_reduce_kernel.h:658`），大概率可行，但要确认。

### 2. FlagTree PPU 后端

1. 新增 `third_party/ppu/backend/distributed.py`：定位 FlagCX 的 `.bc/.so/include`，`extern_libs` 加 `libflagcx_device.bc`（同 `third_party/nvidia/backend/distributed.py`、nvidia `compiler.py:158`）。
2. 删掉 `third_party/ppu/backend/compiler.py:47` 对 `tle.remote_pointers` / `tle.distributed_barrier` 的拒绝。
3. 补 TLE→LLVM：`TritonGPUToLLVM.cpp:112` 的 `TleLLVMConversionTarget` 注册 remote_pointers（device 空间 → `flagcxGetIntraPointerC`）的 pattern；通用实现在 `third_party/tle/dialect/lib/Conversion/TleToLLVM/LocalPointersOpToLLVM.cpp`，iluvatar 有独立副本 `third_party/iluvatar/tle/dialect/lib/Conversion/TleToLLVM.cpp`。signal/barrier 的 pattern 两个 kernel 暂时不用。
4. 把 FlagGems 的 `install_bulk_ir_fix`（b32x4 intrinsic 的指针类型修补）收进 `compiler.py` 的 irformatter 那一步（`make_hgbin`，:562），否则 ppu-llc 报 "Intrinsic has incorrect argument type"。
5. `tle_supported.py` 标上 `remote` 和新 builtin。

### 3. FlagTree TLE builtin（把 device api 封到 tle.* )

在 `python/triton/experimental/tle/language/` 下新增（例如 `bulk.py`，从 `__init__.py` 导出）：

| builtin | PPU | 其他后端 |
|---|---|---|
| `tle.load_bulk(ptr, cache="cg"\|"cv")` | `extern_elementwise` 调 `flagcxDevLoadBulk16{Cg,Cv}{Lo,Hi}`，`_unpack` 成 fp32 `[V, 2, 2, 2]` | 普通 16B `tl.load`（cv → `.cg`） |
| `tle.store_bulk(ptr, v)` | `_pack` 后调 `flagcxDevStoreBulk16` | 普通 16B `tl.store` |
| `tle.remote_store_bulk(ptr, v)` | `_pack` 后调 `flagcxDevRemoteStoreBulk16Ncp` | 普通 16B `tl.store` |

- 所有 extern 都 `is_pure=False`（store 没有被用到的返回值、peer slot 的 load 必须留在 wait 之后），lib 路径留空（bc 已由 `extern_libs` 链入）。
- pack/unpack 照搬 `FlagGems/src/flag_gems/fused/fused_rs_norm_ag.py:224-253`（`_bf16x2/_unpack/_word/_q/_pack`），先只支持 bf16。
- 编译期检查：ptr 是 `[V]` 的 int64 地址 tensor、V 是 32 的倍数；运行期地址对齐由 launcher 保证。
- 后端判断用 `triton.runtime.driver.active.get_current_target().backend`，非 PPU 回退，保证同一份 kernel 在 NVIDIA 上也能编过。

### 4. kernel 改造（`10-intra-node-rs-norm-ag.py`）

1. 指针：`RingComm` 在 PPU 上改走 tle 分支（`peer="tle"`，`tle.create_dist_tensor`），`_CudaRT` / `_RawCuda` / `_peer_ptr` 整套 IPC 路径删掉。
2. `rs_norm_ag_ring_kernel` 的数据面改成 FlagGems 的形状：一行拆成 `NT = H/8/V` 个 `V×16B` 的 tile（`tl.static_range(NT)`），`lane = ((tl.arange(0, V) // 32) * 512)`，不带 mask，`num_warps = V // 32`；替换 :121 的 `cols = tl.arange(0, BLOCK_H)` + `mask cols < H`。
3. 每处访存换成 builtin：

| 步骤 | 现在 | 换成 |
|---|---|---|
| RS step 0 | `tl.load(x)` → `tl.store(nxt)` | `load_bulk(x)` → `remote_store_bulk(nxt)` |
| RS step 1..W-2 | `tl.load(mine, .cg)` + `tl.load(x)` → `tl.store(nxt)` | `load_bulk(mine, cv)` + `load_bulk(x)` → `remote_store_bulk(nxt)` |
| owner | 读 slot/x/residual，写 residual、out、nxt | 读全部 `load_bulk`（w 也是），写 `store_bulk(residual/out)` + `remote_store_bulk(nxt)`；RMSNorm 两遍（先求平方和，再重算 x 写出），同 FlagGems |
| AG | `tl.load(mine, .cg)` → `tl.store(out)` + `tl.store(nxt)` | `load_bulk(mine, cv)` → `store_bulk(out)` + `remote_store_bulk(nxt)` |

4. `_signal` / `_wait` 不变（Triton 原子 release/acquire sys，实测在 PPU 上 fence 正确）。
5. `qkv_norm_ag_ring_kernel` 不改：D=2112，一行 4224B 不是 512B 的倍数，继续普通 `tl.store`（只换指针来源）。
6. launcher 加约束：`H % 256 == 0`、bf16、x/residual/weight/out 和 slot 都 512B 对齐（`RingComm` 的 parity 已按 512B 对齐）。