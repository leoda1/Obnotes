# Custom AG 优化记录（PPU 810E，单机 16 卡）

目标：让 custom AG 走 ICN，回答两个问题：

1. 全部走 ICN 的话，性能能否对齐 pccl？
2. 我们现在的 custom AG 走的是不是 ICN？

基线代码：commit `7c6d595`（support custom ag）+ 本地未提交改动（pull/push 两个算法，`custom_all_gather.cuh`）。

验证机器：228（`dsw-764564-588477c475-9bb2x`），liuda 容器，sglang 在 `/usr/local/lib/python3.12/site-packages/sglang`。

## 1. 拓扑（228 实机，2026-10-12）

`ppu-smi topo -m`
```
root@dsw-896084-5887cf5476-wt6ng:/workspace/liuda/glm5.2/11_pd/log/1012# ppu-smi topo -m
         PPU0    PPU1    PPU2    PPU3    PPU4    PPU5    PPU6    PPU7    PPU8    PPU9    PPU10   PPU11   PPU12   PPU13   PPU14   PPU15   NIC0    NIC1    NIC2    NIC3    CPU Affinity    NUMA Affinity 
 PPU0    X       ICN2    ICN1    ICN2    ICN1    SYS     SYS     SYS     PHB     ICN1    PHB     PHB     SYS     SYS     SYS     SYS     SYS     SYS     PHB     PXB     88-175          1             
 PPU1    ICN2    X       ICN2    ICN1    SYS     ICN1    SYS     SYS     ICN1    PHB     PHB     PHB     SYS     SYS     SYS     SYS     SYS     SYS     PHB     PXB     88-175          1             
 PPU2    ICN1    ICN2    X       ICN1    SYS     SYS     ICN2    SYS     PHB     PHB     PHB     ICN1    SYS     SYS     SYS     SYS     SYS     SYS     PHB     PIX     88-175          1             
 PPU3    ICN2    ICN1    ICN1    X       SYS     SYS     SYS     ICN2    PHB     PHB     ICN1    PHB     SYS     SYS     SYS     SYS     SYS     SYS     PHB     PIX     88-175          1             
 PPU4    ICN1    SYS     SYS     SYS     X       ICN2    ICN1    ICN2    SYS     SYS     SYS     SYS     PHB     ICN1    PHB     PHB     PHB     PXB     SYS     SYS     0-87            0             
 PPU5    SYS     ICN1    SYS     SYS     ICN2    X       ICN2    ICN1    SYS     SYS     SYS     SYS     ICN1    PHB     PHB     PHB     PHB     PXB     SYS     SYS     0-87            0             
 PPU6    SYS     SYS     ICN2    SYS     ICN1    ICN2    X       ICN1    SYS     SYS     SYS     SYS     PHB     PHB     PHB     ICN1    PHB     PIX     SYS     SYS     0-87            0             
 PPU7    SYS     SYS     SYS     ICN2    ICN2    ICN1    ICN1    X       SYS     SYS     SYS     SYS     PHB     PHB     ICN1    PHB     PHB     PIX     SYS     SYS     0-87            0             
 PPU8    PHB     ICN1    PHB     PHB     SYS     SYS     SYS     SYS     X       ICN2    ICN1    ICN2    ICN1    SYS     SYS     SYS     SYS     SYS     PXB     PHB     88-175          1             
 PPU9    ICN1    PHB     PHB     PHB     SYS     SYS     SYS     SYS     ICN2    X       ICN2    ICN1    SYS     ICN1    SYS     SYS     SYS     SYS     PXB     PHB     88-175          1             
 PPU10   PHB     PHB     PHB     ICN1    SYS     SYS     SYS     SYS     ICN1    ICN2    X       ICN1    SYS     SYS     ICN2    SYS     SYS     SYS     PIX     PHB     88-175          1             
 PPU11   PHB     PHB     ICN1    PHB     SYS     SYS     SYS     SYS     ICN2    ICN1    ICN1    X       SYS     SYS     SYS     ICN2    SYS     SYS     PIX     PHB     88-175          1             
 PPU12   SYS     SYS     SYS     SYS     PHB     ICN1    PHB     PHB     ICN1    SYS     SYS     SYS     X       ICN2    ICN1    ICN2    PXB     PHB     SYS     SYS     0-87            0             
 PPU13   SYS     SYS     SYS     SYS     ICN1    PHB     PHB     PHB     SYS     ICN1    SYS     SYS     ICN2    X       ICN2    ICN1    PXB     PHB     SYS     SYS     0-87            0             
 PPU14   SYS     SYS     SYS     SYS     PHB     PHB     PHB     ICN1    SYS     SYS     ICN2    SYS     ICN1    ICN2    X       ICN1    PIX     PHB     SYS     SYS     0-87            0             
 PPU15   SYS     SYS     SYS     SYS     PHB     PHB     ICN1    PHB     SYS     SYS     SYS     ICN2    ICN2    ICN1    ICN1    X       PIX     PHB     SYS     SYS     0-87            0             
 NIC0    SYS     SYS     SYS     SYS     PHB     PHB     PHB     PHB     SYS     SYS     SYS     SYS     PXB     PXB     PIX     PIX     X       PHB     SYS     SYS     0-87            0             
 NIC1    SYS     SYS     SYS     SYS     PXB     PXB     PIX     PIX     SYS     SYS     SYS     SYS     PHB     PHB     PHB     PHB     PHB     X       SYS     SYS     0-87            0             
 NIC2    PHB     PHB     PHB     PHB     SYS     SYS     SYS     SYS     PXB     PXB     PIX     PIX     SYS     SYS     SYS     SYS     SYS     SYS     X       PHB     88-175          1             
 NIC3    PXB     PXB     PIX     PIX     SYS     SYS     SYS     SYS     PHB     PHB     PHB     PHB     SYS     SYS     SYS     SYS     SYS     SYS     PHB     X       88-175          1             

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  ICN# = Connection traversing a bonded set of # ICN links
```

`ppu-smi icn -r`
```
PPU 0: PPU-ZW810E (UUID: GPU-019e120d-4821-070c-0000-000020563e07)
    Link 0: Remote Device 00000000:1B:00.0: Link 0
    Link 1: Remote Device 00000000:37:00.0: Link 1
    Link 2: Remote Device 00000000:37:00.0: Link 2
    Link 3: Remote Device 00000000:3D:00.0: Link 5
    Link 4: Remote Device 00000000:3D:00.0: Link 4
    Link 5: Remote Device 00000000:36:00.0: Link 5
    Link 6: Remote Device 00000000:2D:00.0: Link 6
PPU 1: PPU-ZW810E (UUID: GPU-019e1211-4171-0206-0000-00006055cf31)
    Link 0: Remote Device 00000000:1C:00.0: Link 0
    Link 1: Remote Device 00000000:36:00.0: Link 1
    Link 2: Remote Device 00000000:36:00.0: Link 2
    Link 3: Remote Device 00000000:37:00.0: Link 3
    Link 4: Remote Device 00000000:3C:00.0: Link 4
    Link 5: Remote Device 00000000:3C:00.0: Link 3
    Link 6: Remote Device 00000000:2C:00.0: Link 6
PPU 2: PPU-ZW810E (UUID: GPU-019e1215-0271-0320-0000-000060e8b20b)
    Link 0: Remote Device 00000000:15:00.0: Link 0
    Link 1: Remote Device 00000000:3D:00.0: Link 1
    Link 2: Remote Device 00000000:3D:00.0: Link 2
    Link 3: Remote Device 00000000:37:00.0: Link 5
    Link 4: Remote Device 00000000:15:00.0: Link 4
    Link 5: Remote Device 00000000:3C:00.0: Link 5
    Link 6: Remote Device 00000000:27:00.0: Link 6
PPU 3: PPU-ZW810E (UUID: GPU-019e1215-0241-0124-0000-0000c02da41a)
    Link 0: Remote Device 00000000:16:00.0: Link 0
    Link 1: Remote Device 00000000:3C:00.0: Link 1
    Link 2: Remote Device 00000000:3C:00.0: Link 2
    Link 3: Remote Device 00000000:3D:00.0: Link 3
    Link 4: Remote Device 00000000:16:00.0: Link 4
    Link 5: Remote Device 00000000:36:00.0: Link 3
    Link 6: Remote Device 00000000:26:00.0: Link 6
PPU 4: PPU-ZW810E (UUID: GPU-019e1215-0261-0728-0000-000020aa9d63)
    Link 0: Remote Device 00000000:3C:00.0: Link 0
    Link 1: Remote Device 00000000:16:00.0: Link 1
    Link 2: Remote Device 00000000:16:00.0: Link 2
    Link 3: Remote Device 00000000:1C:00.0: Link 5
    Link 4: Remote Device 00000000:1C:00.0: Link 4
    Link 5: Remote Device 00000000:15:00.0: Link 5
    Link 6: Remote Device 00000000:0C:00.0: Link 6
PPU 5: PPU-ZW810E (UUID: GPU-019e1215-0201-0312-0000-000040af654c)
    Link 0: Remote Device 00000000:3D:00.0: Link 0
    Link 1: Remote Device 00000000:15:00.0: Link 1
    Link 2: Remote Device 00000000:15:00.0: Link 2
    Link 3: Remote Device 00000000:16:00.0: Link 3
    Link 4: Remote Device 00000000:1B:00.0: Link 4
    Link 5: Remote Device 00000000:1B:00.0: Link 3
    Link 6: Remote Device 00000000:0B:00.0: Link 6
PPU 6: PPU-ZW810E (UUID: GPU-019e1215-0231-0508-0000-00006038ea23)
    Link 0: Remote Device 00000000:36:00.0: Link 0
    Link 1: Remote Device 00000000:1C:00.0: Link 1
    Link 2: Remote Device 00000000:1C:00.0: Link 2
    Link 3: Remote Device 00000000:16:00.0: Link 5
    Link 4: Remote Device 00000000:36:00.0: Link 4
    Link 5: Remote Device 00000000:1B:00.0: Link 5
    Link 6: Remote Device 00000000:06:00.0: Link 6
PPU 7: PPU-ZW810E (UUID: GPU-019e4201-05f1-021e-0000-000020f6425e)
    Link 0: Remote Device 00000000:37:00.0: Link 0
    Link 1: Remote Device 00000000:1B:00.0: Link 1
    Link 2: Remote Device 00000000:1B:00.0: Link 2
    Link 3: Remote Device 00000000:1C:00.0: Link 3
    Link 4: Remote Device 00000000:37:00.0: Link 4
    Link 5: Remote Device 00000000:15:00.0: Link 3
    Link 6: Remote Device 00000000:05:00.0: Link 6
PPU 8: PPU-ZW810E (UUID: GPU-019e1215-0251-0714-0000-00004071294a)
    Link 0: Remote Device 00000000:0B:00.0: Link 0
    Link 1: Remote Device 00000000:27:00.0: Link 1
    Link 2: Remote Device 00000000:27:00.0: Link 2
    Link 3: Remote Device 00000000:2D:00.0: Link 5
    Link 4: Remote Device 00000000:2D:00.0: Link 4
    Link 5: Remote Device 00000000:26:00.0: Link 5
    Link 6: Remote Device 00000000:3D:00.0: Link 6
PPU 9: PPU-ZW810E (UUID: GPU-019e1215-0251-0528-0000-000080f0c92f)
    Link 0: Remote Device 00000000:0C:00.0: Link 0
    Link 1: Remote Device 00000000:26:00.0: Link 1
    Link 2: Remote Device 00000000:26:00.0: Link 2
    Link 3: Remote Device 00000000:27:00.0: Link 3
    Link 4: Remote Device 00000000:2C:00.0: Link 4
    Link 5: Remote Device 00000000:2C:00.0: Link 3
    Link 6: Remote Device 00000000:3C:00.0: Link 6
PPU 10: PPU-ZW810E (UUID: GPU-019e1215-0271-031c-0000-00004056f80d)
    Link 0: Remote Device 00000000:05:00.0: Link 0
    Link 1: Remote Device 00000000:2D:00.0: Link 1
    Link 2: Remote Device 00000000:2D:00.0: Link 2
    Link 3: Remote Device 00000000:27:00.0: Link 5
    Link 4: Remote Device 00000000:05:00.0: Link 4
    Link 5: Remote Device 00000000:2C:00.0: Link 5
    Link 6: Remote Device 00000000:37:00.0: Link 6
PPU 11: PPU-ZW810E (UUID: GPU-019e120d-4851-0114-0000-0000e0f26f5a)
    Link 0: Remote Device 00000000:06:00.0: Link 0
    Link 1: Remote Device 00000000:2C:00.0: Link 1
    Link 2: Remote Device 00000000:2C:00.0: Link 2
    Link 3: Remote Device 00000000:2D:00.0: Link 3
    Link 4: Remote Device 00000000:06:00.0: Link 4
    Link 5: Remote Device 00000000:26:00.0: Link 3
    Link 6: Remote Device 00000000:36:00.0: Link 6
PPU 12: PPU-ZW810E (UUID: GPU-019e1215-02f1-0814-0000-0000c066a569)
    Link 0: Remote Device 00000000:2C:00.0: Link 0
    Link 1: Remote Device 00000000:06:00.0: Link 1
    Link 2: Remote Device 00000000:06:00.0: Link 2
    Link 3: Remote Device 00000000:0C:00.0: Link 5
    Link 4: Remote Device 00000000:0C:00.0: Link 4
    Link 5: Remote Device 00000000:05:00.0: Link 5
    Link 6: Remote Device 00000000:1C:00.0: Link 6
PPU 13: PPU-ZW810E (UUID: GPU-019e1215-0231-0520-0000-0000808ac673)
    Link 0: Remote Device 00000000:2D:00.0: Link 0
    Link 1: Remote Device 00000000:05:00.0: Link 1
    Link 2: Remote Device 00000000:05:00.0: Link 2
    Link 3: Remote Device 00000000:06:00.0: Link 3
    Link 4: Remote Device 00000000:0B:00.0: Link 4
    Link 5: Remote Device 00000000:0B:00.0: Link 3
    Link 6: Remote Device 00000000:1B:00.0: Link 6
PPU 14: PPU-ZW810E (UUID: GPU-019e120d-4861-030a-0000-0000c005811c)
    Link 0: Remote Device 00000000:26:00.0: Link 0
    Link 1: Remote Device 00000000:0C:00.0: Link 1
    Link 2: Remote Device 00000000:0C:00.0: Link 2
    Link 3: Remote Device 00000000:06:00.0: Link 5
    Link 4: Remote Device 00000000:26:00.0: Link 4
    Link 5: Remote Device 00000000:0B:00.0: Link 5
    Link 6: Remote Device 00000000:16:00.0: Link 6
PPU 15: PPU-ZW810E (UUID: GPU-019e1215-0261-0528-0000-000080c42650)
    Link 0: Remote Device 00000000:27:00.0: Link 0
    Link 1: Remote Device 00000000:0B:00.0: Link 1
    Link 2: Remote Device 00000000:0B:00.0: Link 2
    Link 3: Remote Device 00000000:0C:00.0: Link 3
    Link 4: Remote Device 00000000:27:00.0: Link 4
    Link 5: Remote Device 00000000:05:00.0: Link 3
    Link 6: Remote Device 00000000:15:00.0: Link 6
```

`ppu-smi --query-ppu=index,pci.bus_id` 直接确认的 bus 对应关系，和 `icn -r` + `topo -m` 反推的一致：

```
PPU:  0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
bus:  3C  3D  36  37  1B  1C  15  16  2C  2D  26  27  0B  0C  05  06
```

`topo -m -po`：

- 4 个 quad：{0-3} {4-7} {8-11} {12-15}，quad 内全连接
- quad 间成环 A-B-D-C-A：A-B 0-4/1-5/2-6/3-7，A-C 0-9/1-8/2-11/3-10，B-D 4-13/5-12/6-15/7-14，C-D 8-12/9-13/10-14/11-15
- 每卡 5 个 ICN 邻居、7 条 link；其余 10 卡显示 PHB/SYS（走 PCIe）

PPU0 的 7 条 link（`icn -r`）：L0→PPU4、L1/L2→PPU3、L3/L4→PPU1、L5→PPU2、L6→PPU9。

## 2. 问题 2：custom AG 是否走 ICN

### 2.1 第一轮（2 卡，每 rank 8MB，1000 次）

| 卡对 | 关系 | pccl us | pccl busbw GB/s |
|---|---|---|---|
| 0,1 | ICN2 邻居 | 145.9 | 57.5 |
| 0,5 | 无 ICN（SYS） | 755.3 | 11.1 |

- pccl 强依赖 ICN：无 ICN 的卡对慢约 5 倍。
- custom push/pull 全部启动失败：上传的 `custom_all_gather.py` 依赖本地 `srt/environ.py` 新增的 3 个环境变量（`SGLANG_CP_CUSTOM_ALL_GATHER*`），228 上没有。
- `ppu-smi icn -gt r` 计数器不能直接用 before/after 差值归因：只用了 2 张卡，16 卡全部 112 条 link 都涨了几十 GB；custom 启动后几秒就崩，计数器总量也有 2.4~3.7 TB。raw 计数里有大量与负载无关的背景流量，需要用同样时长的 idle 基线扣除。
