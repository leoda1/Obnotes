> 在智谱机器遇到/dev/shm/内文件离奇bug，说明当前的跨进程共享区域的创建和使用存在问题。PR: https://github.com/Infrawaves/Starbridge/pull/12
# 解决方案

采用 nccl 内的方式，共享区域由 cuMemCreate 来分配，并通过 socket 来去获取 cuMemCreate 的 fd，通过 uds 拿到所有的 arena+control（中转的 buffer 的 IPC handle 和 控制信号）。

| 内容                        | 放在哪                                                                         | 谁用                             |
| ------------------------- | --------------------------------------------------------------------------- | ------------------------------ |
| arena 的 IPC handle（64 字节） | 握手 `Reply.arena`，走 socket payload                                           | sender 导入一次，得到 `arena_address` |
| 提交/完成信号                   | `commit_sequence`、`LaneHeader` 的 `head`/`doorbell`/`completed`、`Completion` | 双方互相通知                         |

```
            relay 进程                                    sender 进程
启动   memfd(wake) ── wake fd
       listen(abstract UDS)

query                          ◄── connect + kQuery（不带 fd）
       Reply{epoch,rails,arena IPC handle} ──►            记下 epoch，close

connect                        ◄── ① kConnect{epoch} + [sender wake fd]
       核对 uid/epoch，占 lane
       分配控制块（二选一）：
         ┌ cuMem：cuMemCreate(PINNED,HOST_NUMA)
         │        → cuMemMap → export → 控制 fd
         └ POSIX：/dev/shm mkstemp+fallocate
                  → mmap → 文件 fd 即控制 fd
       ② Reply{lane} + [控制 fd, relay wake fd] ──►
                                                   控制 fd：cuMem→import+map / POSIX→mmap
                                                   wake fd：mmap
                                                   核对 magic/epoch
                               ◄── ③ ack
       POSIX 时 unlink，lane=Ready
       ④ ready ──►

干活   同一块 host DRAM 控制块：
       relay CPU 轮询 doorbell  ◄──────────────    sender GPU 写 doorbell
       relay 写 completed       ──────────────►    sender 读 completed
       futex 唤醒对方（wake 字）◄──────────────►

断开   kRelease 或 socket 断开 → Stopping → 在飞清空 → retireLane → fd 全关 → 内存释放
```

## fallback
当前的默认路径就是走cuMem的，如果失败救护再次走/dev/shm，他们的区别如下：

两条路径用的都是 Linux fd 和同一套 SCM_RIGHTS 传递，差别是 fd_ 背后的内核对象不同：一个是 CUDA 驱动的内存分配，一个是 tmpfs 文件。