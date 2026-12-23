triton 的PPU 后端如下四个 stage：
```
Python (@triton.jit)
  → ttir    Triton IR，跟硬件无关
  → ttgir   TritonGPU IR，开始带布局、warp 这些信息
  → llir    LLVM IR，make_llir
  → hgbin   PPU 机器码，make_hgbin 吧 llir 写进 tix 文件
```
与 NVIDIA 对照一下：
nvidia: llir → PTX → ptxas → cubin
PPU: llir → (.tix) → irformatter + ppu-llc → hgbin

so