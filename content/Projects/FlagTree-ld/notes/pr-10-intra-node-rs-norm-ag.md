[TLE] Add intra-node fused RS+RMSNorm+AG and QKV norm+AG tutorial

Adds `python/tutorials/tle/10-intra-node-rs-norm-ag.{py,sh}`, a port of FlagGems `fused/fused_rs_norm_ag.py` onto TLE distributed primitives, with two ring kernels:

- `rs_norm_ag_ring_kernel`: reduce-scatter + residual add + RMSNorm + all-gather for pure TP. `gather=False` stops after the norm.
- `qkv_norm_ag_ring_kernel`: RMSNorm q and kv of the scattered MLA `qkv_a` output, then all-gather.

Peer memory has two paths, selected by the `USE_TLE` constexpr:

- `tle`: `tle.remote(space="device")` on a FlagCX window.
- `ipc`: `cudaMalloc` + CUDA IPC address table, used until backends without `tle.remote` lowering (e.g. PPU) support TLE.

`main()` checks correctness, then benchmarks both ops against NCCL/PCCL `all_reduce` + torch RMSNorm and `all_gather` + torch RMSNorm. With `COMPARE_FLAGGEMS` set, it also benchmarks the FlagGems kernels. Env knobs: `H`, `Q`/`KV`/`D`, `DTYPE`, `TOKENS`, `ITERS`, `NCHANNELS`, `PEER` (`auto`/`tle`/`ipc`), `RINGS` (`auto`/`identity`/`ppu810e`), `OUT_JSON`.

Run:

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
    bash python/tutorials/tle/10-intra-node-rs-norm-ag.sh
```
