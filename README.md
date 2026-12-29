# TinyTens

Ultra-low-bit and mixed-precision LLM compression experiments for **Tenstorrent Blackhole P150** cards (32 GB GDDR6, 512 GB/s).

**Goal:** Measure how far we can compress LLMs on native Tensix data formats (`BFP8` / `BFP4` / `BFP2` / `MXINT2`) — starting with a controlled **Llama-3.1-8B side-by-side bake-off**, then scaling the winning recipe to fit a **70B model on a single 32 GB P150**.

> **Status:** Research & hardware-probe stage. No model benchmarks are claimed yet until measured on hardware.

## Roadmap

1. **Phase 0 — Hardware & dtype preflight (`probes/preflight.sh`, `probes/check_dtypes.py`)**
   - Verify firmware, free DRAM/RAM, PCIe links, and which low-bit dtypes (`bfloat8_b`, `bfloat4_b`, `bfloat2_b`, `mxfp4`, `mxint2`) the installed `tt-metal` / `ttnn` exposes.
2. **Phase 1 — Memory & bandwidth probes (`probes/probe_8b_bfp2.py`, `probes/probe_70b_bfp2.py`)**
   - Allocate Llama-3.1-8B and Llama-3.3-70B shaped weight + KV tensors on a single P150 and measure streaming matmul bandwidth.
3. **Phase 2 — Llama-3.1-8B bake-off**
   - Compare baseline (`BFP8`/`BFP4`) vs. mixed (`BFP4` attention + `BFP2` MLP) vs. all-`BFP2` side by side on memory footprint, decode tok/s, and output quality (perplexity + real prompt suite).
4. **Phase 3 — Single-card 70B**
   - Carry the winning mixed-precision recipe to Llama-3.3-70B on one 32 GB P150 (~28.6 GB weights for `BFP4` attention + `BFP2` MLP, ~30.0 GB with an 8k `BFP8` KV cache).

## Why native Tensix formats instead of sub-1-bit binary factorization

Methods like Samsung's LittleBit and NanoQuant factorize weights into thin ±1 binary matrices plus FP16 scales, but on Tensix hardware ±1 values still occupy at least `BFP2` (~2.5 bits/weight) without custom bitwise kernels, and sub-1-bit 70B models suffer severe perplexity degradation. Native mixed-precision `BFP4`/`BFP2` keeps Tensix matmul units fed directly. See [`docs/PLAN.md`](docs/PLAN.md) for details.

## Quick start (probes only)

```bash
bash probes/preflight.sh
python3 probes/check_dtypes.py
python3 probes/probe_8b_bfp2.py --device-id 0
python3 probes/probe_70b_bfp2.py --device-id 0
```

## License

Apache 2.0
