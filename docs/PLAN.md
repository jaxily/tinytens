# TinyTens Engineering Plan

## Target Hardware
- Tenstorrent Blackhole P150a: 32 GB GDDR6, 512 GB/s memory bandwidth, ~664 TFLOPS (BFP8).

## Why Start with Llama-3.1-8B
- Clean, fast single-card baseline on Blackhole P150.
- Fits comfortably on one card across every precision tier (`BFP8`, `BFP4`, mixed `BFP4`/`BFP2`, all-`BFP2`), enabling fast iteration and side-by-side bake-offs on dual-card hosts.
- Separates compression quality loss from model/runtime bugs before touching a 70B download.

## 70B Single-Card Memory Math (Llama-3.3-70B, 70.55B params)
| Precision mix | Weight footprint | Fits in 32 GB? | Notes |
|---|---:|---|---|
| Official `tt-metal` mix (`BFP8` attn, `BFP4` MLP) | ~48.7 GB | No | Official 4-chip baseline |
| All `BFP4` | ~42.7 GB | No | Exceeds 32 GB |
| `BFP4` attention + `BFP2` MLP | ~28.6 GB | **Yes** (~30.0 GB w/ 8k `BFP8` KV) | Primary single-card target |
| All `BFP2` | ~25.6 GB | **Yes** | Fallback if DRAM is tight |

At 512 GB/s peak (assuming ~300–450 GB/s effective streaming bandwidth), a ~28.6 GB weight footprint implies roughly **9–15 tok/s** single-user decode.

## Python `BFP2` Caveat
Recent `tt-metal` `main` exports `bfloat8_b`, `bfloat4_b`, `mxfp4`, and `mxint2` in Python (`ttnn/__init__.py`), but not `bfloat2_b`. The initial probes therefore:
1. Inspect what dtypes the host `ttnn` actually exports (`probes/check_dtypes.py`).
2. Use tile-aligned `BFP4` stand-in tensors sized to exact `BFP2` byte counts (`5/9` of the elements, since `BFP2` is 320 B/tile vs. 576 B/tile for `BFP4`) to validate DRAM fit and streaming bandwidth before wiring up the C++ compressed-tensor path.

## Success Criteria for Phase 1 Probes
1. All weight tensors + KV cache allocate on one P150 with no OOM (`<= 30.5 GB` DRAM for 70B).
2. Matmul runs and returns finite output.
3. Streaming bandwidth `>= 300 GB/s`.
4. Device closes cleanly with no hung cores.

## Roadmap

Measured bake-off and hardware results are in [RESULTS.md](RESULTS.md).

1. **Phase 0 — Hardware & dtype preflight.** Check firmware, PCIe links, host memory and available low-bit dtypes.
2. **Phase 1 — Single-card 8B & 70B allocation and bandwidth probes.** Confirm 70B-sized weights and KV cache fit on one P150a.
3. **Phase 2 — Llama-3.1-8B quality & speed bake-off.** Compare compression recipes on the full 8B model. Best result so far is `r3_fold` at 3.245 bpw on 70B geometry (perplexity 23.84 against 10.28 for BFP4). Next steps:
   - Narrow the remaining quality gap with larger calibration sets, sequential calibration on compressed activations, and a bigger evaluation set.
   - Run the full 8B model on the card with `DRAMStreamingMatmulCompressed`, including BFP8 embeddings and lm_head.
4. **Phase 3 — Single-card Llama-3.3-70B.** Apply the winning recipe to 70B on one 32 GB P150a. At 3.245 bpw with a BFP8 head and embeddings the weights are 30.00 GB, so the initial target is a 2k–4k token context. Balance tile formats across DRAM banks and consider keeping embeddings in host memory.
5. **Phase 4 — QuietBox 2 300B+ & Low-KV Graph Retrieval.**
   - Scale the same per-tile compression across a four-card QuietBox 2 (about 128 GB GDDR6). A 300B model at 3.245 bpw is about 121.7 GB, so this is the current ceiling. Larger models need closer to 2.85 bpw or better compression of MoE experts.
   - Keep KV cache small with Graphify-style graph retrieval: pull a compact subgraph of relevant facts into the prompt instead of long raw context.
   - Measure KV cache size, prefill time and answer accuracy against plain long-context prompting on the same local model.
