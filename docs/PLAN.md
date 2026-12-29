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
