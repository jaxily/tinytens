<p align="center">
  <img src="assets/tinytens-banner.jpg" alt="TinyTens — Ultra-Low-Bit & Mixed-Precision LLM Compression for Tenstorrent Blackhole" width="100%" />
</p>

<h1 align="center">TinyTens</h1>

<p align="center">
  <strong>Ultra-low-bit and per-tile mixed-precision LLM compression for Tenstorrent Blackhole P150 cards.</strong><br/>
  Built to fit a <strong>70B model on a single 32 GB P150a</strong> using native Tensix formats — validated first on a controlled <strong>Llama-3.1-8B</strong> bake-off.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Hardware-Tenstorrent_Blackhole_P150a_(32GB)-06B6D4" alt="Hardware: Tenstorrent Blackhole P150a" />
  <img src="https://img.shields.io/badge/Formats-BFP8_%7C_BFP4_%7C_BFP2-F97316" alt="Formats: BFP8 | BFP4 | BFP2" />
</p>

---

## Why TinyTens?

A single Tenstorrent Blackhole P150a ships with **32 GB of GDDR6** (512 GB/s). Standard `BFP8` holds a 70B model across multiple cards, while sub-1-bit binary factorization methods (such as LittleBit or NanoQuant) require custom bitwise unpacking and still degrade heavily at 70B scale.

TinyTens takes a hardware-native path: **per-tile mixed precision (`BFP8` / `BFP4` / `BFP2`) directly on `32×32` Tensix tiles**, comparing:

- **Flat precision:** uniform `BFP4`, and fixed mixed-precision (`BFP4` attention + `BFP2` MLP).
- **Dynamic per-tile precision:** `tt-metal`'s `CompressedTensor` / `CompressedTensorAssigner` picking `bfp8`, `bfp4`, or `bfp2` per `32×32` tile based on sensitivity so outlier tiles stay sharp while easy tiles shrink to 2-bit.
- **Hadamard tile rotation:** fast orthogonal Walsh-Hadamard rotation on `32×32` tiles before `BFP2` quantization to suppress outlier channels and lift 2-bit quality.

---

## Verified Hardware Findings (Blackhole P150a)

All measurements below were run directly on a **Tenstorrent Blackhole P150a** (firmware `19.15.0.0`, `tt-kmd 2.11.0`, kernel `7.0.0-44-generic`, PCIe Gen5 x16, `tt-metal` commit `0d65228bdbd`).

### 1. Native Low-Bit Format Support on Blackhole

| Format | Status on Blackhole P150a | Notes |
| :--- | :--- | :--- |
| `bfloat8_b` (`BFP8`) | Supported | Native Tensix matmul |
| `bfloat4_b` (`BFP4`) | Supported | Native Tensix matmul |
| `bfloat2_b` (`BFP2`) | Supported via `CompressedTensor` | Per-tile assignment + Blackhole DRAM `matmul_expert` kernel |
| `mxfp4` / `mxint2` | Unsupported (`TT_FATAL`) | Not supported on Blackhole architecture in current `tt-metal` |

### 2. Single-Card 8B & 70B Allocation + Streaming Probes

| Probe (Card 0, 32 GB GDDR6) | Tensors Allocated | Latency | Effective Bandwidth | OOM |
| :--- | :--- | :---: | :---: | :---: |
| **Llama-3.1-8B shaped** (weights + KV) | 226 weight + 64 KV | `0.086 ms` | `~214 GB/s` | None |
| **Llama-3.3-70B shaped** (weights + 8k `BFP8` KV) | 562 weight + 160 KV | `0.250 ms` | `~294 GB/s` | None |

### 3. 8-Bank MLP Matmul Microbenchmarks (Card 0)

| Shape | Format | Size (8 banks) | Latency | Effective BW | Output PCC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **8B MLP** | `bfloat8_b` | `59.5 MiB` | `0.167 ms` | `~374 GB/s` | `0.99991` |
| **8B MLP** | `bfloat4_b` | `31.5 MiB` | `0.119 ms` | `~278 GB/s` | `0.99311` |
| **70B MLP** | `bfloat8_b` | `238.0 MiB` | `0.691 ms` | `~361 GB/s` | `0.99987` |
| **70B MLP** | `bfloat4_b` | `126.0 MiB` | `0.451 ms` | `~293 GB/s` | `0.99384` |

### 4. Early Real-Weight Compression Sample (Llama-3.1-8B, L0 / L16 / L31)

Initial 3-layer probe (`q_proj` + `gate_proj`) with `CompressedTensorAssigner`:

| Target PCC | Mean Bits / Weight | Projected 70B Weights | Finding |
| :---: | :---: | :---: | :--- |
| `>= 0.995` | `7.33 bpw` | `~64.6 GB` | Mostly `BFP8` |
| `>= 0.990` | `3.39 bpw` | `~29.9 GB` | Fits 32 GB envelope; default `bfp0_mae_threshold=0.01` over-zeroed 42–50% of L0 tiles |
| `>= 0.985` | `3.37 bpw` | `~29.8 GB` | Same `bfp0` aggressiveness; live sweep disables aggressive `bfp0` and tests `bfp2` + Hadamard |

---

## Roadmap

- [x] **Phase 0 — Hardware & dtype preflight** (`probes/preflight.sh`, `probes/check_dtypes.py`)
- [x] **Phase 1 — Single-card 8B & 70B allocation and bandwidth probes** (`probes/probe_8b_bfp2.py`, `probes/probe_70b_bfp2.py`)
- [ ] **Phase 2 — Llama-3.1-8B quality & speed bake-off** *(in progress)* — flat vs. dynamic per-tile vs. Hadamard-rotated `BFP2` perplexity, prompt quality, and Blackhole `CompressedTensor` DRAM matmul benchmarks
- [ ] **Phase 3 — Single-card Llama-3.3-70B** — apply the winning 8B recipe to 70B on a single 32 GB P150a (and compare against 2-card pipeline-parallel `BFP4`)

---

## Quick Start

```bash
# 1. Verify card health, firmware, PCIe links, and host memory
bash probes/preflight.sh

# 2. Check native low-bit dtype support in your tt-metal build
python3 probes/check_dtypes.py

# 3. Run single-card allocation & streaming probes on card 0
TT_VISIBLE_DEVICES=0 python3 probes/probe_8b_bfp2.py --device-id 0
TT_VISIBLE_DEVICES=0 python3 probes/probe_70b_bfp2.py --device-id 0
```

See [`docs/PLAN.md`](docs/PLAN.md) for the full technical design and test methodology.

---

## License

Apache 2.0 — see [`LICENSE`](LICENSE).
