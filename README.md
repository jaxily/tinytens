<p align="center">
  <img src="assets/tinytens-banner.jpg" alt="TinyTens — Ultra-Low-Bit & Mixed-Precision LLM Compression for Tenstorrent Blackhole" width="100%" />
</p>

<h1 align="center">TinyTens</h1>

<p align="center">
  <strong>Ultra-low-bit and per-tile mixed-precision LLM compression for Tenstorrent Blackhole P150 cards.</strong><br/>
  Built to fit a <strong>70B model on a single 32 GB P150a</strong> using native Tensix formats — validated on a controlled <strong>Llama-3.1-8B</strong> bake-off and now running <strong>real Llama-3.3-70B</strong> on one card.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Hardware-Tenstorrent_Blackhole_P150a_(32GB)-06B6D4" alt="Hardware: Tenstorrent Blackhole P150a" />
  <img src="https://img.shields.io/badge/Formats-BFP8_%7C_BFP4_%7C_BFP2-F97316" alt="Formats: BFP8 | BFP4 | BFP2" />
</p>

---

## Key highlights

**[Read the key highlights →](docs/HIGHLIGHTS.md)**: Qwen3.8-27B's DeltaNet update moved onto the Tensix compute engine and became about **90× faster** (426.45 → 4.70 ms per token), raising full-model decode from **1.81 to 6.07–6.40 tok/s**. The same page covers how a real 70B model fits and runs on one P150a, including exact speculative decoding at **24.97 tok/s**.

## Live Status & Key Results

_Updated December 29, 2026. Full tables, methodology and samples are in [`docs/RESULTS.md`](docs/RESULTS.md)._

| Area | Result |
| :--- | :--- |
| **Speculative 70B on one P150a (70B `M=4` + 8B draft)** | **24.97 tok/s** suite mean (up to **29.90 tok/s** JSON, **26.86 tok/s** math; **22.51 tok/s** WikiText), **70.9%** acceptance, **3.08** tok/step, **256/256** bit-identical to `M=1`, both models resident in **31.02 / 31.71 GiB** DRAM, 0 thermal trips |
| **Real Llama-3.3-70B on one P150a** | **15.58 tok/s** (64.18 ms/token mean, 64.17 ms median) with whole-token trace (`--whole-trace`) and `r5_cal` weights in **29.67 GiB**; **256/256** bit-identical to the previous **14.76 tok/s** host-fed decoder (12.73 tok/s originally); 64/64 checked baseline next tokens match CPU |
| **Decode kernel bandwidth** | Independent DRAM streaming lifts the 70B body matmuls from 419 to **497 GB/s** of 512 GB/s |
| **Real Llama-3.3-70B on card 1** | **12.71 tok/s** with the earlier kernel (78.67 ms/token) with the same real weights, generating the same 256 tokens as card 0 |
| **Real 80-layer `r6_70b` (3.56 bpw) on card 0** | **13.20 tok/s** (69.34 ms median, 69.61 ms trace, **501 GB/s** `gate+up`) in **29.79 GiB**; WikiText PPL **10.22** (CPU 10.31 vs BF16 6.73), held-out PPL **19.80**, KL vs BF16 **0.375** (-30%), **82.7%** top-1 agreement vs BF16, **64/64** CPU next-token match, 0 thermal trips |
| **Real 70B quality** | WikiText perplexity **12.13**, held-out perplexity **21.52**; correct math, Fibonacci code and JSON samples |
| **Best recipe** | `r5_cal` at **3.30 bpw**, 30.47 GB for Llama-3.3-70B with a BFP8 head |
| **8B quality** | WikiText perplexity **17.53** (was 18.14 in Round 4; BFP4 is 10.28), **70.9%** top-1 match with BF16 |
| **Held-out 8B quality** | Perplexity **38.00** and KL **0.613** on 2,048 held-out tokens (was 41.05 and 0.704 with `r4_down`) |
| **BFP8 head + embeddings** | Perplexity change of 0.015 or less |
| **Kernel accuracy** | FP32 accumulation cuts `down_proj` error from 10.1% to **0.57%** at no latency cost |
| **32-layer 8B on card 0** | **6.99 ms** per pass, **143 tok/s** projected, 3.88× default `ttnn.matmul` BFP8 |
| **End-to-end 8B decode on card 0** | **93.3 tok/s** (10.71 ms/token mean, 9.21 ms median) with the fused decoder and `r5_cal` in 3.29 GiB, up from 87.9 tok/s with the same tokens; 252/256 next tokens match CPU. Earlier kernel: `r4_down` 86.9 tok/s and `bfp4` 77.0 tok/s |
| **Synthetic 80-layer 70B layout on one P150a** | **29.31 GiB** used with BFP8 head and 4k KV cache, no OOM; **66.1 ms** per pass, **15.1 tok/s** projected |
| **Synthetic end-to-end 70B decode on card 0** | 12.7 tok/s (78.9 ms/token) for the full fused 80-layer decoder with synthetic weights in 27.72 GiB, no OOM |
| **Synthetic `r6_70b` fit on card 0** | 3.56 bpw layout with extra budget on layers 50–70 fits in **29.79 GiB** of 31.58 GiB and runs at 12.77 tok/s |
| **DeepSeek-R1-Distill-Llama-70B (`r5_cal`, 3.30 bpw) on card 0** | All 80 layers packed and run at **15.58 tok/s** (whole-token trace) in 27.71 GiB, matching the CPU reference on 64/64 next tokens; WikiText PPL 16.66 |
| **Real 70B streaming pack** | All 80 layers of `Llama-3.3-70B-Instruct` streamed and packed at 3.30 bpw in 98 minutes with 12.2 GiB peak host RAM |

Projected tok/s figures cover the linear weight matmuls only; the end-to-end decode rows measure the full model. Rows marked synthetic used synthetic weights and verify fit and speed only. The real Llama-3.3-70B rows used the actual compressed model weights.

**Next:** measure a BF16 Llama-3.3-70B baseline to quantify the compression loss, move bit budget toward the higher-error later layers, and keep pushing 8B perplexity below 15 at about 3.3 bpw.

### 70B decode progression on one P150a

| Real Llama-3.3-70B `r5_cal`, Card 0, 4 × 64 tokens | Decode speed | Speedup | Greedy tokens matching baseline |
| :--- | :---: | :---: | :---: |
| Single-token baseline (`M=1`) | 14.76 tok/s | 1.00× | — |
| Whole-token trace with on-device argmax (`M=1`, `--whole-trace`) | **15.58 tok/s** | 1.06× | **256/256** |
| Initial speculative decoding (70B `M=4` + 8B draft) | 20.80 tok/s | 1.41× | **256/256** |
| Speculative decoding with on-device argmax and contiguous transfers | 21.65 tok/s | 1.47× | **256/256** |
| Optimized speculative decoding with NOC DMA RMSNorm | **24.97 tok/s** | **1.69×** | **256/256** |

![Real 70B decode progression](assets/chart-70b-decode.png)

![Card 0 speed](assets/chart-speed.png)

![Quality progression](assets/chart-quality.png)

![Memory fit](assets/chart-memory-fit.png)

---


**Local vs. cloud pilot:** [Card 1 70B r5_cal (3.30 bpw): 2/5](benchmarks/local-vs-cloud/results/tinytens-70b-r5cal-pilot/RESULTS.md) · [Card 1 70B r6_70b (3.56 bpw): 2/5](benchmarks/local-vs-cloud/results/tinytens-70b-r6-pilot/RESULTS.md) compared with GPT-6.2 Sol Medium: 5/5; see the [bakeoff scorecard](docs/LOCAL_VS_CLOUD_BAKEOFF.md#standalone-pilot-scorecard-2026-12-29). <!-- local-vs-cloud-pilot-link -->

**Standard benchmarks:** [70B HumanEval, IFEval, GSM8K, MMLU-Pro and MATH-500 results](benchmarks/iq/RESULTS.md), compared with Meta's published Llama-3.3-70B-Instruct scores. <!-- iq-benchmark-link -->

**GPT-6.2 Sol on the same benchmarks:** [GPT-6.2 Sol Medium results](benchmarks/local-vs-cloud/results/gpt-6.2-sol-medium-iq/RESULTS.md), compared with TinyTens Llama-70B and DeepSeek-R1 70B (GPQA Diamond partial). <!-- gpt-6.2-sol-iq-link -->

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
- [ ] **Phase 2 — Llama-3.1-8B quality & speed bake-off** *(in progress, Round 5 complete)* — flat vs. dynamic per-tile vs. Hadamard-rotated `BFP2` perplexity, prompt quality, and Blackhole `CompressedTensor` DRAM matmul benchmarks
- [ ] **Phase 3 — Single-card Llama-3.3-70B** *(real 80-layer `r5_cal` model running on one card at 15.58 tok/s single-token and 24.97 tok/s speculative)* — apply the winning 8B recipe to 70B on a single 32 GB P150a (and compare against 2-card pipeline-parallel `BFP4`)
- [ ] **Phase 4 — QuietBox 2 300B+ & Low-KV Graph Retrieval**

Planning docs: [Long-context plan and Gemma 4 port](docs/LONG_CONTEXT_PLAN.md) and [Big-model plan, including what transfers to QuietBox 2](docs/BIG_MODEL_PLAN.md#what-transfers-to-quietbox-2).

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

See [`docs/PLAN.md`](docs/PLAN.md) for the full technical design and test methodology, and [`docs/RESULTS.md`](docs/RESULTS.md) for measured results.

---

## License

Apache 2.0 — see [`LICENSE`](LICENSE).
