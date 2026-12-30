# TinyTens Results: Llama-3.1-8B Bake-off and Real Llama-3.3-70B on Blackhole P150a

Measured December 28–29, 2026 on a Blackhole P150a (firmware 19.15.0, tt-kmd 2.11.0). Hardware runs used `TT_VISIBLE_DEVICES=0` except where card 1 is named. The accelerator runs completed cleanly and both cards reported zero thermal trips.

## Summary

- **DeepSeek-R1-Distill-Llama-70B (`r5_cal`, 3.30 bpw) on card 0:** all 80 layers packed and run on card 0 at **15.58 tok/s** with the whole-token trace (64.17 ms/token mean, 64.16 ms median) and **15.50 tok/s** with the per-token trace (64.53 ms mean, 64.42 ms median), in **27.71 GiB** of 31.58 GiB DRAM (29.67 GiB with the whole-token trace). It matches the CPU reference from the same packed weights on **64/64** checked next tokens (minimum PCC 0.99906), with zero thermal trips. WikiText perplexity is **16.66** (512 tokens) and held-out perplexity **34.59** (2,048 tokens); these use DeepSeek's tokenizer, so they are not directly comparable with the Llama-3.3-70B rows.
- **Whole-token trace and optimized speculative decoding:** storing the embedding table on card 0 and keeping embedding lookup, RoPE inputs, the 80 layers, on-device argmax and state updates in one trace raised single-token 70B `r5_cal` decode from 14.76 to **15.58 tok/s** (67.77 → **64.18 ms** mean). Optimized speculative decoding reaches **24.97 tok/s** (up to **29.90 tok/s** on JSON), with the 70B `M=4` verify trace reduced from 105.11 to **87.26 ms**. Both produce **256/256** tokens identical to the baseline.

- **Speculative decoding (real 70B `r5_cal` `M=4` + 8B `r5_cal` draft on one P150a):** both models fit simultaneously on card 0 in **31.01 / 31.71 GiB** DRAM and lift real Llama-3.3-70B decode past the 512 GB/s single-token bandwidth ceiling (~15.5 tok/s) from 14.76 to **20.80 tok/s** suite mean (**70.9%** acceptance rate, **3.08** tokens/verify step, up to **24.90 tok/s** on JSON and **22.27 tok/s** on math; **17.32 tok/s** on WikiText continuation) with **256/256 (100%) bit-identical** greedy output vs non-speculative 70B, zero weight repack, and zero thermal trips.
- **Real 80-layer `r6_70b` (3.56 bpw) on card 0:** WikiText perplexity dropped from 12.13 to **10.22** on card 0 (CPU streaming eval: **10.31** vs `r5_cal` 12.33 and BF16 **6.73**), held-out perplexity dropped from 21.52 to **19.80**, KL vs BF16 dropped 30% (0.535 → **0.375**), and top-1 agreement vs BF16 rose from 77.7% to **82.7%**. Runs on card 0 at **13.20 tok/s** mean (69.34 ms median, 69.61 ms on-card trace, **501 GB/s** on `gate+up`, **498 GB/s** on `down`) in **29.79 GiB** of 31.58 GiB DRAM, matching the CPU reference on **64/64** checked next tokens (PCC > 0.99919) with zero thermal trips.
- **Faster decode kernel:** dropping the round-robin DRAM read handoff and parallelizing the attention gather raised real Llama-3.3-70B decode on card 0 from 12.73 to **14.76 tok/s** (median 64.94 ms/token, 64.33 ms on-card trace) with bit-identical logits and no repack. 8B `r5_cal` rose from 87.9 to **93.3 tok/s** (median 9.21 ms/token).
- **Real Llama-3.3-70B-Instruct on one P150a:** all 80 layers were packed with `r5_cal` at 3.30 bpw (30.47 GB with BFP8 embeddings and lm_head). On card 0 the real model generates text at **12.73 tok/s** (78.55 ms/token) in **27.72 GiB** and matches the CPU reference on 64 of 64 checked next tokens. It scores **12.13** WikiText perplexity and **21.52** held-out perplexity, and its samples answer the math, code and JSON prompts correctly.
- **Best ~3 bpw recipe: `r5_cal`.** It uses 3.30 bits per weight on a Llama-3.3-70B body, or 30.47 GB with BFP8 embeddings and lm_head. Compared with `r4_down`, WikiText perplexity fell from 18.14 to **17.53**, KL against BF16 from 0.656 to **0.626**, and top-1 agreement rose from 68.3% to **70.9%**. On 2,048 held-out tokens, perplexity fell from 41.05 to **38.00** and KL from 0.704 to **0.613**.
- **Quality is still short of the target.** The goal is perplexity below 15. BFP4 is at 10.28 with 87.6% agreement. `r5_cal` now names Canberra in the factual sample, but its explanation is inaccurate and its code and JSON samples are weaker than `r4_down`'s.
- **BFP8 embeddings and lm_head are effectively free.** Switching them from BF16 to BFP8 changed perplexity by at most 0.015 on every model tested.
- **FP32 accumulation fixes the `down_proj` error.** Relative error on the K = 14,336 `down_proj` dropped from 10.1% to 0.57% with no measurable latency cost.
- **32-layer 8B stack on card 0:** `r4_down` runs all 224 linear matmuls in **6.99 ms**, a projected **143 tok/s** and 3.88× faster than default `ttnn.matmul` BFP8.
- **80-layer 70B layout on one P150a:** the full layout, BFP8 head and embeddings, and a 4k BFP8 KV cache occupy **29.31 GiB** of 31.58 GiB usable DRAM with no OOM. One pass over the 80-layer weight stack takes **66.1 ms**, a projected **15.1 tok/s**.

- **End-to-end 8B decode on card 0:** the fused decoder generates real text at **86.9 tok/s** (11.51 ms/token) with `r4_down`, up from 70.2 tok/s, and 77.0 tok/s with `bfp4`. It matches the CPU reference on 509 of 512 next-token choices. `r5_cal` runs at 87.9 tok/s and matches 252 of 256.
- **Synthetic end-to-end 70B decode on card 0:** the fused 80-layer Llama-3.3-70B decoder runs at **12.7 tok/s** (78.9 ms/token) in **27.72 GiB** with synthetic weights.
- **Streaming pack test:** the first 2 layers of `unsloth/Llama-3.3-70B-Instruct` were downloaded, packed and run on card 1 with PCC of at least 0.99999 against the CPU reference.

The projected tok/s figures for the 8B and 70B stacks time only the linear weight matmuls. The end-to-end figure includes attention, norms, the lm_head and host I/O.

![Card 0 speed](../assets/chart-speed.png)

![Quality progression](../assets/chart-quality.png)

![Memory fit](../assets/chart-memory-fit.png)

## How quality was measured

- Model: Llama-3.1-8B-Instruct, all 32 decoder layers.
- Every recipe uses the same evaluation: two 256-token WikiText windows (512 scored tokens) and six short chat prompts (factual, math, code, json, reasoning, science) scored against reference answers.
- Quantized recipes in rounds 2 and 3 calibrate on the same eight 256-token WikiText training windows, separate from the evaluation text.
- Quality runs stream one layer at a time and compute in BF16 on CPU with reconstructed BFP weights. In rounds 1–3, embeddings, norms and lm_head stayed BF16. Round 4 and Round 5 recipes were scored with real BFP8 embeddings and lm_head. Round 5 calibrates on 64 windows spread across WikiText-2 train and adds a 2,048-token held-out score.
- 70B bpw applies each projection type's measured bits per weight to Llama-3.3-70B geometry (68.45B body parameters). GB totals add the 2.10B embedding and lm_head parameters.
- The evaluation is small. Treat differences of a few hundredths in suite NLL as noise; BFP4 and several compressed recipes even score below BF16 there.

## Comparison of all recipes

| Round | Recipe | 8B bpw | 70B bpw | 70B GB (BF16 head) | 70B GB (BFP8 head) | WikiText PPL | Suite NLL | KL vs BF16 | Top-1 match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | bf16 | 16.000 | 16.000 | 141.10 | 139.13 | 9.37 | 1.324 | 0.000 | 100.0% |
| 1 | bfp4 | 4.500 | 4.500 | 42.71 | 40.74 | 10.28 | 1.246 | 0.091 | 87.6% |
| 1 | mixed | 2.885 | 2.853 | 28.61 | 26.64 | 118.68 | 2.992 | 2.568 | 40.0% |
| 1 | ct | 3.050 | 3.053 | 30.32 | 28.35 | 5786 | 7.403 | 6.555 | 5.7% |
| 1 | hadamard | 2.885 | 2.853 | 28.61 | 26.64 | 32449 | 10.103 | 8.489 | 1.7% |
| 1 | mse | 2.885 | 2.853 | 28.61 | 26.64 | 63.86 | 2.350 | 1.984 | 46.0% |
| 1 | gptq (first pass) | 2.885 | 2.853 | 28.61 | 26.64 | 74.64 | 3.123 | 2.297 | 42.2% |
| 2 | gptq (damp 1.5) | 2.885 | 2.853 | 28.61 | 26.64 | 45.10 | 2.257 | 1.740 | 50.4% |
| 2 | prot12 | 3.076 | 3.048 | 30.28 | 28.31 | 30.94 | 1.425 | 1.180 | 59.4% |
| 2 | prot36_down | 3.078 | 3.050 | 30.30 | 28.33 | 32.42 | 1.383 | 1.251 | 57.6% |
| 3 | r3_edge | 3.268 | 3.244 | 31.96 | 29.99 | 27.19 | 1.298 | 0.996 | 62.9% |
| 3 | r3_bias | 3.269 | 3.245 | 31.97 | 30.00 | 25.54 | 1.321 | 0.983 | 64.7% |
| 3 | r3_fold | 3.269 | 3.245 | 31.97 | 30.00 | 23.84 | 1.311 | 0.944 | 65.0% |
| 4 | r4_awq | 3.323 | 3.300 | 32.44 | 30.47 | 22.84 | 1.293 | 0.887 | 65.8% |
| 4 | r4_tile | 3.323 | 3.300 | 32.44 | 30.47 | 22.39 | 1.313 | 0.882 | 65.0% |
| 4 | r4_mix | 3.323 | 3.300 | 32.44 | 30.47 | 19.24 | 1.478 | 0.688 | 68.0% |
| 4 | r4_gate | 3.323 | 3.300 | 32.44 | 30.47 | 19.76 | 1.460 | 0.711 | 66.4% |
| 4 | r4_q | 3.323 | 3.300 | 32.44 | 30.47 | 19.27 | 1.423 | 0.653 | 68.8% |
| 4 | r4_down | 3.323 | 3.300 | 32.44 | 30.47 | 18.14 | 1.498 | 0.656 | 68.3% |
| 5 | **r5_cal** | 3.323 | 3.300 | 32.44 | 30.47 | 17.53 | 1.172 | 0.626 | 70.9% |
| 5 | r5_obs | 3.323 | 3.300 | 32.44 | 30.47 | 17.31 | 1.340 | 0.652 | 71.5% |
| 5 | r5_seq | 3.323 | 3.300 | 32.44 | 30.47 | 17.67 | 1.297 | 0.631 | 73.2% |

### Recipe notes

- `mixed`: BFP4 attention and stock BFP2 MLP.
- `ct`: uncalibrated `CompressedTensor` assignment by tile PCC.
- `hadamard`: 32-wide Hadamard rotation before stock BFP2 on the MLP.
- `mse`: BFP2 with the shared exponent chosen for minimum squared error.
- `gptq`: GPTQ error feedback using that MSE BFP2 rounder. Round 2 uses damping 1.5.
- `prot12`: `gptq` plus the top 12% of MLP input channels, ranked by activation-weighted energy, held at BFP4.
- `prot36_down`: the same, with 36% of `down_proj` channels protected and none in `gate_proj`/`up_proj`.
- `r3_edge`: layers 0 and 31 have fully BFP4 MLPs, and the remaining layers use `prot`-style protection. The 70B projection averages this across layers, which corresponds to about 5 of 80 layers at full BFP4.
- `r3_bias`: more protection for `down_proj` and `up_proj` than `gate_proj`, slightly more in earlier layers, and GPTQ-rounded BFP4 attention.
- `r3_fold`: the same allocation as `r3_bias`, laid out so no permutation is needed at runtime.
- `r4_awq`: `r3_fold` allocation plus AWQ-style per-input-channel scaling, folded into the preceding RMSNorm (q/k/v, gate/up) or into `up_proj`'s outputs (`down_proj`).
- `r4_tile`: `r4_awq` with individual 32×32 tile protection on `down_proj`, balanced across the 8 DRAM banks.
- `r4_mix`: `r4_tile` plus one global residual-channel order folded into every tensor on the residual stream, hidden units grouped by gate magnitude, MSE-tuned BFP4 rounding, a gate gain correction folded into the post-attention norm, and an even gate/up/down budget.
- `r4_gate`: `r4_mix` with more budget on `gate_proj`.
- `r4_down`: `r4_mix` with more budget on `down_proj`.
- `r4_q`: `r4_mix` that moves half of `q_proj`'s BFP4 tiles into the MLP.
- `r5_cal`: `r4_down` calibrated on 64 spread-out windows with per-projection GPTQ damping.
- `r5_obs`: `r5_cal` with OBS tile scoring, GPTQ-rounded attention, no gate gain and a KL-weighted layer budget.
- `r5_seq`: `r5_obs` with sequential calibration through the compressed prefix.

### Per-prompt suite NLL

| Recipe | factual | math | code | json | reasoning | science |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 0.875 | 1.779 | 0.858 | 0.426 | 0.510 | 3.496 |
| bfp4 | 0.946 | 1.602 | 0.804 | 0.523 | 0.509 | 3.090 |
| prot12 | 1.511 | 2.157 | 0.954 | 0.280 | 1.008 | 2.641 |
| prot36_down | 1.178 | 1.776 | 0.708 | 0.639 | 1.076 | 2.922 |
| r3_edge | 1.320 | 1.771 | 0.753 | 0.406 | 0.967 | 2.570 |
| r3_bias | 1.319 | 1.700 | 0.759 | 0.572 | 0.982 | 2.595 |
| r3_fold | 1.347 | 1.725 | 0.815 | 0.518 | 1.037 | 2.426 |
| r4_awq | 1.075 | 1.734 | 0.743 | 0.441 | 0.980 | 2.788 |
| r4_tile | 1.122 | 1.737 | 0.669 | 0.557 | 0.982 | 2.810 |
| r4_mix | 1.133 | 2.354 | 0.638 | 0.526 | 1.175 | 3.040 |
| r4_gate | 1.191 | 2.149 | 0.601 | 0.674 | 1.031 | 3.111 |
| r4_q | 0.948 | 2.512 | 0.425 | 0.461 | 1.130 | 3.062 |
| r4_down | 1.083 | 2.300 | 0.651 | 0.644 | 1.187 | 3.120 |
| r5_cal | 0.853 | 2.126 | 0.593 | 0.432 | 0.896 | 2.133 |
| r5_obs | 1.247 | 1.857 | 0.661 | 0.565 | 1.083 | 2.628 |
| r5_seq | 1.527 | 1.535 | 0.550 | 0.610 | 1.118 | 2.446 |

Compared with BFP4, `prot12` loses most on factual recall, math and reasoning. `prot36_down` does better on factual recall and math but worse on perplexity and JSON. The generations show the failure modes: an invented explanation for Canberra, repeated phrases, a looping code block and slightly malformed JSON. The remaining unprotected MLP channels are still ternary BFP2, which limits how much reallocating the same budget can recover.

## Round 5 winner: `r5_cal`

`r4_down` was calibrated on eight adjacent WikiText windows. On those windows its KL against BF16 was 0.188, but it rose to 0.315 on unused windows from the same file and 0.742 on the test file, so the small calibration set was overfitting. Round 5 (`probes/round5_8b.py`) keeps the same folded layout and 3.30 bpw 70B budget and changes how the weights are chosen.

- Calibration: 64 windows of 256 tokens spread across the WikiText-2 training split.
- GPTQ damping: 0.3 for `gate_proj`, `up_proj` and attention, and 1.0 for `down_proj`.
- `r5_cal`: `r4_down` with the broader calibration and per-projection damping.
- `r5_obs`: `r5_cal` plus OBS tile scoring (1 / diag(H⁻¹)), GPTQ-rounded attention, no gate gain correction and a per-layer budget weighted by each layer's measured KL damage.
- `r5_seq`: `r5_obs` with sequential calibration, where each layer's Hessian comes from the already-compressed prefix.

The held-out columns use eight 256-token windows (2,048 scored tokens) from the end of the WikiText-2 validation split. All compressed models in those columns use BFP8 embeddings and lm_head. The bfp4 row's WikiText PPL, suite NLL, KL and top-1 columns are the earlier BF16-head scores.

| Recipe | 70B bpw | WikiText PPL | Suite NLL | KL vs BF16 | Top-1 match | Held-out PPL | Held-out KL | Held-out top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 16.000 | 9.37 | 1.324 | 0.000 | 100.0% | 21.68 | 0.000 | 100.0% |
| bfp4 | 4.500 | 10.28 | 1.246 | 0.091 | 87.6% | 23.08 | 0.098 | 84.2% |
| r4_down | 3.300 | 18.14 | 1.498 | 0.656 | 68.3% | 41.05 | 0.704 | 60.5% |
| **r5_cal** | 3.300 | 17.53 | 1.172 | 0.626 | 70.9% | 38.00 | 0.613 | 62.2% |
| r5_obs | 3.300 | 17.31 | 1.340 | 0.652 | 71.5% | 39.16 | 0.659 | 62.8% |
| r5_seq | 3.300 | 17.67 | 1.297 | 0.631 | 73.2% | 39.58 | 0.649 | 63.0% |

`r5_cal` was chosen. It has the lowest KL, the lowest suite NLL and the lowest held-out perplexity and KL of the three. `r5_obs` is 0.22 lower on the 512-token WikiText score, and `r5_seq` has the highest top-1 agreement, but both are worse on the larger held-out set.

- Against `r4_down`, held-out perplexity fell from 41.05 to 38.00 and held-out KL fell 13%, from 0.704 to 0.613.
- The per-projection budget is the same as `r4_down`: `gate_proj` 2.96 bpw, `up_proj` 3.01 bpw, `down_proj` 3.16 bpw. 41.2% of tiles are BFP4.
- The layer ablation (`probes/ablate_r5.py`) found layer 31 the most damaging layer of `r4_down`, followed by layers 1 and 0. The MLP accounts for most of the damage: with attention restored to BF16 the KL was 0.159, and with the MLP restored it was 0.035.
- OBS scoring lowered single-projection error slightly in screening, but combined with the other `r5_obs` changes it did not improve the full model. Sequential calibration did not help either.
- All three recipes were built in one 60-minute pass with 10.0 GiB peak host memory.

### `r5_cal` on card 0

The fused decoder (`--mode fast`) generated 64 tokens for each of the four prompts at **87.9 tok/s** (11.37 ms/token, median 11.36 ms) in 3.29 GiB of DRAM. The whole token trace took 11.15 ms. The layout is the same size as `r4_down`, so the small gain over 86.9 tok/s is run-to-run variation.

| Prompt | Next-token agreement | Mean logit PCC | Mean KL |
|---|---:|---:|---:|
| factual | 64/64 | 0.99935 | 0.0024 |
| math | 62/64 | 0.99925 | 0.0020 |
| code | 64/64 | 0.99740 | 0.0024 |
| json | 62/64 | 0.99857 | 0.0013 |

252 of 256 next-token choices match the CPU reference, and the individual matmuls match with PCC 0.99999. `tt_therm_trip_count` stayed at 0 on both cards.

The factual sample now names Canberra, which `r4_down` did not. The explanation after that is still wrong: it gives 1913 and places Canberra at the center of Australia. The math sample computes the $21 cost correctly. The code sample loops instead of writing the Fibonacci function, and the JSON prompt returns a bulleted list. Those two samples are worse than `r4_down`'s, so the lower perplexity has not yet turned into consistently better generations.

#### r5_cal factual

````text
The capital of Australia is Canberra. It was chosen as the capital in 1913, and the main reason for its selection was a combination of factors.

Canberra was chosen as the capital of Australia for several reasons:

1. **Geographic location**: Canberra is located at the center of Australia, making it a relatively
````

#### r5_cal math

````text
To find out how much change Maya gets, we need to calculate how much she paid and subtract that from the bill.

Step 1: Calculate how much Maya paid.
Maya buys 7 pens for $3 each. So, she paid 7 * $3 = $21.

Step 2: Calculate how
````

#### r5_cal code

````text
Here is a Python function that returns the n-th Fibonacci number iteratively:

```python
class Solution:
    def fib(self, n: int) -> int:
        def fib(n: int) -> int:
            """@func fib(n: int) -> int"""
            """@func fib(n: int)
````

#### r5_cal json

````text
Here are the extracted information as JSON:

* Name: Alice
* Age: 34
* City: Lisbon
````

## Round 4 winner: `r4_down`

All six Round 4 recipes were solved to the same 3.30 bpw 70B budget.

| Recipe | q_proj bpw | gate_proj bpw | up_proj bpw | down_proj bpw | Bank-padded 70B bpw | Bank-padded 70B GB (BFP8 head) |
|---|---:|---:|---:|---:|---:|---:|
| r4_awq | 4.50 | 2.80 | 3.07 | 3.26 | 3.300 | 30.47 |
| r4_tile | 4.50 | 2.80 | 3.07 | 3.26 | 3.300 | 30.47 |
| r4_mix | 4.50 | 3.04 | 3.04 | 3.04 | 3.300 | 30.47 |
| r4_gate | 4.50 | 3.21 | 3.01 | 2.91 | 3.300 | 30.47 |
| r4_q | 3.50 | 3.22 | 3.10 | 3.10 | 3.300 | 30.47 |
| r4_down | 4.50 | 2.96 | 3.01 | 3.16 | 3.300 | 30.47 |

`r4_down` has the lowest perplexity and is tied with `r4_q` on KL. `r4_q` has a slightly lower suite NLL and slightly higher top-1 agreement, but its factual generation looped, so `r4_down` was chosen. `r4_awq` and `r4_tile` have the lowest suite NLL, yet their perplexity and KL are much worse. The higher suite NLL of the `r4_mix` family comes mostly from the math prompt.

- Attention: MSE-tuned BFP4 at 4.5 bpw.
- `gate_proj` 2.96 bpw, `up_proj` 3.01 bpw, `down_proj` 3.16 bpw. BFP4 tile shares taper from 26.3% to 19.5%, 29.3% to 21.6% and 38.0% to 28.1% across depth.
- 41.2% of tiles are BFP4 and 58.8% are BFP2.
- The AWQ search picked a non-identity scale on 27 of 32 layers for q/k/v, 10 for gate/up and 6 for `down_proj`. The folded gate gain ranges from 1.04 to 1.08.
- Every scale and channel order is folded into stored weights, so there is no runtime reordering.

## BFP8 embeddings and lm_head

Each saved model was rescored with BF16 and with BFP8 embeddings and lm_head. KL and top-1 are measured against the BF16 model with a BF16 head.

| Model | PPL (BF16 head) | PPL (BFP8 head) | Suite (BF16 head) | Suite (BFP8 head) | KL (BF16 head) | KL (BFP8 head) | Top-1 (BF16 head) | Top-1 (BFP8 head) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 9.368 | 9.372 | 1.324 | 1.322 | 0.000 | 0.001 | 100.0% | 98.9% |
| bfp4 | 10.284 | 10.299 | 1.246 | 1.252 | 0.091 | 0.092 | 87.6% | 87.2% |
| r3_fold | 23.841 | 23.850 | 1.311 | 1.306 | 0.944 | 0.945 | 65.0% | 64.9% |
| r4_q | 19.264 | 19.271 | 1.412 | 1.423 | 0.652 | 0.653 | 69.1% | 68.8% |
| r4_down | 18.136 | 18.141 | 1.485 | 1.498 | 0.654 | 0.656 | 67.1% | 68.3% |

Perplexity moves by 0.015 or less. Top-1 agreement moves by about one point in either direction, which is within the noise of this 512-token evaluation.

## Round 3 recipe: `r3_fold`

- Attention (`q`, `k`, `v`, `o`): BFP4 with GPTQ rounding at damping 1.0.
- `gate_proj`: 2.76 bpw. Individual 32×32 tiles are promoted to BFP4 in place where they remove the most activation-weighted error. The share tapers from 15.1% at layer 0 to 11.2% at layer 31.
- `up_proj`: 3.00 bpw, using the same tile selection, tapering from 28.8% to 21.3%.
- `down_proj`: 3.17 bpw. Its input channels are reordered by importance, the leading ones stay BFP4, and that order is folded into the matching `gate_proj`/`up_proj` output columns. The share tapers from 38.2% to 28.4%.
- Remaining tiles: MSE BFP2 with GPTQ at damping 1.5.
- Overall 38.5% of tiles are BFP4 and 61.5% are BFP2.

`prot12`, `r3_edge` and `r3_bias` give `gate_proj` and `up_proj` separate per-layer input orders. Running those unchanged would require reordering the residual activations at runtime. `r3_fold` avoids that.

### DRAM bank balancing

`CompressedTensor` pads every DRAM bank shard up to the largest bank. In the original `r3_fold` order, BFP4 tiles clustered in some banks, and the padding raised the 70B projection from 30.00 GB to 32.28 GB. Reordering whole 32-wide hidden tiles across `gate_proj`, `up_proj` and `down_proj` together balances the banks without changing any weight value. The padded 70B projection is then 30.00 GB. This reordering is applied in `probes/round3_8b.py`.

## Card 0 speed: `DRAMStreamingMatmulCompressed`

Single-token matmul (M = 1) on layer 16 `gate_proj` (4096 × 14336). Compressed runs use 4 cores per bank and a subblock of 32 K-tiles, timed inside a device trace. GB/s is allocated DRAM bytes divided by latency.

| Kernel / format | DRAM MB | bpw | ms | GB/s | vs stock BFP8 | PCC vs FP32 | PCC vs same quantized weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| ttnn_bfloat8_b | 62.39 | 8.500 | 0.1653 | 377.5 | 1.00× | 0.9999 | 0.99993 |
| ttnn_bfloat4_b | 33.03 | 4.500 | 0.1188 | 278.1 | 1.39× | 0.9924 | 0.99994 |
| ct_bfp8 | 62.39 | 8.500 | 0.1246 | 500.7 | 1.33× | 0.9997 | 0.99973 |
| ct_bfp4 | 33.03 | 4.500 | 0.0705 | 468.6 | 2.34× | 0.9923 | 0.99982 |
| ct_bfp2 | 18.35 | 2.500 | 0.0600 | 305.9 | 2.76× | 0.8752 | 0.99982 |
| ct_bfp2_mse | 18.35 | 2.500 | 0.0600 | 306.0 | 2.76× | 0.8928 | 0.99982 |
| ct_mixed_0.8811 | 29.11 | 3.965 | 0.0651 | 447.0 | 2.54× | 0.9600 | 0.99982 |
| **r3_fold gate_proj** | 20.27 | 2.761 | 0.0611 | 331.7 | 2.71× | 0.9040 | 0.99982 |

### `r3_fold` exact tile assignment, layer 16

| Layer 16 matrix | Shape [K, N] | BFP4 / BFP2 tiles | DRAM bytes | bpw | ms | GB/s | PCC vs FP32 | PCC vs same quantized weights | Rel. error vs quantized ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gate_proj | 4096 × 14336 | 7483 / 49861 | 20,267,008 | 2.761 | 0.0611 | 331.7 | 0.9040 | 0.99982 | 2.9% |
| up_proj | 4096 × 14336 | 14285 / 43059 | 22,007,808 | 2.998 | 0.0599 | 367.4 | 0.9230 | 0.99982 | 2.9% |
| down_proj | 14336 × 4096 | 18944 / 38400 | 23,199,744 | 3.161 | 0.0611 | 379.6 | 0.9273 | 0.99865 | 10.2% |
| q_proj | 4096 × 4096 | 16384 / 0 | 9,437,184 | 4.500 | 0.0294 | 321.4 | 0.9930 | 0.99983 | 2.8% |
| o_proj | 4096 × 4096 | 16384 / 0 | 9,437,184 | 4.500 | 0.0294 | 321.3 | 0.9929 | 0.99980 | 2.9% |

- Stored values re-pack bit-exactly into their assigned BFP format (0 mismatches).
- The five matrices together take 0.241 ms at 350 GB/s. `k_proj` and `v_proj` were not benchmarked.
- `down_proj` has the highest deviation from its quantized reference (about 10% relative error, PCC 0.9986). The kernel accumulates over K = 14336 with LoFi math and no FP32 destination accumulation. Round 4 traced this to 16-bit destination accumulation; see below.
- Low-bit mixes are faster overall but use a smaller share of the 512 GB/s peak. Dropping from 33 MB (`ct_bfp4`) to 18–20 MB saves only about 0.01 ms, which suggests a largely fixed per-tile cost in the kernel at this shape.

## `down_proj` accuracy: FP32 accumulation

Layer 16 of `r4_down`, measured against a CPU matmul with the same quantized weights. `sbk` is the number of K-tiles per subblock.

### down_proj (K = 14,336, N = 4,096)

| Configuration | ms | PCC | Relative error |
|---|---:|---:|---:|
| stock DRAMStreamingMatmulCompressed | 0.0600 | 0.99866 | 10.10% |
| LoFi sbk32 | 0.0665 | 0.99866 | 10.10% |
| LoFi sbk16 | 0.0917 | 0.99866 | 10.10% |
| LoFi sbk64 | 0.0576 | 0.99866 | 10.10% |
| LoFi fp32 sbk32 | 0.0666 | 0.99999 | 0.57% |
| LoFi fp32 sbk16 | 0.0930 | 0.99999 | 0.57% |
| LoFi fp32 sbk64 | 0.0576 | 0.99999 | 0.57% |
| LoFi split2 | 0.0683 | 0.99957 | 5.14% |
| HiFi2 sbk32 | 0.0664 | 0.99866 | 10.10% |
| HiFi4 sbk32 | 0.0664 | 0.99866 | 10.10% |
| HiFi2 fp32 sbk32 | 0.0668 | 0.99999 | 0.57% |

### gate_proj (K = 4,096, N = 14,336)

| Configuration | ms | PCC | Relative error |
|---|---:|---:|---:|
| stock DRAMStreamingMatmulCompressed | 0.0615 | 0.99981 | 2.98% |
| LoFi sbk32 | 0.0677 | 0.99981 | 2.98% |
| LoFi sbk16 | 0.0911 | 0.99981 | 2.98% |
| LoFi sbk64 | 0.0588 | 0.99981 | 2.98% |
| LoFi fp32 sbk32 | 0.0671 | 0.99999 | 0.57% |
| LoFi fp32 sbk16 | 0.0911 | 0.99999 | 0.57% |
| LoFi fp32 sbk64 | 0.0592 | 0.99999 | 0.57% |
| LoFi split2 | 0.0694 | 0.99993 | 1.72% |
| LoFi split4 | 0.0640 | 0.99996 | 1.10% |
| LoFi split8 | 0.0882 | 0.99998 | 0.81% |
| LoFi fp32 split4 | 0.0648 | 0.99999 | 0.57% |
| HiFi2 sbk32 | 0.0713 | 0.99981 | 2.98% |
| HiFi4 sbk32 | 0.0708 | 0.99981 | 2.98% |
| HiFi2 fp32 sbk32 | 0.0710 | 0.99999 | 0.57% |

- FP32 destination accumulation cuts `down_proj` error from 10.1% to 0.57% and `gate_proj` error from 3.0% to 0.57%, at the same latency.
- HiFi2 and HiFi4 produce identical results to LoFi. The underlying `custom_mm` kernel is LoFi only, so the fidelity setting has no effect.
- Split-K only partly helps, and its partial sums are added on the host.
- A 64-tile subblock is the fastest setting tested. The stack benchmarks below use FP32 accumulation and `sbk` 64 for every projection.

## 32-layer Llama-3.1-8B stack on card 0

All 7 linear projections of all 32 layers (224 matrices) are resident in DRAM. `r4_down` uses its exact saved weights and tile layout on the multi-layer kernel in `probes/kernels/stack_matmul_compressed.cpp`. The baselines use default `ttnn.matmul`. Each full pass is timed in one device trace.

| Stack | DRAM bytes | GiB | ms per pass | GB/s | Projected tok/s | vs ttnn BFP8 | Min PCC | Max rel. error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ttnn_bfp8 | 7,416,840,192 | 6.91 | 27.10 | 273.7 | 36.9 | 1.00× | 0.99983 | 1.90% |
| ttnn_bfp4 | 3,927,179,264 | 3.66 | 24.00 | 163.7 | 41.7 | 1.13× | 0.99983 | 1.90% |
| r4_down | 2,929,270,784 | 2.73 | 6.99 | 414.7 | 143.0 | 3.88× | 0.99999 | 0.63% |

`r4_down` DRAM is 2,899,189,760 bytes of weights and 28,377,088 bytes of tile metadata, plus 1,703,936 bytes of other allocator overhead. Its accuracy was checked on 21 matrices from layers 0, 16 and 31; the baselines were checked on the 7 matrices of layer 16.

| Group | Shape [K, N] | Matrices | Weight GB | Metadata MB | ms | GB/s |
|---|---|---:|---:|---:|---:|---:|
| qkv_o | 4096 × 4096 | 64 | 0.604 | 4.5 | 1.22 | 494 |
| kv | 4096 × 1024 | 64 | 0.151 | 1.3 | 0.35 | 428 |
| gu | 4096 × 14336 | 64 | 1.402 | 15.1 | 3.52 | 398 |
| down | 14336 × 4096 | 32 | 0.743 | 7.5 | 1.75 | 423 |

The baseline is the out-of-the-box `ttnn.matmul` call. A tuned BFP8 configuration, such as the DRAM-sharded matmuls in Tenstorrent's Llama demos, would likely narrow this gap.

## 80-layer Llama-3.3-70B layout on one P150a

No 70B checkpoint was loaded. Each 70B matrix takes the tile assignment of the matching `r4_down` 8B projection and depth, resampled onto the 70B grid and balanced across the 8 DRAM banks. The values are synthetic and quantized to the assigned BFP formats. Matrices are stored in chunks of 8 that share one assignment at the chunk's average BFP4 share. BFP8 embeddings, lm_head and KV cache are real DRAM allocations of the exact size.

| Allocation | Bytes | GiB | GB |
|---|---:|---:|---:|
| 80-layer body weights (3.30 bpw) | 28,239,937,536 | 26.30 | 28.24 |
| Tile metadata | 272,957,440 | 0.25 | 0.27 |
| Other allocator overhead | 13,959,168 | 0.01 | 0.01 |
| BFP8 embeddings + lm_head | 2,232,680,448 | 2.08 | 2.23 |
| BFP8 KV cache, 2,048 tokens | 356,515,840 | 0.33 | 0.36 |
| **Total with 2k KV** | 31,116,050,432 | 28.98 | 31.12 |
| BFP8 KV cache, 4,096 tokens | 713,031,680 | 0.66 | 0.71 |
| **Total with 4k KV** | 31,472,566,272 | 29.31 | 31.47 |
| Usable DRAM on card 0 | 33,910,295,552 | 31.58 | 33.91 |
| Free with 4k KV | 2,437,729,280 | 2.27 | 2.44 |

| Group | Shape [K, N] | Matrices | Weight GB | Metadata MB | ms | GB/s |
|---|---|---:|---:|---:|---:|---:|
| qkv_o | 8192 × 8192 | 160 | 6.040 | 42.9 | 12.11 | 499 |
| kv | 8192 × 1024 | 160 | 0.755 | 5.9 | 1.65 | 456 |
| gu | 8192 × 28672 | 160 | 14.018 | 149.4 | 35.11 | 399 |
| down | 28672 × 8192 | 80 | 7.428 | 74.7 | 17.54 | 424 |

- No OOM. One pass over all 560 matrices with the 4k KV cache resident took **66.08 ms** at 427 GB/s, a projected **15.1 tok/s**.
- The first matrix of each group matched its CPU reference with PCC 0.99999 and about 0.57% relative error.
- `tt_therm_trip_count` stayed at 0 on both cards.
- This verifies capacity and streaming speed only. 70B output quality has not been measured.

## End-to-end Llama-3.1-8B decode on card 0

`probes/decode_8b_card.py` runs the full 32-layer Llama-3.1-8B autoregressive decode loop on card 0 with real saved weights. All 7 linear projections of every layer run on the compressed DRAM streaming kernel with FP32 accumulation. q/k/v and gate/up are fused into one wider matrix each, so a layer takes four matmul launches. The lm_head runs on the same kernel as a BFP8 matrix. RMSNorm, RoPE, KV-cache attention, SiLU and the residual adds run on the card with stock ttnn ops, and `probes/kernels/decode_bridge.cpp` moves activations between the kernel's flat buffers and those ops. One whole token is replayed as a single device trace. The host only looks up the BFP8 embedding, sends the position and RoPE row, and takes the argmax of the returned logits.

Both recipes use BFP8 embeddings and lm_head and a 256-token BF16 KV cache. Each prompt is prefilled one token at a time through the same decode step, then 64 tokens are generated greedily. Timing is the mean wall-clock time over the 252 steady-state decode steps.

| Recipe | Body bpw | ms/token | tok/s | DRAM bytes | DRAM GiB |
|---|---:|---:|---:|---:|---:|
| `r4_down` | 3.30 | **14.25** | **70.2** | 3,535,591,936 | 3.29 |
| `bfp4` | 4.50 | 15.37 | 65.1 | 4,562,272,768 | 4.25 |

| DRAM allocation | `r4_down` bytes | `bfp4` bytes |
|---|---:|---:|
| Decoder weights and tile metadata | 2,928,941,056 | 3,955,621,888 |
| BFP8 lm_head | 572,563,456 | 572,563,456 |
| KV cache and RMSNorm weights | 34,086,912 | 34,086,912 |
| **Total** | **3,535,591,936** | **4,562,272,768** |

### Latency breakdown (ms per token)

Each component was timed in its own trace across all 32 layers.

| Component | `r4_down` | `bfp4` |
|---|---:|---:|
| 7 linear projections × 32 layers (compressed kernel) | 7.19 | 8.27 |
| Layout bridges between matmul buffers and ttnn tensors | 2.01 | 2.04 |
| RMSNorm (64 calls, including the bridge into the next matmul) | 1.54 | 1.55 |
| RoPE, KV-cache update and attention | 1.29 | 1.29 |
| Final RMSNorm and BFP8 lm_head | 1.25 | 1.28 |
| Residual adds | 0.36 | 0.37 |
| SiLU × up | 0.25 | 0.25 |
| Whole token trace on card 0 | 14.02 | 15.11 |
| Host input and logits readback | 0.15 | 0.17 |
| **Measured end-to-end** | **14.25** | **15.37** |

The weight matmuls take about half of each token. The rest is mostly the layout bridges, norms, attention and lm_head, so `r4_down` is 1.08× faster than `bfp4` end to end even though its matmuls are 1.15× faster. The earlier hybrid version (`--mode hybrid`), which runs the non-matmul ops on the host, took 49.6 ms per token (20.2 tok/s) on `r4_down`.

### Agreement with the CPU reference

The card's generated tokens were fed back through the CPU reference built on the same `step` function that `generate_r4.py` uses, with the same weights and BFP8 head.

| Recipe | Prompt | Next-token agreement | Mean logit PCC | Mean KL |
|---|---|---:|---:|---:|
| `r4_down` | factual | 64/64 | 0.99959 | 0.0015 |
| `r4_down` | math | 63/64 | 0.99952 | 0.0016 |
| `r4_down` | code | 63/64 | 0.99900 | 0.0009 |
| `r4_down` | json | 64/64 | 0.99910 | 0.0006 |
| `bfp4` | factual | 63/64 | 0.99962 | 0.0012 |
| `bfp4` | math | 64/64 | 0.99957 | 0.0008 |
| `bfp4` | code | 64/64 | 0.99959 | 0.0007 |
| `bfp4` | json | 63/64 | 0.99943 | 0.0008 |

Overall, 508 of 512 next-token choices agree. Run one prompt at a time, `generate_r4.py` produces the identical 64-token text for 5 of the 8 generations. The other three (`r4_down` code, `bfp4` factual and `bfp4` json) diverge at a single token and continue from there. The batched 64-token samples earlier in this file were left-padded, so they can differ from these single-prompt runs.

`tt_therm_trip_count` stayed at 0 on both cards before and after every run.

### Text generated on card 0

#### factual

**`bfp4`**

````text
The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1908, after a long and contentious process.

Prior to 1908, the two largest cities in Australia, Sydney and Melbourne, were vying to become the capital. Sydney, which was the first European settlement in Australia, was
````

**`r4_down`**

````text
The capital of Australia is actually a bit of a story. Australia does not have a single capital city, but rather a number of capitals, depending on the state or territory.

However, if you're referring to the capital of the country as a whole, the answer is actually a bit of a story. The capital of
````

#### math

**`bfp4`**

````text
Here are the steps to calculate the change Maya gets:

1. Calculate the total cost of the pens:
7 pens x $3 per pen = $21
2. Subtract the total cost from the $50 bill:
$50 - $21 = $29
3. The change Maya gets is $29.

So
````

**`r4_down`**

````text
To find the amount of change Maya gets, we need to calculate the total cost of the pens she buys and then subtract that from the $50 bill.

First, we need to find the total cost of the pens:

The cost of 7 pens is: 7 x $3 = $21
Next, we
````

#### code

**`bfp4`**

````text
**Fibonacci Function**
=======================

Here is a Python function that returns the n-th Fibonacci number using an iterative approach:

```python
def fibonacci(n):
    """
    Returns the n-th Fibonacci number.

    Args:
        n (int): The index of the Fibonacci number to return.

    Returns:
       
````

**`r4_down`**

````text
Here is a Python function that returns the n-th Fibonacci number iteratively:

```python
def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return b
```

This function uses a for loop to
````

#### json

**`bfp4`**

````text
Here is the extracted information in JSON format:

```
{
  "name": "Alice",
  "age": 34,
  "city": "Lisbon"
}
```

Note: I assumed "Lisbon" as the city, as it was mentioned in the context of "lives in Lisbon
````

**`r4_down`**

````text
Here is the extracted information in JSON format:

```json
{
  "name": "Alice",
  "age": 34,
  "city": "Lisbon",
  " occupation": "engineer"
}
```

Note: I corrected the city name from "Lisbon" to "Lis
````

## Fused end-to-end Llama-3.1-8B decode on card 0

`--mode fast` in `probes/decode_8b_card.py` removes most of the non-matmul overhead of the first on-card decoder. The residual stream stays in the matmul kernel's flat layout. `probes/kernels/decode_norm.cpp` does the residual add and RMSNorm on one core and broadcasts the result straight into every matmul core's input. `probes/kernels/decode_matmul.cpp` gathers its input and scatters its output into the consumer's layout inside the matmul launch, so the separate layout-bridge launches are gone. RoPE and attention use HiFi2, and attention runs with an 8 × 1 core grid and 64-token KV chunks. The weights, BFP8 head, 256-token KV cache and test prompts are unchanged.

| Recipe | Decoder | ms/token | tok/s | Speedup |
|---|---|---:|---:|---:|
| `r4_down` | unfused (`--mode device`) | 14.25 | 70.2 | 1.00× |
| `r4_down` | **fused (`--mode fast`)** | **11.51** | **86.9** | **1.24×** |
| `bfp4` | unfused (`--mode device`) | 15.37 | 65.1 | 1.00× |
| `bfp4` | fused (`--mode fast`) | 12.99 | 77.0 | 1.18× |

DRAM use is the same as before: 3.29 GiB for `r4_down` and 4.25 GiB for `bfp4`. The median step was 11.50 ms for `r4_down` and 12.82 ms for `bfp4`.

### Fused latency breakdown (ms per token)

Each component was timed in its own trace across all 32 layers.

| Component | `r4_down` | `bfp4` |
|---|---:|---:|
| gate + up matmul | 3.62 | 4.37 |
| RoPE, KV, attention + o_proj | 2.46 | 2.46 |
| down_proj matmul | 1.89 | 2.24 |
| Final norm + lm_head | 1.19 | 1.19 |
| q/k/v matmul | 1.16 | 1.10 |
| Residual add + RMSNorm | 0.42 | 0.45 |
| SiLU × up | 0.24 | 0.19 |
| Host I/O | 0.13 | 0.33 |
| Whole token trace on card 0 | 11.19 | 12.31 |
| **Measured end-to-end** | **11.51** | **12.99** |
| Reference: the 7 linear projections alone, unfused | 7.31 | 8.42 |

In the unfused decoder, layout bridges, RMSNorm and residual adds took 3.91 ms together on `r4_down`. The fused residual add + RMSNorm now takes 0.42 ms, and the whole token trace dropped from 14.02 ms to 11.19 ms. Measured on its own, the fused norm kernel takes 8.6 µs at 4,096 dimensions and 12.2 µs at 8,192 dimensions.

### Fused agreement with the CPU reference

| Recipe | Prompt | Next-token agreement | Mean logit PCC | Mean KL |
|---|---|---:|---:|---:|
| `r4_down` | factual | 64/64 | 0.99944 | 0.0017 |
| `r4_down` | math | 64/64 | 0.99931 | 0.0017 |
| `r4_down` | code | 63/64 | 0.99875 | 0.0012 |
| `r4_down` | json | 64/64 | 0.99873 | 0.0009 |
| `bfp4` | factual | 63/64 | 0.99953 | 0.0015 |
| `bfp4` | math | 64/64 | 0.99946 | 0.0008 |
| `bfp4` | code | 64/64 | 0.99946 | 0.0012 |
| `bfp4` | json | 63/64 | 0.99923 | 0.0011 |

Overall, 509 of 512 next-token choices agree. The individual fused matmuls match their CPU reference with PCC 0.99999. `tt_therm_trip_count` stayed at 0 on both cards.

## Synthetic end-to-end 80-layer Llama-3.3-70B decode on card 0

`probes/decode_llama_card.py` is a config-driven version of the fused decoder. It reads the geometry and RoPE settings from a model's `config.json`. RMSNorm weights live in DRAM and the norm kernel fetches each one when needed, which keeps the 161 norms of a 70B model out of the root core's L1.

This run used the geometry from `unsloth/Llama-3.3-70B-Instruct` (80 layers, hidden size 8,192, MLP size 28,672, 64 query heads, 8 KV heads) with synthetic weights in the resampled `r4_down` 3.30 bpw layout. Each token is one device trace covering all 80 layers and the BFP8 lm_head. The embedding table stays in host memory.

| Measurement | Value |
|---|---:|
| Mean ms/token | **78.88** |
| Median ms/token | 78.72 |
| End-to-end tok/s | **12.7** |
| Whole token trace on card 0 | 78.15 ms |
| Linear projections alone, unfused | 67.42 ms |

| DRAM allocation | Bytes | GiB |
|---|---:|---:|
| 80-layer body weights and tile metadata | 28,514,009,088 | 26.56 |
| BFP8 lm_head | 1,145,118,720 | 1.07 |
| 256-token BF16 KV cache and RMSNorm weights | 104,988,672 | 0.10 |
| **Total** | **29,764,116,992** | **27.72** |
| Usable DRAM on card 0 | 33,910,295,552 | 31.58 |

| Component | ms per token |
|---|---:|
| gate + up matmul | 35.35 |
| RoPE, KV, attention + o_proj | 11.94 |
| down_proj matmul | 17.90 |
| Final norm + lm_head | 2.34 |
| q/k/v matmul | 7.85 |
| Residual add + RMSNorm | 1.84 |
| SiLU × up | 0.46 |

- No OOM, and every logit was finite across 32 generated tokens.
- The first matrix of each group matched its CPU reference with PCC 0.99999.
- `tt_therm_trip_count` stayed at 0 on both cards.
- Synthetic weights check fit and speed only. The real-weight run below measures 70B output quality.
- Run on the real Llama-3.1-8B `r4_down` weights, the same config-driven runner reached 86.9 tok/s and matched the CPU reference on 32 of 32 tokens of the factual prompt.

## Llama-3.3-70B streaming pack test (2 layers)

`probes/pack_70b_stream.py` downloads a Hugging Face checkpoint one safetensors shard at a time, quantizes and packs each layer, and deletes every shard that no remaining layer needs. Calibration activations are carried through the original BF16 layers, or through the already-compressed layers for `r5_seq`. The next shard downloads while the current layer is packed, and an interrupted run resumes from the last finished layer.

The test packed the first 2 layers of `unsloth/Llama-3.3-70B-Instruct` with the `r5_obs` recipe at a 3.30 bpw whole-model target. That test predated the change above and carried calibration through the compressed layers. To keep the test short and within host memory, it used 8 calibration windows, searched AWQ scales on 1,024 output columns and used a 4,096-wide block-diagonal Hessian for `down_proj`.

| Layer | Packed bytes | bpw | Layer output error (relative MSE) |
|---:|---:|---:|---:|
| 0 | 364,850,176 | 3.41 | 0.106 |
| 1 | 368,467,968 | 3.45 | 0.006 |

- Two raw shards were downloaded (4.58 GB and 4.66 GB). At most 9.25 GB of raw shards were on disk, and none remained after the run.
- Peak host memory was 9.1 GiB. Layer 0 took 116 s on 4 CPU threads.
- The early layers sit above 3.30 bpw because the KL-weighted budget gives them more bits.

`probes/check_packed.py` then ran every packed matrix on card 1 and compared it with the CPU reference:

| Layer | Group | Shape [K, N] | PCC | Relative error |
|---:|---|---|---:|---:|
| 0 | qkv | 8,192 × 10,240 | 0.999994 | 0.63% |
| 1 | qkv | 8,192 × 10,240 | 0.999991 | 0.58% |
| 0 | o | 8,192 × 8,192 | 0.999992 | 0.57% |
| 1 | o | 8,192 × 8,192 | 0.999992 | 0.58% |
| 0 | gu | 8,192 × 57,344 | 0.999992 | 0.58% |
| 1 | gu | 8,192 × 57,344 | 0.999992 | 0.56% |
| 0 | down | 28,672 × 8,192 | 0.999992 | 0.59% |
| 1 | down | 28,672 × 8,192 | 0.999993 | 0.57% |

All 8 checks passed with PCC of at least 0.999991, and `tt_therm_trip_count` stayed at 0.

## Real-weight Llama-3.3-70B-Instruct decode on card 0

This is the first end-to-end run of the real model on one P150a. Unlike the synthetic 12.7 tok/s run above, every weight here comes from `unsloth/Llama-3.3-70B-Instruct`, compressed with `r5_cal`.

### Full 80-layer pack

`probes/pack_70b_stream.py` packed all 80 layers with `r5_cal`, 64 calibration windows, AWQ scales searched on 1,024 output columns and a 4,096-wide block-diagonal `down_proj` Hessian. The run took 98 minutes, about 69 s per layer, with 12.2 GiB peak host memory. It downloaded 136.5 GB of shards, with the first shard already on disk from an earlier attempt, kept at most 9.97 GB of raw shards on disk and left none behind.

| Compressed size | Bytes | GB |
|---|---:|---:|
| 80-layer body at 3.30 bpw | 28,236,054,528 | 28.24 |
| Embeddings + lm_head (BFP8 at 8.5 bpw) | 2,232,680,448 | 2.23 |
| **Total** | **30,468,734,976** | **30.47** |

That matches the 30.47 GB projection. The pack directory itself is 35.0 GB because it stores the tables as BF16 and also keeps the resume state and a duplicate embedding file.

| Layers | Mean bpw | Mean layer output error (relative MSE) |
|---|---:|---:|
| 0–9 | 3.359 | 0.040 |
| 10–19 | 3.342 | 0.073 |
| 20–29 | 3.325 | 0.110 |
| 30–39 | 3.308 | 0.108 |
| 40–49 | 3.292 | 0.126 |
| 50–59 | 3.275 | 0.148 |
| 60–69 | 3.258 | 0.158 |
| 70–79 | 3.241 | 0.099 |

The mean per-layer error is 0.108, peaking at 0.176 on layer 63. Error grows through the later layers while the bit budget slopes downward.

### Speed and memory

`probes/decode_llama_card.py --packed` generated 64 tokens for each of the four standard prompts. The body loaded in about 45 s and peak host memory was 5.8 GiB.

| Measurement | Real `r5_cal` | Earlier synthetic `r4_down` |
|---|---:|---:|
| Mean ms/token | **78.55** | 78.88 |
| Median ms/token | 78.42 | 78.72 |
| End-to-end tok/s | **12.73** | 12.68 |
| Whole token trace on card 0 | 78.18 ms | 78.15 ms |
| Linear projections alone, unfused | 67.43 ms | 67.42 ms |

| DRAM allocation | Bytes | GiB |
|---|---:|---:|
| 80-layer body weights and tile metadata | 28,510,332,928 | 26.55 |
| BFP8 lm_head | 1,145,118,720 | 1.07 |
| 256-token BF16 KV cache and RMSNorm weights | 104,988,672 | 0.10 |
| **Total** | **29,760,440,832** | **27.72** |
| Usable DRAM on card 0 | 33,910,295,552 | 31.58 |

| Component | ms per token |
|---|---:|
| gate + up matmul | 35.31 |
| down_proj matmul | 17.88 |
| RoPE, KV, attention + o_proj | 11.89 |
| q/k/v matmul | 7.82 |
| Final norm + lm_head | 2.34 |
| Residual add + RMSNorm | 1.79 |
| SiLU × up | 0.44 |

No OOM, every logit was finite, and `tt_therm_trip_count` stayed at 0 on both cards.

### Agreement with the CPU reference

`stack_matmul.unpack_matrix` decodes the packed bytes back into weights. On the earlier 2-layer pack it reproduced the saved reference weights exactly.

| Layer 0 group | PCC | Relative error |
|---|---:|---:|
| qkv | 0.999995 | 0.56% |
| o | 0.999992 | 0.58% |
| gu | 0.999993 | 0.57% |
| down | 0.999995 | 0.56% |

`probes/check_packed_cpu.py` then ran the full 80-layer model on CPU, one unpacked layer at a time, teacher-forced over the first 16 generated tokens of each prompt. It used 4.4 GiB peak host memory.

| Prompt | Next-token agreement | Mean logit PCC | First-token logit PCC |
|---|---:|---:|---:|
| factual | 16/16 | 0.99940 | 0.99955 |
| math | 16/16 | 0.99925 | 0.99858 |
| code | 16/16 | 0.99949 | 0.99936 |
| json | 16/16 | 0.99924 | 0.99944 |

All 64 checked next-token choices match the CPU reference.

### Quality on the 8B evaluation sets

The same evaluation text was scored on card 0 with `--eval-text` and `--held-text`. To confirm that the on-card scorer agrees with the CPU one, it was also run on the 8B `r5_cal` weights.

| Model | Scored on | WikiText PPL | Held-out PPL | Suite NLL |
|---|---|---:|---:|---:|
| Llama-3.1-8B BF16 | CPU | 9.37 | 21.68 | 1.324 |
| Llama-3.1-8B BFP4 | CPU | 10.28 | 23.08 | 1.246 |
| Llama-3.1-8B `r5_cal` | CPU | 17.53 | 38.00 | 1.172 |
| Llama-3.1-8B `r5_cal` | card 0 | 17.63 | 38.57 | 1.159 |
| **Llama-3.3-70B `r5_cal`** | card 0 | **12.13** | **21.52** | 1.841 |

Per-prompt suite NLL for the 70B model: factual 1.745, math 2.953, code 0.824, json 0.388, reasoning 1.410, science 3.723.

- The compressed 70B model is well ahead of the compressed 8B model on both perplexity sets and roughly level with BF16 8B on the held-out set. It is still behind BF16 and BFP4 8B on the 512-token WikiText set.
- No BF16 Llama-3.3-70B baseline was measured, so the loss caused by compression at 70B is not yet known.
- Suite NLL is higher than for 8B. It scores short reference answers, and this model tends to open with longer preambles, so it partly reflects style.

### Real Llama-3.3-70B on card 1

The same packed `r5_cal` Llama-3.3-70B-Instruct model was loaded on card 1, which sits on a PCIe Gen4 x1 link. It generated the same four 64-token samples as card 0, with every token identical.

| Card | tok/s | Mean ms/token | Median ms/token | DRAM | Peak host RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 12.73 | 78.55 | 78.42 | 27.72 GiB | 5.8 GiB |
| 1 | 12.71 | 78.67 | 78.56 | 27.72 GiB | 5.8 GiB |

Layer-0 matmuls on card 1 matched the unpacked reference with PCC of at least 0.999992. Neither card reported a thermal trip.

## Faster decode kernel: independent DRAM streaming

The fused decode kernel inherited the stock round-robin handoff: the four cores that share a DRAM bank took turns issuing reads, three subblocks at a time, passing a semaphore around the ring. On the mixed BFP4/BFP2 MLP matrices that handoff left about a fifth of the DRAM bandwidth unused. Each core now streams on its own. `--ring` restores the old schedule.

Two smaller changes went in with it. The attention output is now gathered into `o_proj` by all 32 cores in parallel instead of by one root core issuing 512 small reads. Per-core bank placement moved from compile-time to runtime arguments, so each geometry compiles once instead of once per core. The packed weights are unchanged.

### Bandwidth per projection group

Effective bandwidth is packed weight bytes divided by traced matmul time. The two-layer columns use layers 0 and 40 (two chunks for `lm_head`) at 4 cores per bank and `subblock_k` 64; short traces carry more fixed overhead, so the full-model column is the better absolute figure.

| Group | Shape | GB per token | Ring, 2 layers (GB/s) | Independent, 2 layers (GB/s) | Full model ms | Full model GB/s |
|---|---|---:|---:|---:|---:|---:|
| qkv | 8192 × 10240 | 3.77 | 464 | 443 | 7.74 | **488** |
| o | 8192 × 8192 | 3.02 | 459 | 461 | 6.25 | **483** |
| gate + up | 8192 × 57344 | 14.02 | 401 | 495 | 28.02 | **500** |
| down | 28672 × 8192 | 7.43 | 412 | 489 | 14.99 | **495** |
| lm_head | 8192 × 32768 × 4 | 1.14 | 503 | 502 | 2.37 | **481** |

All 80 layers of body matmuls now take 56.76 ms, or 497 GB/s, against 67.43 ms and 419 GB/s before. The theoretical floor at 512 GB/s is 55.1 ms. qkv, o and lm_head were already close to the bandwidth limit. The attention overhead came from the serial gather into `o_proj`, which cost about 26 µs per layer and now costs under 1 µs.

### What else was tried

Geometry sweep with the original ring schedule, GB/s over layers 0, 20, 40 and 60:

| Cores per bank | subblock_k | qkv | o | gate + up | down |
|---:|---:|---:|---:|---:|---:|
| 4 | 64 | 458 | 433 | 393 | 401 |
| 2 | 64 | 444 | 437 | 341 | 342 |
| 8 | 64 | 368 | 366 | 363 | 379 |
| 4 | 16 | 328 | 321 | 246 | 255 |
| 4 | 32 | 428 | 413 | 328 | 353 |
| 4 | 128 | 451 | 393 | 434 | 454 |
| 8 | 128 | 361 | 324 | 412 | 398 |

The card exposes an 11 × 10 compute grid, and each bank's columns must divide evenly, so 6, 12 and 14 cores per bank were not usable. 5 and 10 on qkv and 7 on gate + up were no faster. Split-K by 2 on down was no faster and changed the output; split-K by 7 did not finish and was abandoned.

Read schedule on gate + up, layers 0 and 40:

| Schedule | µs per layer | GB/s |
|---|---:|---:|
| sbk 64, 3 buffers, ring of 3 (original) | 454.8 | 390 |
| sbk 128, 3 buffers, ring of 3 | 406.0 | 437 |
| sbk 128, 2 buffers, ring of 2 | 590.1 | 300 |
| sbk 128, 4 buffers, ring of 4 | 372.4 | 476 |
| sbk 128, 3 buffers, ring of 1 | 362.9 | 489 |
| sbk 128, 3 buffers, ring of 6 | 691.7 | 256 |
| sbk 64, 6 buffers, 3 extra in flight, ring of 3 | 362.3 | 489 |
| sbk 64, 3 buffers, no ring | 360.3 | 492 |

`subblock_k` 256 gave wrong results (PCC 0.991), so 128 is the practical limit. Without the ring, `subblock_k` 32 or 128, four buffers, extra blocks in flight, other core counts, smaller read packets and rotated virtual channels gave no consistent gain. Skipping the per-matrix metadata fetch and its cache invalidation saved nothing measurable, and the output scatter on gate + up and down adds about 1 µs.

| Math fidelity (FP32 accumulation, no ring) | gate + up µs | PCC | down µs | PCC |
|---|---:|---:|---:|---:|
| LoFi | 358.4 | 0.999993 | 192.9 | 0.999993 |
| HiFi2 | 361.1 | 0.999993 | 193.4 | 0.999993 |
| HiFi4 | 358.3 | 0.999993 | 197.4 | 0.999993 |

Fidelity made no difference to speed or output. Turning off FP32 accumulation was no faster and dropped PCC to 0.9994.

### Real Llama-3.3-70B end to end

Same packed `r5_cal` weights on card 0, four prompts × 64 tokens.

| Measurement | Before | After |
|---|---:|---:|
| End-to-end tok/s (mean) | 12.73 | **14.76** |
| Mean ms/token | 78.55 | **67.77** |
| Median ms/token | 78.42 | **64.94** |
| Whole token trace on card 0 | 78.18 ms | **64.33 ms** |
| DRAM | 27.72 GiB | 27.71 GiB |

| Component | Before (ms) | After (ms) |
|---|---:|---:|
| gate + up matmul | 35.31 | 28.05 |
| down_proj matmul | 17.88 | 15.09 |
| RoPE, KV, attention + o_proj | 11.89 | 9.10 |
| q/k/v matmul | 7.82 | 7.86 |
| Final norm + lm_head | 2.34 | 2.35 |
| Residual add + RMSNorm | 1.79 | 1.88 |
| SiLU × up | 0.44 | 0.50 |

All 256 generated tokens and every logit are bit-identical to the earlier run, so the 64/64 CPU agreement above still holds. Layer-0 matmuls kept PCC of at least 0.999992, and neither card reported a thermal trip. Peak host memory fell to 3.4 GiB because the lm_head is packed one DRAM bank at a time and the layer-0 check unpacks one bank at a time.

### Llama-3.1-8B `r5_cal`

| Measurement | Before | After |
|---|---:|---:|
| End-to-end tok/s (mean) | 87.9 | **93.3** |
| Mean ms/token | 11.37 | 10.71 |
| Median ms/token | 11.36 | **9.21** |
| Whole token trace on card 0 | 11.15 ms | **8.81 ms** |
| gate + up | 3.65 ms | 2.90 ms |
| down_proj | 1.89 ms | 1.59 ms |
| RoPE, KV, attention + o_proj | 2.51 ms | 1.77 ms |

All 256 tokens match the earlier 8B run, DRAM is unchanged at 3.29 GiB, and there were no thermal trips.

Both new runs shared the host with a background 70B packing job, which added occasional host stalls (one 8B token took 115 ms). The mean figures include those stalls; the median and the on-card trace are closer to the kernel's own speed.

## Whole-token trace and optimized speculative decoding

| Real Llama-3.3-70B `r5_cal`, Card 0, 4 × 64 tokens | Decode speed | Speedup | Greedy tokens matching baseline |
| :--- | :---: | :---: | :---: |
| Single-token baseline (`M=1`) | 14.76 tok/s | 1.00× | — |
| Whole-token trace with on-device argmax (`M=1`, `--whole-trace`) | **15.58 tok/s** | 1.06× | **256/256** |
| Initial speculative decoding (70B `M=4` + 8B draft) | 20.80 tok/s | 1.41× | **256/256** |
| Speculative decoding with on-device argmax and contiguous transfers | 21.65 tok/s | 1.47× | **256/256** |
| Optimized speculative decoding with NOC DMA RMSNorm | **24.97 tok/s** | **1.69×** | **256/256** |

![Real 70B decode progression](../assets/chart-70b-decode.png)

**Whole-token `M=1` trace.** `decode_llama_card.py --whole-trace` places the embedding and RoPE tables in card DRAM. One captured trace per token loads the input embedding and RoPE vectors, runs all 80 layers and the output head, selects the next token with an on-device argmax, and advances the decoding state. The host queues the traces and reads all generated tokens at the end. Mean time dropped from 67.77 ms to **64.18 ms** (median 64.94 → **64.17 ms**). The additional embedding storage raised DRAM use to **29.67 / 31.58 GiB**. The whole-token timing averages all 64 tokens per prompt, including the first token after the prompt; the baseline times the 63 subsequent decode steps.

**Contiguous transfers and on-device argmax.** The speculative verifier now moves contiguous blocks between gate/up, down and output-head buffers and writes the SiLU product back into the gate buffer. A 32-core argmax returns only the selected token IDs to the host. This reduced the 70B `M=4` trace from 105.11 to **102.76 ms**, and suite speed rose from 20.80 to **21.65 tok/s**.

**RMSNorm NOC transfers.** Profiling showed that RMSNorm took 25.59 ms of the 102.95 ms verify trace. Hardware NOC DMA now scatters each normalized row into the multi-row input, and the broadcast to the other cores is split across NOC 0 and NOC 1. In a standalone benchmark, 161 four-row RMSNorms dropped from 25.80 to **10.30 ms**. The full verify trace dropped to **87.26 ms**; the 8B draft trace takes **9.14 ms**. Both models remain resident in **31.02 / 31.71 GiB** DRAM.

| Prompt (tok/s, 64 tokens, Card 0) | Initial spec | On-device argmax | Optimized RMSNorm | Acceptance | Tok / step | Bit-identical to `M=1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `factual` | 18.78 | 19.39 | **22.86** | 61.2% | 2.78 | **64/64** |
| `math` | 22.27 | 22.72 | **26.86** | 78.9% | 3.37 | **64/64** |
| `code` | 18.50 | 19.37 | **21.87** | 57.1% | 2.67 | **64/64** |
| `json` | 24.90 | 26.66 | **29.90** | 94.0% | 3.76 | **64/64** |
| **4-prompt suite** | **20.80** | **21.65** | **24.97** | **70.9%** | **3.08** | **256/256** |
| `wikitext` (64-tok cont.) | 17.32 | 19.91 | **22.51** | 59.4% (41/69) | 2.78 | — |

Raw results and the log summary for the 24.97 tok/s run are in [`docs/decode-benchmarks/`](decode-benchmarks/). All optimized runs reported zero thermal trips.

Reproduction on Card 0:

```bash
export TT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
nice -n 10 python probes/decode_llama_card.py --recipe r5_cal_whole \
  --packed weights/llama70b_real --tokens 64 --max-len 256 --whole-trace --no-verify \
  --out out/r70n_whole.json
nice -n 10 python probes/decode_spec_card.py --M 4 --sbk 32 --tokens 64 --max-len 256 \
  --wikitext-tokens 64 --ref-json out/r70n.json --out out/spec70_m4_opt2.json
```

## Speculative decoding on one P150a: 70B `M=4` verify + 8B draft

This section records the initial speculative implementation; the optimized results are above.

Because the independent-streaming kernel already reaches **497 GB/s** of P150a's 512 GB/s GDDR6 bandwidth, single-token (`M=1`) decode of 70B `r5_cal` hits a physical ceiling near 15.5 tok/s. Blackhole's `_llk_math_custom_mm_` natively supports multi-row `Tile([M, 32])` inputs for `M ∈ {1, 2, 4}` with `DefaultSplitAcc`, amortizing one DRAM weight read across `M=4` tokens at virtually identical matmul latency (`gate+up`: 453.7 vs 451.0 µs, `down`: 240.9 vs 243.2 µs, `min_pcc = 0.999992`) and zero weight repack.

Both real 80-layer Llama-3.3-70B `r5_cal` (`M=4` verifier, 27.72 GiB) and real 32-layer Llama-3.1-8B `r5_cal` (`M=1` draft, 3.29 GiB) fit simultaneously on Card 0 in **31.01 / 31.71 GiB** usable DRAM (sharing `cb1` and L1 metadata `scratch`). On each step the 8B draft proposes `k=3` tokens (`9.20 ms`/token trace) and the 70B verifies all 4 tokens in one batched forward pass (`105.11 ms` trace).

| Prompt (64 tokens, Card 0) | Non-spec `M=1` | Spec `M=4` (8B draft) | Acceptance | Tok / step | Bit-identical to `M=1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `factual` | 14.76 tok/s (mean) | **18.78 tok/s** | 61.2% (41/67) | 2.78 | **64/64** |
| `math` | 14.76 tok/s (mean) | **22.27 tok/s** | 78.9% (45/57) | 3.37 | **64/64** |
| `code` | 14.76 tok/s (mean) | **18.50 tok/s** | 57.1% (40/70) | 2.67 | **64/64** |
| `json` | 14.76 tok/s (mean) | **24.90 tok/s** | 94.0% (47/50) | 3.76 | **64/64** |
| **4-prompt suite** | **14.76 tok/s** | **20.80 tok/s** | **70.9%** | **3.08** | **256/256 (100%)** |
| `wikitext` (64-tok cont.) | — | **17.32 tok/s** | 59.4% (41/69) | 2.78 | — |

## `r6_70b`: a 3.56 bpw 70B layout

`r6_70b` keeps the `r5_cal` quantizer and every layer's 3.30 bpw allocation, then hands out the extra BFP4 tiles in proportion to the smoothed per-layer error measured on the 3.30 bpw pack. Layers 50–70, where that error peaked at 0.176 on layer 63, get 1.5× the extra share. Layer budgets range from 3.38 to 3.68 bpw, and layers 50–70 sit at 3.63–3.68 bpw.

The target is 3.56 bpw rather than exactly 3.50, which would have used about 29.3 GiB. A synthetic 80-layer decoder in this exact layout fit on card 0 in **29.79 GiB** of 31.58 GiB, leaving 1.79 GiB free, and ran at 12.77 tok/s (78.32 ms/token).

`pack_70b_stream.py --eval-text` carries the evaluation sets through the same streaming pass: the original BF16 layers, the newly packed layers and any earlier pack named by `--compare`. At the end it writes BF16 perplexity and the KL divergence of each compressed stream to `eval.json`. A 2-layer run of this path carried all three streams, and the packed layers matched their CPU reference on card 0 with PCC of at least 0.999990. The full 80-layer `r6_70b` pack and BF16 baseline have now completed and been verified on card 0:

### Real 80-layer `r6_70b` (3.56 bpw) vs `r5_cal` (3.30 bpw) and BF16

| Metric | BF16 (CPU stream) | `r5_cal` (3.30 bpw) | `r6_70b` (3.56 bpw) |
| :--- | :---: | :---: | :---: |
| **WikiText PPL (512 tok, CPU stream)** | 6.73 | 12.33 | **10.31** |
| **WikiText PPL (512 tok, Card 0)** | — | 12.13 | **10.22** |
| **Held-out PPL (2,048 tok, CPU stream)** | 16.83 | 21.59 | **19.88** |
| **Held-out PPL (2,048 tok, Card 0)** | — | 21.52 | **19.80** |
| **KL vs BF16 (WikiText / held-out)** | 0 / 0 | 0.535 / 0.348 | **0.375 / 0.273** |
| **Top-1 agreement vs BF16 (WikiText / held-out)** | 100% / 100% | 77.7% / 75.3% | **82.7% / 77.6%** |
| **Card 0 decode speed (mean / median / trace)** | — | **14.76 tok/s** (64.94 / 64.33 ms) | **13.20 tok/s** (69.34 / 69.61 ms) |
| **Card 0 matmul bandwidth (`gu` / `down`)** | — | 500.2 / 495.4 GB/s | **501.0 / 498.5 GB/s** |
| **Card 0 DRAM used (of 31.58 GiB)** | — | 27.71 GiB | **29.79 GiB** |
| **CPU next-token match (4 × 16 tokens)** | — | 64/64 | **64/64** (min PCC 0.99919) |
| **Thermal trips** | — | 0 | **0** |

#### `r6_70b` Card 0 64-token samples
- **factual:** *"The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1913, after a long process of selection that began in 1901, when Australia became a federation. At the time of federation, the two largest cities in Australia, Sydney and Melbourne, were both vying to be the capital"*
- **math:** *"To find out how much change Maya gets, we need to follow these steps: 1. Calculate the total cost of the pens: 7 pens × $3 per pen = $21 2. Subtract the total cost from the amount Maya paid: $50 (amount paid) - $21 (total cost"*
- **code:** clean iterative Python `fibonacci(n)` with docstring.
- **json:** `{"name": "Alice", "age": 34, "city": "Lisbon"}`.

## DeepSeek-R1-Distill-Llama-70B streaming pack test (2 layers)

`deepseek-ai/DeepSeek-R1-Distill-Llama-70B` is ungated and uses the same Llama geometry and RoPE scaling as Llama-3.3-70B, stored in 17 shards of up to 10.5 GB. Its tokenizer is declared as `LlamaTokenizerFast`, which transformers 5.16 rebuilds into a tokenizer that drops spaces, so the loader now falls back to the model's own `tokenizer.json`. Prompts for this model use its chat template, which opens the reply with `<think>`.

The first two real layers were packed with `r5_cal` at 3.30 bpw using 8 calibration windows, in about 45 s per layer and 9.4 GiB peak host RAM. All 8 fused matrices ran on card 1 with PCC of at least 0.999992 against the CPU reference. The full 80-layer pack (`weights/ds70_real`, `r5_cal`, 3.30 bpw, 64 calibration windows) finished at 10:14 PM PT on December 29, 2026, and was benchmarked on card 0.

### Real 80-layer DeepSeek-R1-Distill-Llama-70B (`r5_cal`, 3.30 bpw) on card 0

| Metric | DeepSeek-R1-Distill-Llama-70B `r5_cal` |
| :--- | :---: |
| **CPU next-token match (4 × 16 tokens)** | **64/64** (min PCC 0.99906) |
| **Decode speed, whole-token trace (mean / median)** | **15.58 tok/s** (64.17 / 64.16 ms) |
| **Decode speed, per-token trace (mean / median)** | **15.50 tok/s** (64.53 / 64.42 ms) |
| **On-card trace** | 64.21 ms |
| **Matmul bandwidth (`gu` / `down`)** | 500.8 / 496.5 GB/s |
| **DRAM used (of 31.58 GiB)** | **27.71 GiB** (29.67 GiB with whole-token trace) |
| **WikiText PPL (512 tok, card 0)** | 16.66 |
| **Held-out PPL (2,048 tok, card 0)** | 34.59 |
| **Layer-0 matmul checks** | min PCC 0.999992 |
| **Thermal trips** | 0 |

Prompts used DeepSeek's own chat template, which opens the reply with `<think>`, so the 64-token samples are the start of the reasoning trace:

- **factual:** *"Okay, so I need to figure out the capital of Australia and why it was chosen. I remember that Australia has states, and each state has its own capital. ..."*
- **math:** *"Okay, so Maya is buying pens from a shop. Each pen costs $3, and she's buying 7 of them. She pays with a $50 bill, ..."*
- **code:** *"Okay, I need to write a Python function that returns the n-th Fibonacci number using an iterative approach. ..."*
- **json:** *"Okay, so I've got this query where the user wants me to extract name, age, and city as JSON ..."*

The whole-token trace produced token-identical samples to the per-token trace on all four prompts. Raw outputs: [benchmarks/deepseek-r1-70b/](../benchmarks/deepseek-r1-70b/) (`ds70_card0_eval.json` card run with perplexity, `ds70_card0.json` per-token trace with saved logits, `ds70_card0_whole.json` whole-token trace, `ds70_cpu.json` CPU reference comparison).

```bash
TT_VISIBLE_DEVICES=0 python probes/decode_llama_card.py --packed weights/ds70_real --recipe r5_cal --tokens 64 --max-len 256 --chunk 8 \
  --eval-text data/wiki_test.txt --held-text data/held5.txt --out out/ds70_card0_eval.json
TT_VISIBLE_DEVICES=0 python probes/decode_llama_card.py --packed weights/ds70_real --recipe r5_cal --tokens 64 --max-len 256 --chunk 8 \
  --save-logits out/ds70_logits.pt --out out/ds70_card0.json
python probes/check_packed_cpu.py --packed weights/ds70_real --logits out/ds70_logits.pt --tokens 16 --out out/ds70_cpu.json
```

The perplexity run ends with the KV position at the end of the 256-token cache, so the optional timing breakdown that follows it fails with an index error; the samples, speed and perplexity are written before that point, and the speed and breakdown above come from the separate logits run.

## 64-token generations

#### real 70B factual

````text
The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1908, after a long process of selection. Here's a brief history of why Canberra was chosen:

In the late 19th century, Australia was a federation of six colonies, each with its own capital city. When the country
````

#### real 70B math

````text
To find out how much change Maya gets, we need to calculate the total cost of the pens and subtract it from the amount she paid.

Step 1: Calculate the total cost of the pens.
Total cost = Number of pens x Price per pen
Total cost = 7 x $3
Total cost = $
````

#### real 70B code

````text
### Fibonacci Function
Here's a Python function that calculates the n-th Fibonacci number iteratively:

```python
def fibonacci(n):
    """
    Returns the n-th Fibonacci number iteratively.

    Args:
        n (int): The position of the Fibonacci number to return.

    Returns:
        int: The n-th
````

#### real 70B json

````text
Here is the extracted information as JSON:

```json
{
  "name": "Alice",
  "age": 34,
  "city": "Lisbon"
}
```
````

All four answers are coherent and on task. The factual answer names Canberra and the correct 1908 selection year. The JSON answer is valid and correct and stopped after 37 tokens. The math and code answers were cut off by the 64-token limit before reaching the result.

### Longer generations (up to 200 tokens)

A second run continued the three unfinished prompts. Its first 64 tokens are identical to the run above.

#### real 70B factual, longer

````text
The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1908, after a long process of selection. Here's a brief history of why Canberra was chosen:

In the late 19th century, Australia was a federation of six colonies, each with its own capital city. When the country became a single nation in 1901, there was a need for a new capital that would be neutral, not favoring any particular state. After a long debate, the Australian government decided to create a new city, rather than choosing an existing one, to serve as the capital.

Several sites were considered, including Sydney, Melbourne, and Brisbane, but they were all seen as being too closely associated with their respective states. A committee was formed to find a suitable location, and after considering several options, they recommended a site between Sydney and Melbourne, which is where Canberra is located today.

Canberra was chosen for several reasons:

1. **Geographical location**: Canberra is situated
````

#### real 70B math, longer

````text
To find out how much change Maya gets, we need to calculate the total cost of the pens and subtract it from the amount she paid.

Step 1: Calculate the total cost of the pens.
Total cost = Number of pens x Price per pen
Total cost = 7 x $3
Total cost = $21

Step 2: Subtract the total cost from the amount Maya paid.
Change = Amount paid - Total cost
Change = $50 - $21
Change = $29

So, Maya gets $29 in change.
````

#### real 70B code, longer

````text
### Fibonacci Function
Here's a Python function that calculates the n-th Fibonacci number iteratively:

```python
def fibonacci(n):
    """
    Returns the n-th Fibonacci number iteratively.

    Args:
        n (int): The position of the Fibonacci number to return.

    Returns:
        int: The n-th Fibonacci number.

    Raises:
        ValueError: If n is less than 0.
    """
    if n < 0:
        raise ValueError("n must be a non-negative integer")
    elif n <= 1:
        return n

    # Initialize variables
    a, b = 0, 1

    # Iterate to calculate the n-th Fibonacci number
    for _ in range(2, n + 1):
        a, b = b, a + b

    return b


# Example usage
if __name__ == "__main__":
    n = 10
    print(f"The {n}-th Fibonacci number is: {fib
````

The math answer reaches the correct $29 and the Fibonacci function is correct. The factual answer has two inaccuracies: Australia was not a federation in the late 19th century, and the capital site was chosen by Parliament rather than by a committee's recommendation. It does capture the Sydney–Melbourne compromise.

## 64-token generations

Greedy 64-token completions. BF16 and BFP4 use a BF16 head; `r4_down` uses BFP8 embeddings and lm_head.

### factual

**BF16**

````text
The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1908, after a long and contentious debate between the cities of Sydney and Melbourne. Here's a brief history of how Canberra became the capital:

**The Background**

In 1900, Australia gained independence from the United Kingdom and became
````

**BFP4**

````text
The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1908, after a long and contentious process. Here's a brief history:

**The Background**

In the late 19th century, Australia was a collection of six separate colonies, each with its own government and capital city. The
````

**r4_down (BFP8 head)**

````text
The capital of Australia is actually a bit of a story. Australia does not have a single capital city, but rather a number of capitals, depending on the state or territory.

However, if you're referring to the capital of the country as a whole, the answer is that the capital was chosen to be a compromise between
````

### math

**BF16**

````text
Here are the steps to calculate the change Maya gets:

1. Calculate the total cost of the pens:
7 pens x $3 per pen = $21
2. Maya pays with a $50 bill, so we need to subtract the total cost of the pens from $50 to find the change:
$50 (
````

**BFP4**

````text
Here are the steps to calculate the change Maya gets:

1. Calculate the total cost of the pens:
7 pens x $3 per pen = $21
2. Subtract the total cost from the $50 bill:
$50 - $21 = $29
3. The change Maya gets is $29.

So
````

**r4_down (BFP8 head)**

````text
To find the amount of change Maya gets, we need to calculate the total cost of the pens she buys and then subtract that from the $50 bill.

First, we need to find the total cost of the pens:

The cost of 7 pens is 7 x $3 = $21.

Next, we need
````

### code

**BF16**

````text
**Fibonacci Function**
=======================

The following Python function calculates the n-th Fibonacci number iteratively.

```python
def fibonacci(n):
    """
    Returns the n-th Fibonacci number iteratively.

    Args:
        n (int): The position of the Fibonacci number to calculate.

    Returns:
        int:
````

**BFP4**

````text
**Fibonacci Function**
=======================

Here is a Python function that returns the n-th Fibonacci number using an iterative approach:

```python
def fibonacci(n):
    """
    Returns the n-th Fibonacci number.

    Args:
        n (int): The index of the Fibonacci number to return.

    Returns:
       
````

**r4_down (BFP8 head)**

````text
Here is a Python function that returns the n-th Fibonacci number iteratively:

```python
def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return b
```

This function uses a simple iterative approach
````

### json

**BF16**

````text
Here is the extracted information in JSON format:

```
{
  "name": "Alice",
  "age": 34,
  "city": "Lisbon"
}
```

Note: I didn't include the occupation ("engineer") as it was not requested in the original prompt. If you'd like
````

**BFP4**

````text
Here is the extracted information in JSON format:

```
{
  "name": "Alice",
  "age": 34,
  "city": "Lisbon"
}
```

Note: I assumed "Lisbon" as the city, since it was mentioned in the context of "lives in Lisbon
````

**r4_down (BFP8 head)**

````text
Here is the extracted information in JSON format:

```json
{
  "name": "Alice",
  "age": 34,
  "city": "Lisbon",
  " occupation": "engineer"
}
```

Note: I corrected the city name from "Lisbon" to "Lis
````

- **Factual:** `r4_down` opens with a confused claim about multiple capitals and then describes a compromise, but does not name Canberra within 64 tokens.
- **Math:** `r4_down` gets the $21 cost right and is on the correct path when the sample ends.
- **Code:** `r4_down` writes a complete iterative Fibonacci function. It returns `b`, so it is one position ahead of the 0-indexed reference, which returns `a`.
- **JSON:** `r4_down` produces parseable JSON, with an extra `" occupation"` key that has a leading space.

BF16 and BFP4 spend their first 64 code tokens on a docstring. A separate 128-token code-only run shows where they go next:

<details><summary>128-token code samples for BF16 and BFP4</summary>

**BF16**

````text
**Fibonacci Function**
======================

Here is a Python function that returns the n-th Fibonacci number iteratively:

```python
def fibonacci(n):
    """
    Returns the n-th Fibonacci number iteratively.

    Args:
        n (int): The position of the Fibonacci number to return.

    Returns:
        int: The n-th Fibonacci number.
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")
    elif n == 1:
        return 0
    elif n == 2:
        return 1

    a, b = 0, 1
   
````

**BFP4**

````text
**Fibonacci Function**
=======================

Here is a Python function that returns the n-th Fibonacci number using an iterative approach:

```python
def fibonacci(n):
    """
    Returns the n-th Fibonacci number.

    Args:
        n (int): The index of the Fibonacci number to return.

    Returns:
        int: The n-th Fibonacci number.
    """
    if n <= 1:
        return n

    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b

    return b
```

**Example
````

</details>

<details><summary>r4_q 64-token samples</summary>

**factual**

````text
The capital of Australia is actually a bit of a story. The country's capital is a bit of a compromise, and it was chosen for a number of reasons.

The capital of Australia is actually a bit of a compromise, and it was chosen for a number of reasons.

The country's capital is a bit of a
````

**math**

````text
To find the change, we need to calculate the total cost of the pens and then subtract the cost from the bill.

Step 1: Calculate the total cost of the pens
The cost of 7 pens is 7 x $3 = $21.

Step 2: Subtract the cost from the bill
The
````

**code**

````text
Here is a Python function that returns the n-th Fibonacci number iteratively:

```python
def fib(n):
    a, b = 0, 1
    for i in range(1, n + 1):
        a, b = b, a + b
    return b
``

This
````

**json**

````text
Here is the extracted information in JSON format:

```json
{
  "name": "Alice",
  "age": 34,
  "city": "Lisbon"
}
```

Note: I've assumed that "Lisbon" is a typo and the correct spelling is "Lisbon" (
````

</details>

## Earlier 32-token generations

Greedy 32-token completions. ⏎ marks a line break.

| Prompt | BF16 | BFP4 | r3_fold (3.245 70B bpw) |
|---|---|---|---|
| factual | The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1908, after a long and contentious debate between the cities of Sydney and | The capital of Australia is Canberra. Canberra was chosen as the capital of Australia in 1908, after a long and contentious process. Here's a brief history | The capital of Australia is Canberra, which was chosen as the capital in 1908. Canberra was chosen as the capital because it was considered to be a more |
| math | Here are the steps to calculate the change Maya gets: ⏎  ⏎ 1. Calculate the total cost of the pens: ⏎ 7 pens x $3 per pen = $21 ⏎  | Here are the steps to calculate the change Maya gets: ⏎  ⏎ 1. Calculate the total cost of the pens: ⏎ 7 pens x $3 per pen = $21 ⏎  | To calculate the change Maya gets, we need to follow these steps: ⏎  ⏎ 1. Calculate the total cost of the pens. ⏎ 2. Subtract the cost of the pens |
| code | &#42;&#42;Fibonacci Function&#42;&#42; ⏎ ======================= ⏎  ⏎ The following Python function calculates the n-th Fibonacci number iteratively. ⏎  ⏎ &#96;&#96;&#96;python ⏎ def fibonacci(n): ⏎     """ ⏎     | &#42;&#42;Fibonacci Function&#42;&#42; ⏎ ======================= ⏎  ⏎ Here is a Python function that returns the n-th Fibonacci number using an iterative approach: ⏎  ⏎ &#96;&#96;&#96;python ⏎ def fibonacci(n | Here is a Python function that returns the n-th Fibonacci number iteratively: ⏎  ⏎ &#96;&#96;&#96;python ⏎ def fibonacci(n): ⏎     f = 0 ⏎     for i in |
| json | Here is the extracted information in JSON format: ⏎  ⏎ &#96;&#96;&#96; ⏎ { ⏎   "name": "Alice", ⏎   "age": 34, ⏎   "city": "L | Here is the extracted information in JSON format: ⏎  ⏎ &#96;&#96;&#96; ⏎ { ⏎   "name": "Alice", ⏎   "age": 34, ⏎   "city": "L | Here is the extracted information in JSON format: ⏎  ⏎ &#96;&#96;&#96;json ⏎ { ⏎   "name": "Alice", ⏎   "age": 34, ⏎   "city": " |

`r3_fold` stays on topic in all four prompts and produces a valid JSON start, where `prot12` invented a coastal location for Canberra and looped on the code prompt. The `r3_fold` Fibonacci function already looks unlikely to be correct (`f = 0`).

### Other recipes

<details><summary>mixed</summary>

- **factual:** I can only answer this question in a specific context, where I will be the one to answer about the capital of Australia, and why was it was chosen.
- **math:** assistant A, I was not able to find the correct answer, I was not able to find the correct answer, I was not able to find the correct answer
- **code:** To be the person who is in the new arrival of the ward of the same, I am the most of the best.&#42;&#42; the following &#42;&#42;the following &#42;&#42;
- **json:** Name: Alice, 34, - lives in Lisbon - working as an engineer ⏎ &#42; 1.1. Introduction ⏎ &#42; &#42;&#42;The following is a brief

</details>

<details><summary>ct</summary>

- **factual:** (indef ⏎ ) ⏎   ⏎   ⏎  (In  -  -   -   -  -  -  -  -  -  -  - 
- **math:** (1.  and ⏎ (1. And,  1. 1,     .   ,  and ⏎ (.
- **code:** &#42; ( ( " ( " " " " " " " " " " " " " " " " " " " " " " " " " " "
- **json:** ,,,, -,; (A—;, A;;, A;;, A;;, A, a;;;, a

</details>

<details><summary>gptq</summary>

- **factual:** The capital of Australia is Canberra. It was chosen because it is the capital of Australia.
- **math:** ## Step 1:  Maya buys 7 pens and pays with a $50 bill.  To find the change, we need to subtract the cost of
- **code:** I can write a function in Python that returns the n-th Fibonacci number iteratively. Here is the function: 1 2 3 4 5
- **json:** This is a string of text. The following text is extracted: " 34 " " " " " " " " " " " " " " " "

</details>

<details><summary>prot12</summary>

- **factual:** The capital of Australia is Canberra, and it was chosen because of its location. Canberra is situated on the Australian coast, and it is located on the banks of
- **math:** Step 1: Maya buys 7 pens for $3 each. The cost is $3 x 7 = $3 x 7 = $21. ⏎ 
- **code:** Here is a Python function that returns the n-th Fibonacci number iteratively: ⏎ &#96;&#96;&#96;python ⏎ def fib(n): ⏎     def fib(n): ⏎     def fib(n): ⏎ 
- **json:** JSON: ⏎ { ⏎ "Name": "Alice", ⏎ "Age": 34, ⏎ "City": "Lisbon" ⏎ "Occupation": "Engineer" ⏎ }

</details>

<details><summary>r3_edge</summary>

- **factual:** The capital of Australia is Canberra. Canberra was chosen as the capital of Australia because it was a compromise between the two main cities that were competing for the capital:
- **math:** To calculate the change, we need to subtract the cost of the pens from the amount Maya paid.  ⏎  ⏎ First, we calculate the cost of the pens. 
- **code:** Here is a Python function that returns the n-th Fibonacci number iteratively: ⏎  ⏎ &#96;&#96;&#96;python ⏎ def fibonacci(n): ⏎     def fib(n): ⏎         if n &lt;= 
- **json:** Here is the extracted JSON: ⏎  ⏎ &#96;&#96;&#96;json ⏎ { ⏎   "name": "Alice", ⏎   "age": 34, ⏎   "city": "Lisbon

</details>

<details><summary>r3_bias</summary>

- **factual:** The capital of Australia is Canberra, which was chosen as the capital in 1908. Canberra was chosen as the capital because of its proximity to the country's
- **math:** Step 1: Maya buys 7 pens for $3 each. ⏎ Step 2: Maya pays with a $50 bill. ⏎ Step 3: Calculate the
- **code:** Here is a Python function that returns the n-th Fibonacci number iteratively: ⏎ &#96;&#96;&#96;python ⏎ def fibonacci(n): ⏎     if n &lt;= 1: ⏎         return n
- **json:** Here is the extracted information in JSON format: ⏎  ⏎ { ⏎ "Name": "Alice", ⏎ "Age": 34, ⏎ "City": "Lisbon" ⏎ "Occup

</details>

## Single-P150a 70B projection (Llama-3.3-70B)

| Item | `r3_fold` | `r4_down` |
|---|---:|---:|
| Decoder body parameters | 68,451,041,280 | 68,451,041,280 |
| Body bits per weight | 3.245 | 3.300 |
| Body size | 27.77 GB | 28.24 GB |
| Embeddings + lm_head (BFP8 at 8.5 bpw) | 2.23 GB | 2.23 GB |
| **Total weights** | **30.00 GB** | **30.47 GB** |
| Total weights with BF16 head and embeddings | 31.97 GB | 32.44 GB |

The measured card 0 allocation above confirms the `r4_down` projection. Keeping the embedding table in host memory, since it is a lookup, would free another 1.12 GB.

## QuietBox 2 300B+ projection

Assumes four P150-class cards and 128 GB of nominal GDDR6. These are uniform-rate weight estimates and do not model a specific architecture or the embedding share.

| Parameters | 2.85 bpw (`gptq`) | 3.30 bpw (`r4_down`) | 2.5 bpw (all BFP2) | 4.5 bpw (BFP4) |
|---:|---:|---:|---:|---:|
| 300B | 106.9 | 123.8 | 93.8 | 168.8 |
| 320B | 114.0 | 132.0 | 100.0 | 180.0 |
| 330B | 117.6 | 136.1 | 103.1 | 185.6 |
| 350B | 124.7 | 144.4 | 109.4 | 196.9 |

At 3.30 bpw a 300B model needs about 123.8 GB, leaving only about 4.2 GB for KV cache and runtime. Going past 300B needs a lower rate, around 2.85 bpw.

## Reproducing

```bash
# Round 1 and 2 quality
python probes/bakeoff_8b.py --recipes bf16,gptq,prot12,prot36_down \
  --eval-text wiki_test.txt --calib-text wiki_train.txt --out bake2.json

# Round 3 quality and saved tile layouts
python probes/round3_8b.py --eval-text wiki_test.txt --calib-text wiki_train.txt \
  --out bake3.json --save-dir weights --layout-dir weights/layout

# 32-token generations
python probes/generate_8b.py --recipe r3_fold --weights weights/r3_fold --out gen_r3_fold.json

# Card 0 replay of the exact tile assignment
TT_VISIBLE_DEVICES=0 python probes/bench_compressed_matmul.py --recipe r3_fold \
  --layout weights/layout/r3_fold.npz --weights weights/r3_fold --out mm3.json

# Round 4 quality
python probes/round4_8b.py --eval-text wiki_test.txt --calib-text wiki_train.txt \
  --recipes r4_gate,r4_down,r4_q --target-bpw 3.30 --bfp8-head \
  --out bake4b.json --layout-dir weights/layout --save-dir weights --save r4_down

# Round 5 quality and held-out comparison
python probes/ablate_r5.py --out out/abl5.json
python probes/round5_8b.py --eval-text wiki_test.txt --calib-text calib5.txt --held-text held5.txt \
  --recipes r5_cal,r5_obs,r5_seq --save r5_cal --out bake5.json
python probes/eval_saved_8b.py --held-text held5.txt --models r4_down=weights/r4_down,bfp4=weights/bfp4 --out held5.json

# BFP8 head check and 64-token generations
python probes/eval_saved_8b.py --eval-text wiki_test.txt \
  --models bf16=,bfp4=weights/bfp4,r3_fold=weights/r3_fold,r4_down=weights/r4_down --out eval4.json
python probes/generate_r4.py --recipe r4_down --weights weights/r4_down --tokens 64 --bfp8-head --out gen64_r4_down.json

# Card 0 accuracy and stack benchmarks
TT_VISIBLE_DEVICES=0 python probes/bench_down_accuracy.py --layout weights/layout/r4_down.npz --weights weights/r4_down --out down4.json
TT_VISIBLE_DEVICES=0 python probes/bench_stack_8b.py --recipe r4_down --layout weights/layout/r4_down.npz \
  --weights weights/r4_down --sbk 64 --fp32 --out s8.json
TT_VISIBLE_DEVICES=0 python probes/bench_stack_70b.py --recipe r4_down --layout weights/layout/r4_down.npz \
  --sbk 64 --fp32 --kv 4096 --out s70.json

# End-to-end decode on card 0
TT_VISIBLE_DEVICES=0 python probes/decode_8b_card.py --recipe r4_down --layout weights/layout/r4_down.npz \
  --weights weights/r4_down --tokens 64 --out dec_r4_down.json
TT_VISIBLE_DEVICES=0 python probes/decode_8b_card.py --recipe bfp4 --weights weights/bfp4 --tokens 64 --out dec_bfp4.json

# Fused end-to-end decode on card 0
TT_VISIBLE_DEVICES=0 python probes/decode_8b_card.py --mode fast --recipe r4_down --layout weights/layout/r4_down.npz \
  --weights weights/r4_down --tokens 64 --out fast_r4_down.json
TT_VISIBLE_DEVICES=0 python probes/decode_8b_card.py --mode fast --recipe bfp4 --weights weights/bfp4 --tokens 64 --out fast_bfp4.json
TT_VISIBLE_DEVICES=0 python probes/decode_8b_card.py --mode fast --recipe r5_cal --layout weights/layout/r5_cal.npz \
  --weights weights/r5_cal --tokens 64 --out fast_r5_cal.json

# Config-driven 70B decode and streaming pack
TT_VISIBLE_DEVICES=0 python probes/decode_llama_card.py --synthetic --config llama70b/config.json --recipe r4_down \
  --layout weights/layout/r4_down.npz --tokens 32 --out s70f.json
python probes/pack_70b_stream.py --work shards70 --out weights/p70 --calib-text calib5.txt --calib-windows 8 \
  --layers 2 --save-ref --awq-cols 1024 --down-block 4096
TT_VISIBLE_DEVICES=1 python probes/check_packed.py --packed weights/p70 --out c70.json
python probes/pack_70b_stream.py --recipe r5_cal --work shards70_real --out weights/llama70b_real \
  --calib-text calib5.txt --calib-windows 64 --awq-cols 1024 --down-block 4096

# Real-weight 70B decode, CPU check and on-card scoring
TT_VISIBLE_DEVICES=0 python probes/decode_llama_card.py --packed weights/llama70b_real --recipe r5_cal \
  --tokens 64 --save-logits r70_logits.pt --out r70.json
python probes/check_packed_cpu.py --packed weights/llama70b_real --logits r70_logits.pt --tokens 16 --out r70cpu.json
TT_VISIBLE_DEVICES=0 python probes/decode_llama_card.py --packed weights/llama70b_real --recipe r5_cal \
  --prompts factual,math,code --tokens 200 --stop-at-eos --no-verify \
  --eval-text wiki_test.txt --held-text held5.txt --out r70eval.json

# Card 1 70B decode, r6_70b fit and 2-layer pack tests
TT_VISIBLE_DEVICES=1 python probes/decode_llama_card.py --packed weights/llama70b_real --recipe r5_cal --tokens 64 --out r70c1.json
python probes/pack_70b_stream.py --recipe r6_70b --err-from weights/llama70b_real/packed.json --target-bpw 3.56 \
  --work shards70_real --out weights/llama70b_35bpw --calib-text calib5.txt --plan-out r6plan.npz
TT_VISIBLE_DEVICES=0 python probes/decode_llama_card.py --synthetic --config llama70b/config.json --recipe r6_70b \
  --layout r6plan.npz --tokens 32 --chunk 8 --out s70r6.json
python probes/pack_70b_stream.py --recipe r6_70b --err-from weights/llama70b_real/packed.json --target-bpw 3.56 \
  --work shards70_real --out weights/llama70b_35bpw --calib-text calib5.txt --calib-windows 64 \
  --awq-cols 1024 --down-block 4096 --eval-text wiki_test.txt --held-text held5.txt --compare weights/llama70b_real
python probes/pack_70b_stream.py --repo deepseek-ai/DeepSeek-R1-Distill-Llama-70B --recipe r5_cal --work shards_ds70 \
  --out weights/ds70_smoke --calib-text calib5.txt --calib-windows 8 --layers 2 --check-ref --no-prefetch \
  --awq-cols 1024 --down-block 4096
TT_VISIBLE_DEVICES=1 python probes/check_packed.py --packed weights/ds70_smoke --out ds70.json

# Independent DRAM streaming
TT_VISIBLE_DEVICES=0 python probes/bench_decode_ring.py --packed weights/llama70b_real --out ring.json
TT_VISIBLE_DEVICES=0 python probes/decode_llama_card.py --packed weights/llama70b_real --recipe r5_cal \
  --tokens 64 --chunk 4 --out r70fast.json   # add --ring for the earlier schedule

# Dashboard charts
python probes/plot_charts.py
```

Saved per-layer weights occupy about 14 GB per recipe on disk.
