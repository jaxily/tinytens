# TinyTens Results: Llama-3.1-8B Bake-off on Blackhole P150a

Measured December 28, 2026 on a Blackhole P150a (firmware 19.15.0, tt-kmd 2.11.0). All hardware runs used `TT_VISIBLE_DEVICES=0`. The accelerator runs completed cleanly and both cards reported zero thermal trips.

## Summary

- **Best ~3 bpw recipe: `r3_fold`.** It uses 3.245 bits per weight on a Llama-3.3-70B body, or 30.00 GB with BFP8 embeddings and lm_head. WikiText perplexity fell from 30.94 (`prot12`) to **23.84**, and top-1 agreement with BF16 rose from 59.4% to **65.0%**.
- **The gap to BFP4 is still large.** BFP4 reaches perplexity 10.28 and 87.6% agreement. `r3_fold` is about 2.3× BFP4's perplexity, so it is not yet a replacement for BFP4 quality.
- **Hardware speed holds up.** The exact `r3_fold` layer-16 `gate_proj` runs in **0.0611 ms** on `DRAMStreamingMatmulCompressed`, **2.71× faster** than stock `ttnn` BFP8 on the same matrix. Across all five benchmarked matrices the PCC against the same quantized weights is at least 0.9986.

## How quality was measured

- Model: Llama-3.1-8B-Instruct, all 32 decoder layers.
- Every recipe uses the same evaluation: two 256-token WikiText windows (512 scored tokens) and six short chat prompts (factual, math, code, json, reasoning, science) scored against reference answers.
- Quantized recipes in rounds 2 and 3 calibrate on the same eight 256-token WikiText training windows, separate from the evaluation text.
- Quality runs stream one layer at a time and compute in BF16 on CPU with reconstructed BFP weights. Embeddings, norms and lm_head stayed BF16. The BFP8 head in the 70B projections is a sizing assumption and was not part of the quality measurement.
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
| 3 | **r3_fold** | 3.269 | 3.245 | 31.97 | 30.00 | 23.84 | 1.311 | 0.944 | 65.0% |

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

Compared with BFP4, `prot12` loses most on factual recall, math and reasoning. `prot36_down` does better on factual recall and math but worse on perplexity and JSON. The generations show the failure modes: an invented explanation for Canberra, repeated phrases, a looping code block and slightly malformed JSON. The remaining unprotected MLP channels are still ternary BFP2, which limits how much reallocating the same budget can recover.

## Winning recipe: `r3_fold`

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
- `down_proj` has the highest deviation from its quantized reference (about 10% relative error, PCC 0.9986). The kernel accumulates over K = 14336 with LoFi math and no FP32 destination accumulation. This should be checked in an end-to-end on-device run.
- Low-bit mixes are faster overall but use a smaller share of the 512 GB/s peak. Dropping from 33 MB (`ct_bfp4`) to 18–20 MB saves only about 0.01 ms, which suggests a largely fixed per-tile cost in the kernel at this shape.

## Sample generations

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

| Item | Value |
|---|---:|
| Decoder body parameters | 68,451,041,280 |
| Body bits per weight (`r3_fold`) | 3.245 |
| Body size | 27.77 GB |
| Embeddings + lm_head (2,101,346,304 params, BFP8 at 8.5 bpw) | 2.23 GB |
| **Total weights** | **30.00 GB** |
| Total weights with BF16 head and embeddings | 31.97 GB |

BFP8 KV cache for one sequence (80 layers × 2 × 1,024 values per token):

| Context tokens | KV GB | Weights + KV GB | Left of 32 GB |
|---:|---:|---:|---:|
| 1,024 | 0.18 | 30.18 | 1.82 |
| 2,048 | 0.36 | 30.35 | 1.65 |
| 4,096 | 0.71 | 30.71 | 1.29 |
| 8,192 | 1.43 | 31.42 | 0.58 |

This fits only with a short context. Keeping the embedding table in host memory, since it is a lookup, would free another 1.12 GB. The usable DRAM on the card and runtime workspaces still need to be confirmed with a real 70B load.

## QuietBox 2 300B+ projection

Assumes four P150-class cards and 128 GB of nominal GDDR6. These are uniform-rate weight estimates and do not model a specific architecture or the embedding share.

| Parameters | 2.85 bpw (`gptq`) | 3.245 bpw (`r3_fold`) | 2.5 bpw (all BFP2) | 4.5 bpw (BFP4) |
|---:|---:|---:|---:|---:|
| 300B | 107.0 | 121.7 | 93.8 | 168.8 |
| 320B | 114.1 | 129.8 | 100.0 | 180.0 |
| 350B | 124.8 | 142.0 | 109.4 | 196.9 |

At `r3_fold`'s 3.245 bpw, a 300B model needs about 121.7 GB, leaving roughly 6.3 GB for KV cache and runtime. 300B is therefore the practical ceiling for this recipe. Beyond that, the rate has to drop toward about 2.85 bpw, which fits about 336B parameters in 120 GB.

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
```

Saved per-layer weights occupy about 14 GB per recipe on disk.
