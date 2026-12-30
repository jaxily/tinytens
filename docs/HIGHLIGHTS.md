# TinyTens key highlights

TinyTens runs large language models on Tenstorrent Blackhole P150a cards (32 GB of GDDR6, 512 GB/s) by storing weights in the card's native block-floating-point formats and keeping as much of each decoding step as possible on the card. These are the changes that mattered most, along with a few experiments that did not pay off.

Unless a figure is marked as projected or estimated, it was measured. Ratios are calculated from the recorded measurements. Full tables and methodology are in [RESULTS.md](RESULTS.md) and [QWEN38_BRINGUP.md](QWEN38_BRINGUP.md).

## 1. Moving Qwen3.8-27B's DeltaNet recurrence onto the Tensix FPU

**Problem.** Qwen3.8-27B has 64 layers: 48 Gated DeltaNet layers and 16 gated-attention layers. Each DeltaNet layer keeps a fixed-size FP32 memory of shape `[48, 128, 128]` (48 heads, each a 128×128 matrix; 3 MiB per layer, 144 MiB in total) and updates it for every token. The first resident decoder ran this update, together with the small `in_proj_a` and `in_proj_b` projections, inside a BRISC data-movement kernel. The recurrent step alone took **426.45 ms** of the **561.74 ms** per-op profile, about **76%** of the token. By comparison, all 400 compressed body projections, the output head, argmax and all 129 RMSNorms together took 68.46 ms. The model decoded at only 1.812 tok/s with a trace.

**Trick.** Put the arithmetic where the chip has hardware for it.

- **BRISC and NCRISC** are the small RISC-V cores in each Tensix core. They are built to move data between memory and the core. They have no floating-point hardware, so floating-point math on them runs as slow software floating point.
- **Tensix** also contains the compute engine: a matrix unit and a vector unit that work on 32×32 tiles in parallel.
- The `[48, 128, 128]` state divides exactly into 32×32 tiles, 16 tiles per head, and every step of the update is a matrix-vector product, an outer product, or an elementwise operation on the whole state. All 48 heads are processed in one batched operation.

For each token the decoder now runs:

1. Decay the state: `S = S * decay`.
2. Read what the state currently predicts: `S^T k`, as a batched `ttnn.matmul`.
3. Write the correction as an outer product of `beta * k` and `v - S^T k`, again as a `ttnn.matmul`, and add it to `S`.
4. Read the output: `S^T q`, a third batched `ttnn.matmul`.

The state stays in FP32 tile layout, and the matmuls use HiFi4 with FP32 accumulation. The `a` and `b` projections are combined into one matmul on the same compute engine. Small helper kernels prepare the tiles and apply the final gated RMSNorm. Every buffer keeps a fixed address, so the whole step is still captured in one trace.

**Measured result.** The recurrent update dropped from **426.45 ms to 4.70 ms per token** across all 48 layers, about **90× faster**. Whole-model traced decode went from **1.81 tok/s to 6.07–6.40 tok/s** (`M=1`, 64 tokens), about **3.3–3.5× faster**. The whole model improves less than the recurrence itself because the other operations still take time. Over 64 tokens, traced and eager execution produced identical tokens (64/64).

The 426.45 ms baseline is in [`out/qwen38/analyze_card_decode.json`](../out/qwen38/analyze_card_decode.json), and the end-to-end speeds are in [`out/qwen38/decode_card_fpu_full.json`](../out/qwen38/decode_card_fpu_full.json). The 4.70 ms figure was measured after the change; a separate post-change per-op profile is not stored in those files.

**Commits:** [`fcbf200`](https://github.com/jaxily/tinytens/commit/fcbf200); baseline profiling in [`8138aab`](https://github.com/jaxily/tinytens/commit/8138aab) and [`e4c8b7a`](https://github.com/jaxily/tinytens/commit/e4c8b7a).

## 2. Keeping all of Qwen3.8-27B resident on one card

**Problem.** The first full Qwen3.8-27B run was correct, but it reloaded and decompressed every layer on the host for every token. It ran at **0.0019 tok/s**.

**Trick.** Pre-convert the weights on the host into the exact bank-ordered byte layout the card reads, one layer at a time, and upload them once. The converter takes into account that the card shares each block-float exponent along a different axis than the earlier CPU pack did, and it runs without opening a card. All 64 layers, the output head and the recurrent states remain in card memory, and the card itself picks the next token.

**Measured result.**

- The body uses **5.511 bits per weight** (BFP8/BFP4 tiles): **16.06 GiB** for 400 projections, plus **1.33 GiB** for the BFP8 `lm_head` and on-device argmax.
- Total card memory is **17.65 of 31.71 GiB**. There is **zero per-token weight reloading** from the host. All 64 layers load in **7.1–8.4 s**, with a peak host memory use of 2.68 GiB.
- **40/40** greedy tokens match the CPU reference on the same card-layout weights. The FPU version generates the same 40 tokens as the earlier resident version that was checked against the CPU.
- WikiText perplexity over 128 tokens is **7.238**, versus **7.046** for BF16 (+2.73%) and 7.122 for the packed CPU reference.
- The main source of numerical error is the compressed BFP4/BFP8 matrix multiply: **0.0144 relative error** per projection (PCC 0.99994). The error accumulates gradually across the 400 projections.

**Commits:** [`b5966c9`](https://github.com/jaxily/tinytens/commit/b5966c9), [`e4c8b7a`](https://github.com/jaxily/tinytens/commit/e4c8b7a), [`8138aab`](https://github.com/jaxily/tinytens/commit/8138aab), [`fcbf200`](https://github.com/jaxily/tinytens/commit/fcbf200); host-side conversion in [`1b09c86`](https://github.com/jaxily/tinytens/commit/1b09c86) and [`621a407`](https://github.com/jaxily/tinytens/commit/621a407).

## 3. Fitting a real Llama-3.3-70B on a single P150a with per-tile mixed precision

**Problem.** A uniform BFP4 Llama-3.3-70B needs about 40.7 GB even with a BFP8 head, more than one 32 GB card holds. Naive 3-bit compression destroyed the model: in the 8B bake-off, stock BFP4 attention with stock BFP2 MLPs gave a WikiText perplexity of 118.68.

**Trick.** Use the formats the Tensix cores read directly. Each 32×32 tile is stored as BFP8, BFP4 or BFP2 (8.5, 4.5 or 2.5 bits per weight including shared exponents, where 16 values share one exponent). In the `r5_cal` recipe, attention weights are BFP4. In the MLPs, individual tiles are promoted to BFP4 where that removes the most activation-weighted error, and the rest are BFP2 with minimum-squared-error rounding and GPTQ error feedback.

Scales and channel reorderings are folded into neighboring weights offline, so the card never reorders activations at runtime. Embeddings and the output head use BFP8.

**Measured result.** The real 80-layer Llama-3.3-70B-Instruct fits on one card at **3.30 bits per weight** (30.47 GB), and generates at **15.58 tok/s** with the whole-token `M=1` trace. Its first real run was 12.73 tok/s, and 64/64 checked next tokens matched the CPU. BFP8 embeddings and output head changed perplexity by 0.015 or less in the tests. Earlier unsuccessful experiments included an uncalibrated tile assignment and a 32-wide Hadamard rotation before stock BFP2, both of which were much worse.

**Commits:** [`5a5fe9e`](https://github.com/jaxily/tinytens/commit/5a5fe9e), [`02aab60`](https://github.com/jaxily/tinytens/commit/02aab60), [`6ee3030`](https://github.com/jaxily/tinytens/commit/6ee3030), [`377bf15`](https://github.com/jaxily/tinytens/commit/377bf15), [`af5c537`](https://github.com/jaxily/tinytens/commit/af5c537).

## 4. Calibrating on broader data and spending extra bits on the worst layers

**Problem.** The Round 4 recipe was calibrated on eight adjacent text windows. Its KL divergence from BF16 was 0.188 on those windows, 0.315 on other windows from the same file and 0.742 on the test file: it had overfit the calibration data. On the 70B model, compression error also grew in the later layers while the per-layer bit budget decreased.

**Trick.** `r5_cal` calibrates on 64 windows spread across the WikiText-2 training set and uses different GPTQ damping for different projections (0.3 for most, 1.0 for `down_proj`). Recipes were chosen on held-out text. The alternative `r6_70b` layout keeps `r5_cal` and gives additional BFP4 tiles to layers in proportion to their measured error, with 1.5× extra share for layers 50–70.

**Measured result.** On the 8B model, held-out perplexity fell from **41.05 to 38.00** and held-out KL fell 13% (**0.704 to 0.613**) at the same bit budget. On the real 70B model, `r6_70b` at **3.56 bits per weight** lowered on-card WikiText perplexity from **12.13 to 10.22** and KL against BF16 by 30% (**0.535 to 0.375**). It runs at **13.20 tok/s** and matched the CPU on 64/64 next tokens. Compression still costs quality: streamed CPU WikiText perplexity is 6.73 for BF16. OBS tile scoring and sequential calibration were also tried and did not improve the full model.

**Commits:** [`6ee3030`](https://github.com/jaxily/tinytens/commit/6ee3030), [`df54c05`](https://github.com/jaxily/tinytens/commit/df54c05), [`8572f42`](https://github.com/jaxily/tinytens/commit/8572f42).

## 5. Balancing mixed-size tiles across DRAM banks

**Problem.** Mixed precision makes tiles different sizes. Every DRAM bank shard is padded to the size of the largest bank, and BFP4 tiles had clustered in some banks. In the estimated 70B layout, that padding raised the size from **30.00 GB to 32.28 GB**, which put the model at risk of not fitting.

**Trick.** Reorder whole 32-wide groups of hidden channels consistently across `gate_proj`, `up_proj` and `down_proj`, spreading BFP4 and BFP2 tiles evenly across the eight DRAM banks.

**Measured result.** The estimated padded size returned to **30.00 GB** without changing any weight value. The later real 70B pack matched that 30.47 GB total (including the BFP8 head and embeddings).

**Commits:** [`5a5fe9e`](https://github.com/jaxily/tinytens/commit/5a5fe9e), [`377bf15`](https://github.com/jaxily/tinytens/commit/377bf15).

## 6. Accumulating long matrix products in FP32

**Problem.** The MLP `down_proj` adds up products over 14,336 input values on the 8B model. The stock compressed kernel accumulated in 16-bit registers, and its output differed from the CPU product of the same quantized weights by **10.1%**.

**Trick.** Enable FP32 destination accumulation. Switching to higher math-fidelity settings did not help, because this kernel computes at LoFi regardless.

**Measured result.** `down_proj` relative error fell from **10.1% to 0.57%**, and `gate_proj` from 3.0% to 0.57%, with no increase in latency using 64-tile subblocks (0.0576 ms versus 0.0600 ms for the stock `down_proj`).

**Commits:** [`02aab60`](https://github.com/jaxily/tinytens/commit/02aab60).

## 7. Streaming DRAM independently from every core

**Problem.** Four cores share each DRAM bank. They took turns reading, passing a semaphore around a ring, which left about a fifth of the memory bandwidth unused on mixed-precision MLPs. Separately, one root core gathered the attention output with 512 small reads.

**Trick.** Let each core stream its weights independently. Gather the attention output with all 32 cores in parallel. Pass each core's bank placement as a runtime argument, so each geometry compiles once instead of once per core.

**Measured result.** Real Llama-3.3-70B body matrix multiplies went from **419 to 497 GB/s** out of 512 GB/s (67.43 to 56.76 ms). The attention gather fell from about 26 µs to under 1 µs per layer. End-to-end decode rose from **12.73 to 14.76 tok/s**, and the 8B model from **87.9 to 93.3 tok/s**. All 256 tokens and every logit of the 70B run were bit-identical, with no weight repacking.

**Commits:** [`cbda140`](https://github.com/jaxily/tinytens/commit/cbda140).

## 8. Capturing the whole token in one device trace

**Problem.** Even with fast kernels, handing each new token back to the host costs time: the host had to look up the embedding, send the next inputs and read back results for every token.

**Trick.** First, move the non-matrix operations onto the card and fuse the residual add and RMSNorm, removing separate layout-conversion launches. Then store the embedding and rotary-position tables on the card as well. One captured trace now loads the input embedding, runs all 80 layers and the output head, chooses the next token with a 32-core on-card argmax, and updates the position. The host queues all of the traces and reads the generated tokens at the end. Argmax is a good use of BRISC because it mostly compares values and moves a small result, unlike the large floating-point DeltaNet update.

**Measured result.**

- On the 8B model, moving from host-side non-matrix operations to a fully on-card trace raised speed from **20.2 to 70.2 tok/s**, and fusion raised it further to **86.9 tok/s**.
- On the 70B model, the whole-token trace raised single-token decode from **14.76 to 15.58 tok/s** (67.77 to **64.18 ms**), with **256/256** bit-identical tokens. Keeping the embedding table on the card raised memory use to **29.67 GiB**. The traced timing includes the first token after the prompt; the baseline times only the following tokens.

**Commits:** [`84081f6`](https://github.com/jaxily/tinytens/commit/84081f6), [`a4216a0`](https://github.com/jaxily/tinytens/commit/a4216a0), [`af5c537`](https://github.com/jaxily/tinytens/commit/af5c537).

## 9. Speculative decoding with a 70B model and an 8B draft on one card

**Problem.** Every single token requires reading all of the 70B weights. At nearly full memory bandwidth, single-token decoding hits a ceiling near **15.5 tok/s**.

**Trick.** Blackhole's matrix kernel can process 1, 2 or 4 input rows using the same weight read. Both the 70B model and a compressed Llama-3.1-8B fit on the same card by sharing scratch memory. The 8B draft proposes three tokens, and the 70B model checks four positions in one `M=4` pass, correcting the first wrong token. The matmul time was essentially unchanged between one row and four (for example, `gate+up` 453.7 versus 451.0 µs), and the packed weights did not need to change.

Two follow-up changes removed transfer overhead. Contiguous transfers between kernel buffers and on-card argmax reduced the verify trace from 105.11 to 102.76 ms. Then, after profiling showed RMSNorm taking about a quarter of the verify trace, hardware network-on-chip DMA was used to scatter normalized rows, and broadcasts were split across both networks on the chip.

**Measured result.** The four-prompt suite went **14.76 → 20.80 → 21.65 → 24.97 tok/s** (1.69×). It reached **29.90 tok/s** on JSON and **22.51 tok/s** on WikiText. Acceptance was 70.9%, producing 3.08 tokens per verify step. All **256/256** tokens across the four prompts are bit-identical to single-token 70B decoding. The verify trace is **87.26 ms**, and both models occupy **31.02 of 31.71 GiB**.

**Discarded: adaptive draft length.** A separate experiment varied the number of draft tokens. In that run, fixed three-token drafting measured 25.21 tok/s; adaptive policies measured 25.22, 25.18 and 22.85 tok/s, and a fixed two-token draft measured 22.17 tok/s. Because adapting gave no meaningful gain, the decoder keeps a fixed three-token draft. These numbers come from that separate comparison and are not directly interchangeable with the 24.97 tok/s run above; see [`decode-benchmarks/spec70_adaptive_summary.json`](decode-benchmarks/spec70_adaptive_summary.json).

**Commits:** [`9f4e197`](https://github.com/jaxily/tinytens/commit/9f4e197), [`af5c537`](https://github.com/jaxily/tinytens/commit/af5c537), [`299aade`](https://github.com/jaxily/tinytens/commit/299aade), [`7272c3c`](https://github.com/jaxily/tinytens/commit/7272c3c).

## 10. Packing and loading 70B models with limited host memory

**Problem.** The host has about 30 GiB of RAM, while the original 70B checkpoint is well over 100 GB.

**Trick.** Download the checkpoint one shard at a time, quantize and pack one layer, and delete shards that no remaining layer needs. The next shard downloads in the background, and an interrupted pack resumes from the last finished layer. The output is already in the card's fused, bank-ordered layout, so loading the card does not repack the model. When loading, the output head is handled one DRAM bank at a time. The CPU verification of the full model also unpacks one layer at a time.

**Measured result.**

- Llama-3.3-70B: all 80 layers packed in **98 minutes** with **12.2 GiB** peak host memory. Of 136.5 GB of downloaded shards, at most 9.97 GB were on disk at once, and none remained afterward.
- The CPU check of all 80 layers used **4.4 GiB** peak host memory.
- Packing and unpacking the output head one bank at a time reduced peak host memory during 70B decoding from **5.8 to 3.4 GiB**.

**Commits:** [`af95287`](https://github.com/jaxily/tinytens/commit/af95287), [`377bf15`](https://github.com/jaxily/tinytens/commit/377bf15), [`cbda140`](https://github.com/jaxily/tinytens/commit/cbda140).

## 11. Reusing the same decoder for DeepSeek-R1-Distill-70B

**Problem.** A new model needs to be checked from packing through generation. DeepSeek-R1-Distill-Llama-70B has the same architecture as Llama-3.3-70B, but its tokenizer was rebuilt by Transformers 5.16 in a way that dropped spaces.

**Trick.** Reuse the configuration-driven packer and decoder, fall back to the model's own `tokenizer.json`, and prompt the model with its own chat template.

**Measured result.** At 3.30 bits per weight, DeepSeek-R1-Distill-Llama-70B runs at **15.58 tok/s** on one card. It matched the CPU reference on **64/64** next tokens. WikiText perplexity is **16.66**. This uses DeepSeek's tokenizer, so it is not directly comparable with Llama perplexity.

**Commits:** [`df54c05`](https://github.com/jaxily/tinytens/commit/df54c05), [`ca676eb`](https://github.com/jaxily/tinytens/commit/ca676eb).

## 12. Running independent models on two cards with unequal PCIe links

**Problem.** The two P150a cards are not wired equally: card 0 uses PCIe Gen5 x16 and card 1 uses PCIe Gen4 x1. A narrow link would be a serious bottleneck if weights or large intermediate results crossed it on every token.

**Trick.** Upload each model once and give each card its own complete model and its own job. Card 1 still needs the slow link to load weights, but after that it decodes from its own memory.

**Measured result.** With the same earlier kernel, Llama-3.3-70B ran at **12.71 tok/s** on card 1 and **12.73 tok/s** on card 0, with every generated token identical. Overnight, card 0 evaluated DeepSeek while card 1 evaluated Llama-3.3-70B, at the same time.

**Projected only.** The [two-card plan](BIG_MODEL_PLAN.md) proposes splitting one larger model, such as a 128B dense model, across both cards and sending only a small hidden state (about 24 KiB) between them per token. That split has not been run, and its size and speed figures are estimates.

**Commits:** [`df54c05`](https://github.com/jaxily/tinytens/commit/df54c05), [`1aa5e4a`](https://github.com/jaxily/tinytens/commit/1aa5e4a), [`bdcedc6`](https://github.com/jaxily/tinytens/commit/bdcedc6).

## 13. Resumable overnight benchmark evaluation

**Problem.** A standard benchmark suite takes many hours, and an interruption should not lose completed work. The two cards also needed to finish within a fixed overnight window.

**Trick.** Save every answer immediately and skip saved answers on restart. Use fixed-seed samples, interleave MMLU-Pro categories so a shortened set stays balanced, and shorten the remaining subsets when throughput requires it. Truncated answers still count in the score.

**Measured result.** Llama-3.3-70B `r5_cal` at 3.30 bits per weight on card 1:

| Benchmark | Questions | Local 3.30 bpw | Meta's published BF16 |
| --- | ---: | ---: | ---: |
| HumanEval | 164 | **77.4%** | 88.4% |
| IFEval (strict prompt) | 205 | **84.4%** | 92.1% |
| GSM8K | 248 | **90.7%** | Not listed |
| MMLU-Pro | 255 | **58.0%** | 68.9% |
| MATH-500 | 173 | **59.0%** | 77.0% |

Only HumanEval used the full set. The prompts, subsets and grading differ from Meta's, so the comparison is indicative rather than a controlled measure of compression loss. Details: [benchmark results](../benchmarks/iq/RESULTS.md).

**Commits:** [`c74c7fd`](https://github.com/jaxily/tinytens/commit/c74c7fd), [`1e8ac8d`](https://github.com/jaxily/tinytens/commit/1e8ac8d), [`721ddaa`](https://github.com/jaxily/tinytens/commit/721ddaa), [`f849d49`](https://github.com/jaxily/tinytens/commit/f849d49), [`146a4a0`](https://github.com/jaxily/tinytens/commit/146a4a0), [`5033d39`](https://github.com/jaxily/tinytens/commit/5033d39).

## 14. Using a local code graph to find the relevant code

**Problem.** Reading or pasting whole source files to answer a question about the codebase uses a large amount of context.

**Trick.** Build a local Graphify graph of the repository, query it for callers, paths and definitions, and then read only the relevant lines.

**Measured result.** On three recorded queries, the Graphify output was **133 to 812 tokens**, compared with **7,252 to 34,998 tokens** for the corresponding raw files, a reduction of **35× to 136×**. This measures context size, not coding accuracy. In a separate five-task pilot without Graphify or tools, both compressed 70B Llama variants fully passed 2 of 5 tasks and GPT-6.2 Sol Medium passed 5 of 5 ([bakeoff](LOCAL_VS_CLOUD_BAKEOFF.md)).

**Commits:** [`1aa5e4a`](https://github.com/jaxily/tinytens/commit/1aa5e4a); details in [GRAPHIFY_LOCAL.md](GRAPHIFY_LOCAL.md).

## 15. Related upstream contributions to Tenstorrent

These pull requests to Tenstorrent's upstream projects fix model-name mapping and add ways to monitor cards without opening the device. Status as of December 30, 2026:

| Pull request | Change | Status |
| --- | --- | --- |
| [tenstorrent/tt-metal#67991](https://github.com/tenstorrent/tt-metal/pull/67991) | Map Hugging Face `Meta-Llama-*` model names to the existing `Llama-*` device configurations | Open |
| [tenstorrent/tt-kmd#339](https://github.com/tenstorrent/tt-kmd/pull/339) | Honor `power_policy=0` when opening a device | Closed without merging |
| [tenstorrent/tt-smi#294](https://github.com/tenstorrent/tt-smi/pull/294) | `--sysfs` telemetry without opening the device or allocating a DMA buffer | Open |
| [tenstorrent/tt-smi#295](https://github.com/tenstorrent/tt-smi/pull/295) | `--query`, `--format` and `--watch` using sysfs | Open |
| [tenstorrent/tt-smi#296](https://github.com/tenstorrent/tt-smi/pull/296) | Read-only `--processes`, `--health` and `--topology` views | Open |
| [tenstorrent/tt-smi#297](https://github.com/tenstorrent/tt-smi/pull/297) | Prometheus `--exporter` using sysfs | Open |

## 16. Keeping Qwen3.8-27B decode fast at long context with flash-decode attention

**Problem.** After the DeltaNet recurrence moved onto the FPU, the 16 gated-attention layers became the bottleneck as soon as the context grew. Each of those layers ran attention as a scalar loop on one BRISC core per query head (`qwen38_attn_q.cpp`): for every cached position it read a 512-byte DRAM page and did the dot product, softmax and weighted sum in software floating point. The cost grew linearly with context. Traced decode fell from **6.63 tok/s at 16 tokens** to **1.24 tok/s at 512** and **0.68 tok/s at 1,024**, and a GPQA answer of about 1,000 tokens took about 1,047 s (about 1.0 tok/s).

**Trick.** Keep the KV cache in 32×32 tile layout and let the Tensix compute engine do the attention.

- `qwen38_attn_kv_tile.cpp` runs on 4 cores, one per KV head. It applies the K RMSNorm and the 64-dimension partial RoPE, then writes the new K and V straight into tile-layout DRAM caches `[4, 1, max_len, 256]` at the position stored on the device, so the write can live inside a trace.
- `qwen38_attn_q_pack.cpp` runs on the same 4 cores. Core *b* normalizes and rotates query heads 6b..6b+5 and packs them, with their output gates, into `[1, 4, 32, 256]` tiles.
- `ttnn.transformer.scaled_dot_product_attention_decode` (flash decode) computes causal attention over the cache, using the current position from a device tensor. The op is written for multi-query attention, and with 24 query heads padded to 32 it grouped 8 query heads per KV head instead of 6. Treating the 4 KV heads as a batch of 4 multi-query problems, each with 6 valid query rows out of 32, gives the right grouping.
- The default flash-decode program needed more than the 1.5 MiB of L1 for circular buffers once the cache reached 1,024 positions. `SDPAProgramConfig` with `k_chunk_size=32` fixes that.
- The output gate (sigmoid times attention output) is done with `ttnn.sigmoid` and `ttnn.multiply` on the FPU. Doing the sigmoid in the BRISC kernel cost about 12.4 ms per layer. `qwen38_attn_gate_out.cpp` only converts the gated tiles back to row-major order.

All buffers keep fixed addresses, so the whole token is still one trace. The old path is still available with `fpu_attn=False`.

**Measured result (Card 0, traced, 32-token windows, `max_len` 8,192).**

| Context at window start | Flash decode tok/s | ms/token | Old BRISC attention tok/s | ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 9.304 | 107.48 | 6.633 | 150.76 |
| 128 | 9.323 | 107.26 | 3.351 | 298.46 |
| 256 | 9.304 | 107.49 | 2.140 | 467.35 |
| 512 | 9.296 | 107.57 | 1.241 | 805.57 |
| 1024 | 9.281 | 107.74 | 0.675 | 1481.87 |
| 2048 | 9.271 | 107.87 | — | — |
| 3072 | 9.253 | 108.08 | — | — |
| 4096 | 9.240 | 108.22 | — | — |
| 6144 | 9.212 | 108.56 | — | — |
| 8000 | 9.191 | 108.80 | — | — |

Flash-decode attention is nearly flat: **9.30 tok/s at 16 tokens and 9.19 tok/s at 8,000**, a drop of about 1.2% over the whole 8K range. At 1,024 tokens it is **13.7×** faster than the old attention (9.28 vs 0.675 tok/s), and at short context it is 1.40× faster (9.30 vs 6.63 tok/s). The tile caches add about 0.5 GiB, for **18.62 GiB** of card memory in total.

Correctness: the 4-layer check gives a relative error of 0.0129 mean and 0.0193 max (`out/qwen38/check_4layers_fpuattn.json`), the same as the previous FPU DeltaNet path (0.0132). The 40-token greedy continuation is unchanged, and eager and traced execution produce identical results. WikiText perplexity over 128 tokens is **7.263** (`out/qwen38/decode_card_fpuattn_full.json`), versus 7.238 for the previous path and 7.122 for the packed CPU reference. Short-context traced speed over 64 tokens is 9.276 tok/s.

**What transfers to Qwen3.8-Flash-Next.**

- **Attention over a growing cache belongs on the compute engine.** Any attention layer that walks the KV cache with scalar RISC-V loops will slow down linearly with context. Storing K and V in tile layout and calling flash decode removes that slope. This matters more for Flash-Next if it serves long prompts, and for reasoning runs, where answers run to thousands of tokens.
- **Map grouped-query attention onto flash decode explicitly.** Flash decode assumes multi-query grouping based on the padded head count. Laying the KV heads out as a batch, with each KV head's query heads in rows of a 32-row tile, keeps the grouping correct for any number of query heads per KV head. Check the head mapping numerically rather than trusting the shapes.
- **Plan L1 for the longest context.** The default flash-decode circular buffers overflowed L1 at 1,024 positions. Set the K chunk size in the program config for the maximum context the model will use.
- **Keep the cache position on the device.** A host-side index is baked into a trace. Writing new K/V with a small kernel that reads the device position, and passing the position to flash decode as a tensor, keeps one trace valid for every position.
- **Watch the small helper kernels.** After attention moved to the FPU, a BRISC sigmoid on the output gate was the largest remaining attention cost (about 12.4 ms per layer). Elementwise math such as gates, activations and norms should run on the FPU or be fused, not on BRISC.
- **The DeltaNet lesson carries over too.** If Flash-Next uses Gated DeltaNet layers, the FPU recurrence from section 1 applies unchanged: a fixed-size state means its cost does not grow with context.
- **Not yet shown:** these numbers are for one card and one sequence at `M=1`. Flash-Next is a mixture-of-experts model, and its expert routing and memory layout are separate problems.

Measurements: [`out/qwen38/decode_ctx_scaling.json`](../out/qwen38/decode_ctx_scaling.json), benchmark [`models/qwen38/bench_ctx_scaling.py`](../models/qwen38/bench_ctx_scaling.py).

## Summary of measured speedups

| Change | Before | After | Speedup | Commits |
| --- | ---: | ---: | ---: | --- |
| Qwen3.8-27B DeltaNet recurrence, BRISC → Tensix FPU (48 layers) | 426.45 ms/token | 4.70 ms/token | **90.7×** | [`fcbf200`](https://github.com/jaxily/tinytens/commit/fcbf200) |
| Qwen3.8-27B full traced decode, same change | 1.81 tok/s | 6.07–6.40 tok/s | **3.35–3.53×** | [`fcbf200`](https://github.com/jaxily/tinytens/commit/fcbf200) |
| Qwen3.8-27B attention at 1,024 tokens, scalar BRISC → tile-cache flash decode | 0.675 tok/s | 9.281 tok/s | **13.7×** | [`78f8e50`](https://github.com/jaxily/tinytens/commit/78f8e50) |
| Qwen3.8-27B host-reloading bring-up → final resident FPU decoder | 0.0019 tok/s | 6.07–6.40 tok/s | **about 3,200–3,400×** | [`63e2b26`](https://github.com/jaxily/tinytens/commit/63e2b26), [`b5966c9`](https://github.com/jaxily/tinytens/commit/b5966c9), [`fcbf200`](https://github.com/jaxily/tinytens/commit/fcbf200) |
| 8B: host non-matrix ops → single on-card trace | 20.2 tok/s | 70.2 tok/s | **3.48×** | [`84081f6`](https://github.com/jaxily/tinytens/commit/84081f6) |
| 8B: fused residual add, RMSNorm and layouts | 70.2 tok/s | 86.9 tok/s | **1.24×** | [`a4216a0`](https://github.com/jaxily/tinytens/commit/a4216a0) |
| 8B stack: default BFP8 matmul → compressed streaming matmuls (matrix multiplies only) | 27.10 ms | 6.99 ms | **3.88×** | [`02aab60`](https://github.com/jaxily/tinytens/commit/02aab60) |
| 70B body matmuls: independent DRAM streaming | 67.43 ms | 56.76 ms | **1.19×** | [`cbda140`](https://github.com/jaxily/tinytens/commit/cbda140) |
| 70B full decode: independent DRAM streaming | 12.73 tok/s | 14.76 tok/s | **1.16×** | [`cbda140`](https://github.com/jaxily/tinytens/commit/cbda140) |
| 70B full decode: whole-token trace | 14.76 tok/s | 15.58 tok/s | **1.06×** | [`af5c537`](https://github.com/jaxily/tinytens/commit/af5c537) |
| 70B: speculative decoding, initial | 14.76 tok/s | 20.80 tok/s | **1.41×** | [`9f4e197`](https://github.com/jaxily/tinytens/commit/9f4e197) |
| 70B: speculative decoding, on-card argmax | 20.80 tok/s | 21.65 tok/s | **1.04×** | [`af5c537`](https://github.com/jaxily/tinytens/commit/af5c537) |
| 70B: speculative decoding, DMA RMSNorm | 21.65 tok/s | 24.97 tok/s | **1.15×** | [`299aade`](https://github.com/jaxily/tinytens/commit/299aade) |
| 70B `M=4` verify trace, initial → optimized | 105.11 ms | 87.26 ms | **1.20×** | [`af5c537`](https://github.com/jaxily/tinytens/commit/af5c537), [`299aade`](https://github.com/jaxily/tinytens/commit/299aade) |
| 70B overall: first real run → optimized speculative decoding | 12.73 tok/s | 24.97 tok/s | **1.96×** | [`377bf15`](https://github.com/jaxily/tinytens/commit/377bf15), [`299aade`](https://github.com/jaxily/tinytens/commit/299aade) |

Every row above is measured. The 8B matrix-multiply row previously projected 143 tok/s for that model; the measured full 8B decoder reaches **93.3 tok/s**. Likewise, the 27.5 tok/s bandwidth ceiling estimated for Qwen3.8-27B is not a measured speed.
