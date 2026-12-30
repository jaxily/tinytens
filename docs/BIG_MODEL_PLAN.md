# Biggest model on two Blackhole P150a cards

_December 29, 2026. Research only: nothing was run on the accelerators. Goal: beat GPT-6.2 Sol Medium with local Graphify retrieval plus the biggest capable open-weight model the two cards can hold._

## Bottom line

- **Primary pick: Mistral Medium 3.5 128B** (`mistralai/Mistral-Medium-3.5-128B`). It is the largest dense, Llama-style decoder released in 2026 that fits across both cards at the current 3.30 bpw recipe: about 50 GiB packed, leaving room for an 8k+ KV cache. It reuses the existing TinyTens kernels with shape and RoPE changes only.
- **Backup pick: Ripple-65B Preview** (`ricursiveAI/Ripple-65B-Preview`, Apache-2.0). It is dense and about the size of Llama-3.3-70B, so it fits on **one** card at 3.56 bpw, and its published reasoning and coding scores are far above Llama-3.3-70B. It needs sliding-window attention, gated attention and a few other architecture changes.
- **Strong alternative for smarts per token: Qwen3.8-27B** (Apache-2.0). Dense 27B, fits on one card even at BFP8, and posts GPQA Diamond 89.2 and LiveCodeBench v6 90.3. Its hybrid Gated DeltaNet layers are new engineering.
- **Best speed upside later: Qwen3.5-122B-A10B** (Apache-2.0). Same memory as Mistral 128B but only about 10B active parameters, so it could decode several times faster once MoE routing and Gated DeltaNet kernels exist.

None of these published scores reaches GPT-6.2 Sol, whose system card lists GPQA Diamond 96.0. The realistic path to beating it on Jake's target tasks is a stronger local model than Llama-3.3-70B, plus Graphify giving it focused repository context, measured on the bakeoff tasks rather than assumed.

## Hardware budget

| Item | Value |
| --- | --- |
| Cards | 2× P150a, 31.58 GiB usable each, 63.16 GiB total, about 512 GB/s each |
| Reference | Real Llama-3.3-70B `r5_cal` 3.30 bpw: 27.72 GiB on one card, 14.76 tok/s mean |
| Budget for a two-card model | About 58 GiB of weights, leaving about 5 GiB for KV cache, activations and runtime buffers |
| Layer-split speed | Decode is sequential through the layers, so tok/s ≈ 512 GB/s ÷ bytes read per token across both cards. Two cards double capacity, not single-stream speed. Card 1's Gen4 x1 link only carries the hidden state per token. |
| Host | 30 GiB RAM, 146 GiB free on NVMe at 20:30 PT |

Packed-size estimates scale the measured 70B footprint: parameters × bpw ÷ 8, times 1.023 for packing overhead (27.72 GiB measured vs 27.10 GiB raw). Dense tok/s estimates scale 14.76 tok/s by 27.72 GiB ÷ packed GiB.

## Candidates

Sizes are Hugging Face safetensors totals. "Gated" is the HF gated flag. Benchmarks are the publishers' own model-card numbers unless noted; harnesses differ, so compare loosely.

| Rank | Model (HF repo) | Total / active | Architecture | License, gated | Published scores | Packed GiB @3.56 / 3.30 / 3.00 / 2.50 bpw | Est. tok/s @3.30 | TinyTens effort |
| ---: | --- | --- | --- | --- | --- | --- | ---: | --- |
| 1 | **Mistral Medium 3.5 128B** (`mistralai/Mistral-Medium-3.5-128B`, Apr 2026) | 127.7B dense | 88 layers, hidden 12288, GQA 96Q/8KV, head 128, YaRN RoPE, SiLU MLP, 256k context, vision tower (skippable) | Modified MIT (revenue exception), not gated | SWE-bench Verified 77.6, τ³-Telecom 91.4 (Mistral). Vals AI: SWE-bench 66.4, MMLU-Pro 75.3, GPQA Diamond 34.85 (likely run without reasoning; treat as unreliable) | 54.1 / 50.2 / 45.6 / 38.0 | ~8 | Low–medium: dense Llama-like; add YaRN scaling, FP8 dequant in the packer, 2-card layer split |
| 2 | **Ripple-65B Preview** (`ricursiveAI/Ripple-65B-Preview`, Nov 2026) | 64.8B dense | 80 layers, hidden 5120, 80Q/8KV, 4 sliding-window (1024) : 1 full attention, gated attention, global NoPE, value residuals, FFN clipping, embedding scale | Apache-2.0, not gated | MMLU-Pro 84.2, GPQA Diamond 85.2, AIME 2025 98.3, SWE-bench Verified 76.5, Terminal-Bench 2.1 80.5 | 27.5 / 25.5 / 23.1 / 19.3 | ~16 on one card | Medium: new attention features; custom modeling code |
| 3 | **Qwen3.5-122B-A10B** (`Qwen/Qwen3.5-122B-A10B`, Feb 2026) | 125.1B / ~10B | 48 layers, hybrid 3 Gated DeltaNet : 1 full attention, 256 experts, 8 routed + shared | Apache-2.0, not gated | MMLU-Pro 86.7, GPQA Diamond 86.6, LiveCodeBench v6 78.9, SWE-bench Verified 72.0 | 53.0 / 49.1 / 44.7 / 37.2 | MoE: reads ~3.9 GiB/token, bandwidth ceiling ~100; realistic lower | High: MoE routing + expert gather, linear attention |
| 4 | **Qwen3.8-27B** (`Qwen/Qwen3.8-27B`, Aug 2026) | 27.8B dense | 64 layers, hybrid 3 Gated DeltaNet : 1 gated attention, MTP | Apache-2.0, not gated | GPQA Diamond 89.2, LiveCodeBench v6 90.3, SWE-bench Pro 61.7, Terminal-Bench 2.1 73.0 | 11.8 / 10.9 / 9.9 / 8.3 (fits BFP8 on one card) | ~37 at 3.3; BFP8 possible | Medium–high: Gated DeltaNet kernels |
| 5 | Mistral Small 4 119B (`mistralai/Mistral-Small-4-119B-2603`) | 119.4B MoE / active not stated | 36 layers, MLA (kv_lora_rank 256), 128 experts, 4 per token + 1 shared | Apache-2.0, not gated | Card says it matches or beats gpt-oss-120b on its three comparison benchmarks; no table in text | 50.6 / 46.9 / 42.6 / 35.5 | MoE, fast | High: MLA + MoE |
| 6 | Laguna S 2.1 (`poolside/Laguna-S-2.1`) | 117.6B / 8B | 48 layers, MoE 256 experts, 10 per token, sliding + full attention | OpenMDW-1.1, not gated | Coding/agent focus; no standard table checked | 49.8 / 46.2 / 42.0 / 38.5 | MoE, fast | High |
| 7 | gpt-oss-120b (`openai/gpt-oss-120b`) | 116.8B / 5.1B | 36 layers, MoE 128 experts, 4 per token, sliding window 128 + full, attention sinks | Apache-2.0, not gated | GPQA Diamond 80.1–80.8, MMLU-Pro 80.8 | 49.5 / 45.9 / 41.7 / 34.8 (native MXFP4 checkpoint is 65 GB) | MoE, fast | High |
| 8 | Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, Dec 2026) | 56.8B stored (35B + 20B n-gram + 2B MTP) / 3B | Hybrid Gated DeltaNet + sparse attention, 256 experts | Apache-2.0, not gated | Benchmark table is image-only on the card | 24.1 / 22.3 / 20.3 / 16.9 | MoE, fast | High |
| 9 | Gemma 4 31B (`google/gemma-4-31B-it`) | 31.3B dense | 60 layers, sliding + full attention | Apache-2.0, not gated | MMLU-Pro 85.2, GPQA Diamond 84.3, AIME 2026 89.2, LiveCodeBench v6 80.0 | 13.3 / 12.3 / 11.2 / 9.3 | ~33 | Medium |
| ref | Llama-3.3-70B-Instruct (running today) | 70.6B dense | 80 layers | Llama 3.3, gated (manual) | GPQA Diamond 50.5, MATH 77.0, HumanEval 88.4, IFEval 92.1 (Meta); MMLU-Pro 68.9 | 29.9 / 27.7 / 25.2 / 21.0 | 14.76 measured | Done |

Too big for two cards at 3.0–3.6 bpw:

| Model | Stored params | Download | Packed @3.30 | Packed @2.75 | Packed @2.50 | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-Flash-Next | 180.0B (125B MoE + 51B n-gram embeddings + 4B MTP) | 360 GB BF16 | 70.7 GiB | 58.9 GiB | 53.6 GiB | Fits only at about 2.5–2.75 bpw. N-gram tables are looked up, not fully read, and could stay at higher precision or in host RAM. |
| DeepSeek-V4-Flash | ~290B (FP4/FP8 checkpoint) | 160 GB | ~114 GiB | ~95 GiB | ~86 GiB | Does not fit even at 2.5 bpw |
| GLM-5.3-Flash | ~321B | 328 GB | ~126 GiB | | | Does not fit |
| DeepSeek-V4.1-Flash-1214 | larger still | 510 GB | | | | Does not fit |

**Quality hit below 3.0 bpw.** TinyTens has no 70B measurement below 3.30 bpw yet. On 8B, plain BFP4 scores WikiText perplexity 10.28, while the ~3.3 bpw `r5_cal` recipe scores 17.53, and the 8B notes say reallocating the same budget cannot recover much while unprotected MLP channels stay ternary BFP2. Pushing a 180B model to 2.5 bpw would likely give back much of its advantage over a 128B model at 3.3 bpw. Prefer the 128B dense model at 3.3–3.56 bpw.

## Why these picks

**Primary: Mistral Medium 3.5 128B.**
- It is the biggest dense model from a major lab that fits: about 50 GiB at 3.30 bpw across 63 GiB, or 54 GiB at 3.56 bpw. At 3.56 bpw plus 8k KV (about 1.4 GiB at BFP8) it still fits, with about 7 GiB spare.
- Dense GQA with RMSNorm, RoPE and a SiLU MLP is the architecture TinyTens already runs. The new pieces are YaRN RoPE scaling (original length 4096, factor 64), wider shapes (hidden 12288, MLP 28672), 88 layers and a Tekken tokenizer.
- Expected speed is about 8 tok/s, roughly half of today's 70B, because every token reads about 50 GiB.
- Risk: Mistral published few standard reasoning numbers, and the Vals GPQA figure looks anomalous. Before committing days of kernel work, check its quality cheaply: dequantize a few layers on CPU, or run it in a CPU/GPU reference if available, on the bakeoff prompts.

**Backup: Ripple-65B Preview.**
- Published scores are well above Llama-3.3-70B (GPQA Diamond 85.2 vs 50.5) and it is Apache-2.0.
- About 25.5 GiB at 3.30 bpw, so it fits on one card, and the second card can run a second copy, a draft model, or the Graphify-side work.
- It needs sliding-window attention masks, gated attention, NoPE on global layers, value residuals, FFN clipping and an embedding scale. That is real work but no MoE.

**If speed matters more than size:** Qwen3.8-27B or Gemma 4 31B on one card, at higher precision, with speculative decoding.

## Pack and split plan for Mistral Medium 3.5 128B

1. **Download.** Use the HF-format shards only (`model-0000*-of-00003.safetensors`, 133.6 GB total). Do not also download the duplicate `consolidated-*` files (another 133.6 GB). The repo stores the decoder in FP8 E4M3 with `weight_scale_inv` tensors; embeddings and `lm_head` are unquantized.
2. **Disk.** The three shards are 49.8, 49.8 and 34.0 GB, and layers 29 and 65 are split across shard boundaries, so a shard-at-a-time packer would need two shards (about 100 GB) plus the growing output (about 50 GiB). That is more than the 146 GiB free. Instead, read one layer at a time with HTTP range requests against the safetensors header offsets (about 1.4 GB of FP8 weights per layer), or download one shard at a time and extract its complete layers before deleting it. Peak extra disk is then about 50 GB for the shard plus about 54 GiB for the packed output, about 105 GB, which fits. Do this only after the DeepSeek-R1-Distill-Llama-70B pack finishes and its shards are cleared.
3. **Packer changes.** Dequantize FP8 with `weight_scale_inv` to BF16 per tensor, skip `vision_tower` and `multi_modal_projector`, and map names (`model.language_model.layers.N.self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`). Reuse `r5_cal` per-tile mixed BFP8/BFP4/BFP2 at 3.30 bpw, with BFP8 embeddings and `lm_head`. Write each layer to its target card's directory.
4. **Split.** 88 layers, even split by weight bytes:
   - Card 0: embeddings + layers 0–43.
   - Card 1: layers 44–87 + final norm + `lm_head`.
   - Per token, card 0 sends the hidden state (12288 BF16 values, about 24 KiB) to card 1, and card 1 returns logits or the sampled token. At about 8 tok/s this is negligible even on Gen4 x1.
   - KV cache stays on the card that owns the layer: about 0.7 GiB per card at 8k BFP8.
5. **Runtime changes.** YaRN RoPE tables, hidden size 12288 (multiple of the 32-wide tile, so tile geometry holds), GQA 96/8, Tekken tokenizer and Mistral chat template with `reasoning_effort`.
6. **Time estimate.**
   - Download 133.6 GB: depends on bandwidth; the DeepSeek download is the reference.
   - Packing: the 70B took 98 minutes for 80 layers. 128B has about 1.8× the parameters, so about 3 hours of packing, plus calibration.
   - Engineering: FP8 dequant and name mapping about half a day; YaRN and shapes about a day; two-card layer split and hidden-state handoff 1–2 days; validation against a CPU reference per layer.
   - Total: roughly 3–5 working days after the current overnight runs, assuming no kernel rewrite is needed.

## What transfers to QuietBox 2

_Added December 30, 2026. The sections above are the December 29 research snapshot. Qwen3.8-Flash-Next is now the target model for QuietBox 2._

**Target model: Qwen3.8-Flash-Next**, a 125B mixture-of-experts model with 6B active parameters. The plan is to run it at about **3.5 bits per weight on our two P150a cards**, as a rehearsal, and at **higher precision on QuietBox 2**.

The QuietBox 2 hardware specifications have not been verified. Check its actual memory, chip count and interconnects before choosing the final precision or splitting plan.

One open question for the two-card rehearsal: the December 29 estimate above counts Flash-Next's n-gram embeddings and MTP weights as well, and concluded that the whole checkpoint fits on two cards only at a lower bit rate. Before the two-card run, recompute the memory budget, including where the n-gram tables will live.

| Technique | Current status | How it carries over |
| --- | --- | --- |
| BFP4/BFP8 packing and the squeezing pipeline | In use for Llama, DeepSeek and Qwen3.8-27B | Reuse the streaming pipeline that packs and calibrates weights with limited host memory. On QuietBox 2, use the same pipeline at higher precision to preserve more quality. |
| FPU Gated DeltaNet | Qwen3.8-27B: 426 ms down to 4.7 ms ([fcbf200](https://github.com/jaxily/tinytens/commit/fcbf200)) | Reuse on Flash-Next's DeltaNet layers. The fixed-size state keeps long context cheap. |
| FPU flash-decode attention | Qwen3.8-27B: 9.19–9.30 tok/s from 16 to 8,000 tokens ([78f8e50](https://github.com/jaxily/tinytens/commit/78f8e50)) | Reuse tiled KV caches, grouped-head mapping and on-device cache positions for Flash-Next's attention layers. |
| Mixture-of-experts routing | Planned with the Gemma 4 26B A4B port | Take Gemma's on-card expert selection and dispatch to Flash-Next. |
| Sparse attention | Planned | Query-aware top-k block selection prepares us to implement Flash-Next's Qwen Sparse Attention. |
| KV compression | Planned: BFP8, then BFP4, plus token eviction or merging and prompt compression | Fits longer contexts into the memory left after loading a large model. The same calibration and quality checks apply. |
| Two-card KV split | Planned | Extend from two cards to multiple chips: each chip attends over its part of the cache, and the chips merge small partial softmax results. |
| GPQA harness and watchdog | In use ([2492458](https://github.com/jaxily/tinytens/commit/2492458)) | Resumable evaluations, consistent scoring, and a watchdog for faults and thermal warnings make long runs comparable across machines. |

The detailed steps and their order are in [LONG_CONTEXT_PLAN.md](LONG_CONTEXT_PLAN.md).

## Sources

- HF model cards and configs: `mistralai/Mistral-Medium-3.5-128B`, `ricursiveAI/Ripple-65B-Preview`, `Qwen/Qwen3.5-122B-A10B`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B`, `google/gemma-4-31B-it`, `openai/gpt-oss-120b`, `mistralai/Mistral-Small-4-119B-2603`, `poolside/Laguna-S-2.1`
- Meta Llama 3.3 model card (meta-llama/llama-models)
- BenchLeader open-weights leaderboard (Dec 30, 2026 snapshot), nlp.com.ai open-weight release timeline
- Vals AI Mistral Medium 3.5 page; BenchLM GPT-6.2 Sol page (GPQA Diamond 96.0 from the OpenAI GPT-6.2 system card)
