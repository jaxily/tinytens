# Long-context plan and Gemma 4 26B A4B port

_December 30, 2026. Section 1 reports measured results. Everything after it is a plan: the capacity figures are estimates to verify on the card, and the compression ratios still need to be measured on our models._

## 1. Where we are

[FPU flash-decode attention](https://github.com/jaxily/tinytens/commit/78f8e50) moved Qwen3.8-27B's attention onto the Tensix compute engine. Decode speed now stays nearly flat as the context grows. Details are in [HIGHLIGHTS.md](HIGHLIGHTS.md).

| Measurement (one Blackhole P150a, `max_len` 8192) | Result |
| --- | --- |
| FPU flash-decode speed, 16 to 8,000 tokens of context | 9.19–9.30 tok/s |
| Old BRISC attention at 1K tokens | 0.675 tok/s (flash decode is 13.7× faster there) |
| WikiText perplexity | 7.263 |
| Card memory used | 18.62 GiB |

## 2. Context budget for Qwen3.8-27B

**Estimates only; verify on the card.** Qwen3.8-27B has 64 layers. Only 16 of them use full attention; the rest keep a fixed-size state. Each attention layer has 4 KV heads with head dimension 256.

- BF16 KV cache per token: 16 layers × 4 KV heads × 256 dimensions × 2 (K and V) × 2 bytes = **64 KiB**.

About 10 GiB remains free after loading the weights, leaving room for runtime overhead. That gives the following rough budget:

| KV format | KV per token (approx.) | Context estimate |
| --- | --- | --- |
| BF16 | 64 KiB | About 160K tokens in 10 GiB on one card |
| BFP8 | About half of BF16, plus block overhead | Reaches the model's native maximum of 262,144 tokens on one card |
| BFP4 | About 18 KiB | About 550K tokens in 10 GiB on one card |

First, test 32K, then 128K, then 262,144 tokens. At each size, record memory use, prefill time, decode tok/s and accuracy.

## 3. Going bigger, toward about 1M tokens

1. **Compress the KV cache.** Store it as BFP8 first, then BFP4. At about 18 KiB per token, BFP4 would hold about 550K tokens on one card. Compare perplexity and retrieval accuracy at each format.
2. **Split the KV cache across both cards.** Each card runs flash-decode attention over its half of the cache. The cards exchange only the small partial softmax results (the partial output, maximum score and normalization sum) and merge them. Because so little data moves, this should work even over Card 1's PCIe x1 link.
3. **Extend the position encoding.** Use YaRN 4× RoPE scaling to go beyond the native 262,144 tokens, to about 1M. Expect some quality loss past the trained length, and measure it.
4. **Use block-sparse top-k attention.** Read only the most relevant blocks of the cache at each step (see section 5).

The main open problem is **prefill time**: reading a very long prompt before generating the first token. Measure it at each context size and speed it up. Add **prefix caching** so that a prompt prefix already processed, such as a long document or a system prompt, can be reused without recomputing it. For Qwen, a cached prefix must include both the attention KV cache and the DeltaNet state.

## 4. Compression ideas

These come from Jake's suggestions. The ranges below are rough expectations from the published methods, not measurements on our hardware.

**Why not just zip the context?** The text itself is tiny: 1M tokens is only a few megabytes. Most of the memory goes to the KV cache, which holds floating-point numbers. General-purpose compression such as zip saves little on that data, and the cache would also have to be decompressed before attention could use it.

| Idea | What it saves | Plan |
| --- | --- | --- |
| KV token eviction or merging (SnapKV, H2O) | Cache memory, potentially 4–10× | Drop or merge cached tokens that receive little attention, keeping recent tokens and the start of the sequence. Check that the model can still retrieve early facts. |
| Prompt compression (LLMLingua-2) | Prompt tokens, potentially 2–5×, which also cuts prefill time and cache size | Use a small model to remove low-importance tokens before prefill. |
| Safe text cleanup | Some prompt tokens | Collapse repeated whitespace and blank lines, remove repeated boilerplate, and deduplicate repeated passages, headers, quoted email chains and copied logs. |

Removing ordinary spaces saves almost nothing, because the tokenizer already attaches a space to the following word: "the" and " the" are each one token. Stripping spaces can also make tokenization worse.

**Leave code, math and exact quotes unchanged.** In those parts of a prompt, every symbol can matter. Apply cleanup and prompt compression only to ordinary prose, and compare answers against the uncompressed prompt.

## 5. "The most important 1,000 words"

Jake suggested attending to the most important words rather than just the most recent ones. The plan is **query-aware top-k sparse attention**, similar to Quest. For each query, score a small summary of every KV block and pick the most relevant blocks.

Each step attends to three groups:

- the **top-k most relevant KV blocks** for the current query, from anywhere in the context;
- a **recent window** of the latest tokens;
- a few **attention-sink tokens** at the beginning of the sequence.

Apply this only to layers trained for full attention: Qwen's 16 full-attention layers and Gemma's 5 global layers. Leave Gemma's sliding-window layers as they were trained. Sparse attention mainly saves time; the full cache still stays in memory unless eviction or KV compression is added, and the block summaries must be cheap to scan.

This is the same concept as Qwen Sparse Attention in Qwen3.8-Flash-Next, so building it now prepares us for that model. Test it against full attention with needle-in-a-haystack retrieval and long-document questions.

## 6. Gemma 4 26B A4B

The official weights are downloaded and verified: [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), revision `4d7ae4984b7d`, BF16, 51.64 GB, Apache 2.0. Local copy: `/mnt/backup/models/gemma-4-26b-a4b-it`.

| Property | Value |
| --- | --- |
| Layers / hidden size / query heads | 30 / 2816 / 16 |
| Sliding-window layers | 25 layers, window 1024, 8 KV heads, head dimension 256 |
| Global attention layers | 5 layers (indices 5, 11, 17, 23, 29), 2 KV heads, head dimension 512, shared keys and values (K=V), partial RoPE with theta 1M |
| Experts | 128 experts, top-8 routed per token, expert size 704, plus a parallel dense MLP of size 2112 |
| Logits | Final logit soft-capping at 30 |
| KV cache (estimated) | About 200 MiB fixed for the sliding windows, plus about 20 KiB per token; about 5.2 GiB at 262K tokens |
| Compressed weights (estimated) | About 17.3 GB at about 5.5 bits per weight |

Port plan:

1. **On-card mixture-of-experts routing and dispatch.** Select the top-8 experts and send work to them on the card. This piece transfers to Flash-Next.
2. **Sliding-window layers.** Reuse FPU flash-decode attention with a ring buffer that keeps only the latest 1024 tokens.
3. **Global layers.** Extend flash decode to support head dimension 512, shared K and V, and partial RoPE.
4. **Sparse attention.** Add the top-k sparse attention from section 5 to the global layers, and compare it with the model's normal global attention.

Published GPQA Diamond references, for comparison only (our own scores must come from our own harness):

| Model | GPQA Diamond |
| --- | ---: |
| Gemma 4 26B A4B | 82.3 (Google) |
| Gemma 4 31B dense | 84.3 (Google); 85.7–86.6 (independent runs) |

## 7. Order of work

| Step | Work |
| ---: | --- |
| 1 | Finish the current GPQA runs: Qwen3.8-27B on Card 0 and DeepSeek on Card 1. |
| 2 | Port Gemma 4 26B A4B. |
| 3 | Run the long-context steps on Qwen and Gemma: verify larger contexts, then BFP8 and BFP4 KV, prompt and token compression, sparse attention, prefill and prefix caching, the two-card KV split, and YaRN toward 1M tokens. |
| 4 | Port Gemma 4 31B as the quality-focused comparison. |
| 5 | Run Qwen3.8-Flash-Next. Check disk space first. |

Do not pause a run that is already using a card; start new work only on an idle card. Keep host RAM low, use at most 2 compile jobs, begin with short benchmarks, and stop on accelerator faults or thermal warnings.

See also: [What transfers to QuietBox 2](BIG_MODEL_PLAN.md#what-transfers-to-quietbox-2).
