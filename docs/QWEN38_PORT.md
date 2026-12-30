# Qwen3.8-27B on one Blackhole P150a: port design

Status: prepared offline on Dec 30, 2026 (00:30-01:30 PT) while both cards ran the
overnight IQ evals. No card was opened for this work. On-card bring-up starts
when Card 0 is free.

Source: `Qwen/Qwen3.8-27B` (Apache-2.0), downloaded to
`~/tinytens/weights/qwen38_27b_src` on tens. Text tower only; the vision
encoder (`model.visual.*`) and the MTP head (`mtp.*`) are not used for the
first bring-up. MTP is a later speculative-decoding option.

Reference: `models/qwen38/reference.py` (CPU, float32, streams one layer at a
time, peak RSS about 2.3 GiB). `models/qwen38/verify_hf.py` compares it with
transformers 5.16.1 layer by layer in token-by-token decode mode.
`models/qwen38/test_reference.py` holds the tests.

## Architecture (from config.json and modeling_qwen3_5.py)

- 64 layers, hidden 5120, pattern `3 x Gated DeltaNet + 1 x Gated Attention`,
  so full attention is at layers 3, 7, ..., 63 (16 layers) and DeltaNet at the
  other 48.
- Decoder layer: `x += mixer(RMSNorm_in(x))`, `x += MLP(RMSNorm_post(x))`.
  RMSNorm is `(1 + w) * x / rms(x)`, eps 1e-6 (zero-centred weight, unlike Llama).
- MLP: SwiGLU, intermediate 17408.
- Vocab 248320, untied embedding and lm_head (2.54 GB each in BF16).

### Gated DeltaNet layer (linear_attention)

| tensor | shape |
|---|---|
| linear_attn.in_proj_qkv.weight | [10240, 5120] |
| linear_attn.in_proj_z.weight | [6144, 5120] |
| linear_attn.in_proj_a.weight, in_proj_b.weight | [48, 5120] |
| linear_attn.conv1d.weight | [10240, 1, 4] |
| linear_attn.A_log, dt_bias | [48] |
| linear_attn.norm.weight | [128] |
| linear_attn.out_proj.weight | [5120, 6144] |

Op list per token:
1. `qkv = in_proj_qkv x` (10240), `z = in_proj_z x` (6144), `a`, `b` (48 each).
2. Depthwise causal conv, kernel 4, over qkv, then SiLU. History: last 3 inputs.
3. Split q (16x128), k (16x128), v (48x128). Repeat q and k heads 3x to 48.
4. L2-normalise q and k per head; scale q by 1/sqrt(128).
5. `beta = sigmoid(b)`; `g = -exp(A_log) * softplus(a + dt_bias)` (<= 0).
6. Recurrent update, state S [48, 128, 128] fp32:
   `S = S * exp(g)`; `delta = (v - S^T k) * beta`; `S = S + k delta^T`; `o = S^T q`.
7. Gated norm per V head: `RMSNorm(o) * w * silu(z)` (plain w, not 1+w).
8. `out_proj`.

### Gated attention layer (full_attention)

| tensor | shape |
|---|---|
| self_attn.q_proj.weight | [12288, 5120] (per head: 256 q then 256 gate) |
| self_attn.k_proj.weight, v_proj.weight | [1024, 5120] |
| self_attn.q_norm.weight, k_norm.weight | [256] |
| self_attn.o_proj.weight | [5120, 6144] |

Op list: q_proj split per head into q and gate; RMSNorm(1+w) on q and k per
head (256); partial RoPE on the first 64 dims, theta 1e7 (text-only mRoPE has
equal t/h/w positions, so it reduces to ordinary RoPE); append k, v to the KV
cache; GQA 24 Q / 4 KV heads, scale 1/sqrt(256); softmax in fp32;
`o *= sigmoid(gate)`; o_proj.

## State per token

| state | size | grows with context? |
|---|---|---|
| DeltaNet recurrent S, 48 layers | 48 x 3.0 MiB = 144 MiB fp32 | no |
| DeltaNet conv history, 48 layers | 48 x 10240 x 3 x 4 B = 5.6 MiB | no |
| KV cache, 16 layers, BF16 | 16 x 2 x 4 x 256 x 2 B = 64 KiB per token | yes: 0.25 GiB at 4k, 2 GiB at 32k |

The fixed DeltaNet state is the reason long contexts stay cheap: only 16 layers
keep a KV cache.

## Parameter count and DRAM budget

Text parameters: 48 DeltaNet layers x 383.3M + 16 attention layers x 372.3M
= 24.35B, plus embedding and lm_head 2.54B, total 26.9B.

Tile bytes on Blackhole: BFP8 1088, BFP4 576, BFP2 320 per 1024 weights, i.e.
8.5, 4.5 and 2.5 bpw. A 5.5 bpw mix is 25% BFP8 tiles and 75% BFP4 tiles.

| body bpw | head/embed | weights GiB | bytes read per token | tok/s ceiling at 497 GB/s |
|---|---|---|---|---|
| 4.5 (all BFP4) | BFP8 | 15.3 | 15.0 GB | 33.0 |
| 5.0 | BFP8 | 16.7 | 16.6 GB | 30.0 |
| 5.5 | BFP8 | 18.1 | 18.1 GB | 27.5 |
| 5.5 | BF16 | 20.3 | 19.3 GB | 25.8 |
| 6.0 | BFP8 | 19.5 | 19.6 GB | 25.3 |
| 8.5 (all BFP8) | BFP8 | 26.6 | 27.2 GB | 18.3 |

32 GiB per card. At 5.5 bpw with BFP8 head, about 18.1 GiB of weights leaves
about 13 GiB for the DeltaNet state, KV cache, activations and program
binaries, enough for 32k context. The embedding is a row lookup, so only
lm_head is read every token. Small tensors (norms, A_log, dt_bias, conv) stay
BF16/FP32.

Speed expectation: the Llama-70B decode reached about 480 GB/s effective on
the same kernels, so plain decode around 22-26 tok/s at 5.5 bpw is realistic
before DeltaNet overhead. DeltaNet adds 48 x (two 128x128 state passes per
head), about 48 x 2 x 3 MiB = 0.3 GB per token if the state lives in DRAM,
under 2% of traffic; keeping S in L1 (3 MiB per layer, fits) removes that.
MTP or n-gram speculation can raise it further, as it did for Llama (24.97 tok/s).

Accuracy expectation: NVIDIA's NVFP4 build scored 88.01 on GPQA Diamond vs
88.92 BF16. 5.5 bpw BFP with the calibrated tile mix should land close to BF16.

## Kernel reuse and new kernels

Reuse from the Llama decode path (`probes/decode_llama_card.py`,
`probes/decode_fused.py`, `probes/kernels/`):
- compressed streaming matmul (`decode_matmul.cpp`, `stack_matmul_compressed.cpp`)
  for every projection, with fused qkv / z and gate/up packing;
- RMSNorm (`decode_norm.cpp`), with the (1+w) variant already needed here;
- argmax (`decode_argmax.cpp`) and the whole-token trace (`decode_step.cpp`);
- attention score/softmax/value parts, RoPE, KV cache append (head dim 256,
  24/4 heads instead of 128/8);
- SwiGLU MLP;
- packer tile selection and bank ordering (`pack_70b_stream.py`, r5_cal/r6).

New kernels:
1. Depthwise causal conv1d k=4 with SiLU and a 3-step history shift (10240 channels).
2. DeltaNet gating: `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`, `exp(g)`.
3. Per-head L2 norm of q and k, and q scaling.
4. DeltaNet recurrent update: decay S, `S^T k`, rank-1 update, `S^T q`, 48 heads of
   128x128 in fp32. This is the main new kernel; it is a small batched matmul
   that should stay in L1.
5. Gated RMSNorm (RMSNorm then multiply by silu(z)) per 128-wide V head.
6. Output gate `sigmoid(gate)` on attention output; per-head [q | gate] split.
7. Partial RoPE (64 of 256 dims).

## Bring-up order (Card 0, after the overnight evals finish)

1. Finish packing at about 5.5 bpw on CPU and check DRAM fit from packed.json.
2. Load embedding, one DeltaNet layer and one attention layer; compare each
   layer output with `reference.py` on the same prompt (target rel err near the
   quantisation error, no structural mismatch).
3. DeltaNet kernel unit test: feed the reference q, k, v, g, beta for 64 steps
   and compare S and o.
4. Full 64-layer forward, greedy decode of 64 tokens, compare with the CPU
   reference run in BF16 and with the packed weights dequantised on CPU.
5. Measure tok/s; profile per-op time; move the DeltaNet state to L1 if needed.
6. Perplexity on a held-out text vs BF16, then GPQA Diamond subset, then the
   Graphify repo test.
7. Later: MTP speculative decoding, longer context, two-card Flash-Next.

## Offline results so far

See `models/qwen38/` and the verification JSON under `out/qwen38/` on tens
(summarised in the commit messages).
