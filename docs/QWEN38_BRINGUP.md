# Qwen3.8-27B: 7 AM on-card bring-up checklist

Card 0, starting after the overnight IQ evaluations finish (about 07:00 PT, Dec 30, 2026).
Companion design: `docs/QWEN38_PORT.md`. Nothing in this checklist has been run on a card yet.

## 0. Release check (CPU and sysfs only)

- [ ] Confirm both overnight evals have exited on their own and run `bash probes/preflight.sh` to see device holders. Do not stop or take a card from a running eval.
- [ ] Check `/sys/class/tenstorrent/tenstorrent!0/tt_therm_trip_count`, host RAM and disk. Do not reinstall drivers or firmware.
- [ ] Use `TT_VISIBLE_DEVICES=0 TT_METAL_HOME=/home/jake/tt-metal PYTHONPATH=/home/jake/tt-metal`, `/home/jake/tt-metal/python_env/bin/python`, at most 2 compile jobs (`TT_METAL_JOBS=2`). Stop immediately on an accelerator fault, thermal warning, non-finite output or low host RAM.
- [ ] Check `weights/qwen38_27b_55bpw/packed.json`: `status=complete`, 64 layers, 5.511 bpw body, 18.14 GiB estimated device weights including BFP8 embedding and head.

Save the following golden data on CPU before opening the card. Use the 13-token prompt from `models/qwen38/verify_hf.py` plus a generated continuation (at least 16 steps). Run layers 0-3 (three DeltaNet layers and one attention layer) and record outputs with `Qwen38Ref.forward(..., record={})`. Also save the final DeltaNet `st.S` and `st.conv` and the attention KV cache. Make two copies where practical: original BF16 weights, and dequantised weights from `models/qwen38/eval_packed_cpu.py` (`weights(ref, i, packed)`). Compare the card primarily to the dequantised copy so kernel bugs are not confused with quantisation error.

Acceptance defaults below: relative L2 error `||card - ref|| / ||ref||`. FP32-like kernels: <= 1e-3. BF16 activations and compressed matmuls: <= 1e-2 per operator against the same dequantised weights, and cosine >= 0.999.

## 1. Convert weights to the device layout (one layer first)

`weights/qwen38_27b_55bpw/` stores only per-tile format maps (`layer{i}.fmt.safetensors`, 0 = BFP8, 1 = BFP4, tiles ordered [N/32, K/32]). It is not the bank-ordered byte format that `decode_llama_card.py` `PackedSource` reads.

- [ ] Rebuild one projection from the source with its format map. Transpose [N, K] -> [K, N], transpose the tile map to match, and write bank-ordered bytes with `probes/stack_matmul.py:pack_matrix`. Use `bank_order` for ordering. Keep a Qwen-specific loader; `PackedSource` and `LlamaDecoder.Config` assume Llama (`model_type=llama`, fixed qkv/o/gu/down groups).
- [ ] **Exponent grouping differs.** The CPU packer shares an exponent across 16 consecutive values along the input dimension K of the original [N, K] weights. The device packer uses [K, N] and groups along the last axis N. Use the stored tile choices, repack the original weights with the device packer, and measure the resulting weight error. Use `unpack_matrix` to recover the device values and compare them with the CPU emulation.
- [ ] Pad to bank alignment: `pack_matrix` requires N divisible by `32 * banks` (256 for 8 banks). Keep `in_proj_a` and `in_proj_b` (48 outputs each) in BF16, padded to 64 rows, or fuse them with padded rows into a larger input projection. All large projections are multiples of 256.
- [ ] Test: `unpack_bank` -> CPU matmul against `eval_packed_cpu.weights` for layer 0 `mlp.gate_proj`, layer 0 `linear_attn.in_proj_qkv` and layer 3 `self_attn.q_proj`. Convert the full model only layer by layer at load time, or convert to disk after checking that 40 GiB remains free.

## 2. Reused kernels and full-attention layer

Reuse from `probes/decode_llama_card.py`, `probes/decode_fused.py` and `probes/kernels/`:

| Qwen operation | Existing code | Adaptation |
|---|---|---|
| All linear projections | `stack_matmul_compressed.cpp`, `decode_matmul.cpp`, `decode_fused.Fused` | New geometry per layer type: DeltaNet qkv 5120->10240 and z 5120->6144; attention q+gate 5120->12288, k/v 5120->1024 |
| Input, post-attention and final RMSNorm, residual adds | `decode_norm.cpp`, `decode_fused.FlatNorm` | eps 1e-6; upload `1 + weight` |
| Q/K norms | `FlatNorm` or ttnn RMSNorm | Per head over 256, with `1 + weight` |
| KV cache append | `ttnn.experimental.paged_fused_update_cache` | Only layers 3, 7, ..., 63; 4 KV heads x 256 |
| Attention decode | `ttnn.transformer.scaled_dot_product_attention_decode` | 24 Q heads / 4 KV heads, head dim 256, scale 1/16 |
| RoPE | `LlamaDecoder.rope` -> `rotary_embedding_hf` | Apply only to the first 64 of 256 dims, theta 1e7 |
| SwiGLU MLP | `gu`, `silu`, `down` in `LlamaDecoder.layer` | Unchanged; intermediate 17408 |
| LM head and greedy selection | `decode_argmax.cpp`, `decode_fused.DeviceArgmax` | Vocab 248320; BFP8 head |
| Whole-token trace | `decode_step.cpp`, `decode_bridge.cpp`, `WholeTokenStepper` | Enable last, after eager decode passes |

- [ ] **2a. Matmuls.** Upload layer 0 and layer 3 projections. Feed a reference activation and compare each output with the CPU product using the unpacked device weights. Require PCC > 0.999, as `LlamaDecoder` does.
- [ ] **2b. Norms.** Test `FlatNorm` on a 5120-wide residual, including a fused residual add, against `reference.rms_norm`. A forgotten +1 is a large, systematic error.
- [ ] **2c. MLP.** Run layer 0 MLP against `Qwen38Ref.mlp`.
- [ ] **2d. Gated attention (layer 3).** Split each head's 512-wide q projection into 256 query values followed by 256 gate values. Normalize q and k per head, rotate the first 64 dimensions, append to the KV cache, and compute attention. **New:** multiply the attention output elementwise by `sigmoid(gate)` before `o_proj` (start with ttnn elementwise ops). Run 16 sequential tokens and compare Q after RoPE, K and V caches, and the layer output with `Qwen38Ref.attn_step` and a full layer step. Also check that dimensions 64-255 pass through RoPE unchanged. If the built-in attention decode does not accept head dim 256 at this geometry, use separate ttnn matmul and fp32 softmax ops for the first correct run.

## 3. New DeltaNet kernels, in order

Build these in the following order. A first version can use ttnn elementwise ops; fuse into device kernels after correctness is established. Feed each one the inputs captured from `reference.py`.

1. **Short causal convolution + SiLU.** Depthwise, 10240 channels, kernel 4, no bias. Keep the previous 3 projected inputs as `conv [10240, 3]`, zeroed at the start of a sequence. For each token, compute `silu(sum(window * conv1d.weight))` over `[conv, current]`, then shift. Test: zero history on the first token, then 16 tokens; compare the convolution output and final history with `Qwen38Ref.delta_step` split points and `DeltaState.conv`.
2. **Decay and write gates.** `beta = sigmoid(b)`; `decay = exp(-exp(A_log) * softplus(a + dt_bias))`, 48 heads, fp32. Use numerically stable softplus (`x + log1p(exp(-x))` for large x). Test against the same expressions for real prompt values and for a from -20 to 30.
3. **Q/K L2 norm and head mapping.** Split the convolution output into q [16, 128], k [16, 128], v [48, 128]. Normalize q and k with `x / sqrt(sum(x^2) + 1e-6)` and scale q by 1/sqrt(128). Value head h uses Q/K head `h // 3` (repeat_interleave). Test each head against the reference; check non-symmetric inputs so a tiled repeat cannot pass unnoticed.
4. **Recurrent DeltaNet update.** One fp32 state `S [48, 128, 128]` per layer (3 MiB; 144 MiB over 48 layers). For every token:
   `S = S * decay`; `delta = (v - S^T k) * beta`; `S = S + k outer delta`; `o = S^T q`.
   Spread the 48 heads across cores and update S in place through fixed L1 buffers so a trace can reuse addresses. Test: start from zero and from a random nonzero state, run 64 steps with reference q/k/v/decay/beta, compare S and o at every step (relative error <= 1e-3), and confirm the state size does not grow.
5. **Gated output norm.** Per V head: `w * o / sqrt(mean(o^2) + 1e-6) * silu(z)`, using 128-wide `linear_attn.norm.weight`. This norm multiplies by `w`, **not** `1 + w`. Test against `reference.rms_norm_gated`, then run `out_proj`.
6. **Complete DeltaNet layer.** Run layer 0 token by token for the full prompt and compare the layer output, S and conv history with `Qwen38Ref.layer_step`. Reset the state and rerun to confirm the output repeats exactly.

## 4. Stack layers and generate

- [ ] Run layers 0-3 end to end (three DeltaNet layers plus one attention layer). Compare each layer's output with the recorded reference outputs.
- [ ] Load all 64 layers, streaming one layer at a time. Start with a 2048-token KV allocation: 64 KiB per token across all 16 attention layers = 128 MiB in BF16. Record DRAM use with `stack_matmul.dram_used`; expected weights are about 18.1 GiB plus 150 MiB of DeltaNet and conv state.
- [ ] Teacher-force the short prompt and compare logits and top-1 tokens with `eval_packed_cpu.py` packed results and the BF16 reference. Require cosine >= 0.999 on the final hidden state against the packed CPU result.
- [ ] Greedy decode 32 tokens without a trace. Compare with the continuation in `models/qwen38/` results. If tokens diverge, check whether the reference top-2 logit gap at that position is small; otherwise bisect by layer.
- [ ] Verify reset: run a second prompt after the first and confirm it matches a fresh run. Then test the Qwen chat template from `weights/qwen38_27b_src`.
- [ ] Capture the whole-token trace. The DeltaNet state and conv history must have static addresses. Rerun the same 32 tokens and require identical output before and after tracing.

## 5. Short benchmark and quality

- [ ] Time 64 decoded tokens after warm-up and report tok/s, DRAM use and per-op breakdown. The bandwidth ceiling at 497 GB/s is about 27.5 tok/s for ~18.1 GB read per token; this is an estimate, not a measurement.
- [ ] Run a short WikiText perplexity check and compare with the CPU packed and BF16 numbers.
- [ ] Only after the above passes, run a GPQA Diamond subset and the Graphify repo test. Leave MTP speculative decoding and longer contexts until basic decode is verified.
- [ ] Commit and push each verified step.

## Status 30 Dec 2026, 07:52 PT

Card 0 only. Card 1 was not opened.

- Card-layout pack weights/qwen38_27b_55bpw_card is complete: 64 layers, embedding and lm_head, 5.511 bpw body, 18.14 GiB. Decoded layer weight relative error vs BF16 averages 0.09505, versus 0.09465 for the old CPU pack. Embedding 0.007549, lm_head 0.007571.
- New kernels on Card 0, synthetic inputs, relative error vs the reference formulas: short conv 1.4e-8, gates/QK 1.3e-7, DeltaNet step 0 (48 heads, one state shard per core because one core L1 cannot hold the 3 MiB state), gated RMSNorm 1.2e-7, attention split/RoPE/output gate <= 5.3e-8.
- Layer 0 DeltaNet, 12 tokens: mean relative error 0.0078, max 0.0273, state 0.0092, conv 0.0091.
- Layer 3 gated attention, 12 tokens: mean relative error 0.0030, max 0.0050.
- Full 64 layers, 12-token prompt: top-1 agreement 12/12, next token " Berlin" matches the CPU reference on the same card-layout weights. Greedy continuation " Berlin. The capital" matches the known BF16 continuation. Final hidden relative error max 0.0352; logits relative error max 0.0484. This hybrid path uses ttnn.matmul on dequantised weights, the new kernels, and host RMSNorm/softmax. Its measured decode rate is 0.0019 tok/s because each token reloads and decodes every layer on the host.
- Compressed projections: layer 0 qkv matmul PCC 0.99994, relative error 0.0144 with HiFi4 and fp32 accumulation. All 400 body projections resident in DRAM use 16.06 GiB of 31.83 GiB. One host-dispatched pass over those 400 matmuls took 0.147 s, about 6.8 tok/s if projections were the only cost. That is not a full-model decode measurement, and no whole-token trace was captured.

## Resident Traced Card 0 Decode (64 layers, FPU DeltaNet)

All 64 layers (400 compressed body projections at 5.511 bpw), BFP8 `lm_head` (8 chunks of 32768), and all DeltaNet/Gated-Attention states and RMSNorm gammas stay resident in Card 0 DRAM with zero per-token host weight reload (`models/qwen38/decode_qwen38_card.py`):

- **Card 0 DRAM**: **17.65 GiB** used of **31.71 GiB** (**14.06 GiB** free):
  - Compressed body projections (400 matrices, `cpb=4, sbk=32, fp32=True, HiFi4`): `16.06 GiB`
  - BFP8 `lm_head` + `DeviceArgmax`: `1.33 GiB`
  - States & small params (48 DeltaNet `S` [144 MiB] + conv + `in_proj_a/b` [46 MiB] + 16 Attn BF16 KV caches + RoPE + 129 RMSNorm gammas + FPU scratch): `0.25 GiB`
- **Load time / Host RAM**: loads all 64 layers in **7.1–8.4 s**, peak host RSS **2.68 GiB**, `tt_therm_trip_count = 0`.
- **On-device ops**: all 129 RMSNorms (`FlatNorm`), DeltaNet depthwise conv1d+SiLU (`qwen38_conv_dram.cpp`), DeltaNet `in_proj_a/b` and `[48, 128, 128]` FP32 state recurrence on Tensix FPU (`ttnn.matmul` HiFi4 `fp32_dest_acc_en=True`, bracketed by `qwen38_delta_prep.cpp` and `qwen38_delta_post.cpp`), Gated Attention Q/K RMSNorm + 64-dim partial RoPE + FP32 online-softmax decode attention (`qwen38_attn_kv.cpp`, `qwen38_attn_q.cpp`), and `DeviceArgmax`.
- **Decode speed (M=1)**:
  - Initial soft-float BRISC DeltaNet baseline (`e4c8b7a`): **1.92 tok/s eager** (16 tok), **1.812 tok/s traced** (64 tok, `551.89 ms/tok`; per-op profile in `out/qwen38/analyze_card_decode.json` showed `426.45 ms` / 76% in BRISC `delta_recur`, vs `68.46 ms` for all 400 compressed projections + `lm_head` + argmax + 129 RMSNorms).
  - Upgraded Tensix FPU DeltaNet (`out/qwen38/decode_card_fpu_full.json`):
    - **6.051 tok/s eager** (`165.26 ms/tok`) vs **6.067–6.401 tok/s traced** (`156.22–164.82 ms/tok`) over **64 tokens** (pos 12–75), with **64/64 exact eager-vs-traced token match** (`8.013 tok/s` eager over 16 tokens at pos 12–27).
    - 4-layer check (`out/qwen38/check_4layers_fpu.json`): `eager_mean_rel = 0.01321`, `trace_mean_rel = 0.01321`, `eager_vs_trace_max_abs = 0.0`.
- **40-token greedy match & error attribution** (`out/qwen38/analyze_card_decode.json`):
  - **40/40 exact greedy token prefix match** and **40/40 teacher-forced top-1 agreement** vs card-layout CPU reference (`" Berlin. The capital of Italy is Rome. ... The capital of Turkey is Ankara. The capital of"`).
  - Hidden rel L2 error: mean **0.0352**, max **0.1920**, min cosine **0.9817**.
  - Logit rel L2 error: mean **0.0292**, max **0.1558**, min cosine **0.9927**; KL mean **0.000875**, max **0.00717**.
  - **Root cause of >1e-2 rel error**: a single compressed projection (`stack_matmul_compressed.cpp` single-phase BFP4/BFP8 × BF16 Tensix FPU matmul) has `0.0144` rel L2 error (`pcc 0.999936`) even with `fp32=True` and `HiFi4`; across 64 layers (400 projections), this compounds smoothly across both DeltaNet and Gated Attention layers (layers 0–7: `0.00555` -> `0.01457`, all `cos > 0.99998`).
- **WikiText-128 PPL** (Card 0 traced FPU path): **7.2384** (in 24.78 s) vs **7.1224** packed CPU (+1.63%) and **7.0458** BF16 (+2.73%).



## Flash-Decode Attention for Long Context (30 Dec 2026)

The 16 gated-attention layers now use tile-layout KV caches and `ttnn.transformer.scaled_dot_product_attention_decode` instead of the scalar BRISC attention loop (`fpu_attn=True`, the default, in `models/qwen38/decode_qwen38_card.py`). New kernels: `kernels/qwen38_attn_kv_tile.cpp` (K norm + partial RoPE, scatter K/V into tile caches), `kernels/qwen38_attn_q_pack.cpp` (Q norm + RoPE, pack Q and gates as batched MQA `[1, 4, 32, 256]`), `kernels/qwen38_attn_gate_out.cpp` (untilize). The output gate uses `ttnn.sigmoid` and `ttnn.multiply`.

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

- 4-layer relative error: mean 0.01293, max 0.01930; eager vs trace max abs 0.0 (`out/qwen38/check_4layers_fpuattn.json`).
- 40-token greedy continuation unchanged; short-context traced 9.276 tok/s over 64 tokens; WikiText-128 PPL 7.2633 (`out/qwen38/decode_card_fpuattn_full.json`).
- Card DRAM 18.62 GiB at `max_len` 8,192 (old path 18.12 GiB).
- Reproduce: `TT_VISIBLE_DEVICES=0 python models/qwen38/bench_ctx_scaling.py --paths fpu --windows 4096,6144,8000`.
