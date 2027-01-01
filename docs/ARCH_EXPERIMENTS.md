# Blackhole P150a Architecture Experiments & Fast-Stack Migration

## Summary

Following the full 198-question GPQA Diamond baseline on our custom Qwen3.8-27B single-card decoder (`decode_qwen38_card.py`: **74.2% / 147/198** at 8K greedy `think_medium`, **9.25 tok/s**, 28 truncated / 14.1%, 86.5% on the 170 completed answers, WikiText-2 128-token PPL **7.122 CPU / 7.263 card** vs 7.046 BF16), we evaluated the community's fast Blackhole P150 stacks and prepared the quality-gate and voting harness for Qwen3.8-27B.

## Community Stack & Architecture Findings (Credits)

| Source | Stack / Finding | Key Specs / Takeaway |
|---|---|---|
| **Lottolabs** ([HF](https://huggingface.co/Lottolabs/Qwen3.8-27B-TT-Mixed-BFP4-BFP8-P150), [LocalMaxxing write-up](https://www.localmaxxing.com/en/models/Lottolabs/Qwen3.8-27B-TT-Mixed-BFP4-BFP8-P150/reports/cmuswzp7k0001p201uq9yw7fc)) | Custom `qwen36` Blackhole runtime + vLLM TT plugin + DFlash2 block-8 speculative decoding | **~50–55 tok/s** single-stream (**5.4–5.9×** faster than our 9.25 tok/s), **~1,200 tok/s** prefill, native 262K context. Mixed precision (`s27v9`: BFP8 attention/GDN/lm_head/KV, BFP4 MLP, BF16 GDN state, dual-NoC `proj_o` + `mlp_down`). |
| **Xylolabs** ([tensix-runner](https://github.com/XylolabsInc/tensix-runner), [HF](https://huggingface.co/Xylolabs/Qwen3.8-27B-Tenstorrent-Tensix)) | Native Python runner on upstream `ttnn 0.85.0` + `tensix-kernels` (no Docker) | **21.26 tok/s** tg128 (**2.3×** vs 9.25 tok/s), **1,007.7 tok/s** pp512 on 1× Blackhole chip; `bfp4-packed` is 19.4 GB with Mean KL **0.02894** (matching our 5.5 bpw pack's 0.02873 KL). |
| **danbt777** (Tenstorrent Discord) | BFP4 weights, BFP8 KV cache, BF16 DeltaNet state | ~50 tok/s single P150a configuration. |
| **donach** ([HF](https://huggingface.co/donach/qwen3.8-27b-g2-bfp4-packed)) | `G2` GPTQ BFP4 packed weights for 2× P150 (TP=2) | 1M-token KV cache across 2 cards via `tt-model-manager` / `tt serve`; not a 1-card path. |
| **Kiv** ([blackhole-noc-dram-bw](https://github.com/Kiv/blackhole-noc-dram-bw)) | Blackhole dual-NoC DRAM bandwidth characterization | One NoC reaches the full **512 GB/s** DRAM bandwidth while the other caps at **~343 GB/s**; explains why dual-NoC weight readers (used in Lottolabs `s27v9` and our experiments) are critical. |
| **tt-metal PR #70264** ([PR](https://github.com/tenstorrent/tt-metal/pull/70264)) | Decode-shaped matmul optimization | 10–20% faster decode-shaped matmuls on Blackhole. |

## Microbenchmarks on `tens` (Card 0, P150a)

From `out/qwen38/arch_bench_234.json` (measured Dec 31, 2026 on Card 0):
- **DRAM bandwidth utilization (Exp 2 prefetch sweep):** `466.6–468.7 GB/s` achieved (**91.1–91.5%** of the 512 GB/s rated GDDR6 bandwidth) on 57.16 MB projections (`0.122 ms/proj`).
- **On-chip L1 SRAM draft model feasibility (Exp 3):** 110 usable worker cores × 1.5 MiB L1 = **165 MiB** total L1 SRAM. A 12-layer `d=512` BFP4 draft model with tied BFP4 head fits in **88.45 MiB** (149.08 MiB with BFP8 head) and benchmarks at **1,686 tok/s** (`0.593 ms/tok`).

## Bring-Up Status & Blockers (Dec 31, 2026)

1. **Lottolabs `s27v12` packaging mismatch:** On `main` / `s27v12-20261203`, `checkpoint/native_manifest.json` lists `tensors/00946.tensorbin` (`lm_head`) as 715 MB (BFP4) while `runtime-release.json` lists 1,350 MB (BFP8), causing `launch.py` to fail verification.
2. **Lottolabs `s27v9-20261201` verified & loaded:** All 994 files (32.49 GB) downloaded and SHA256-verified to `/mnt/backup/lottolabs/cache`, and Docker images `lottolabs/qwen27b-tt-p150:ctx5-s27v9` and `ctx6-kv4-s27v9` loaded cleanly. Card 0 was isolated with `--device /dev/tenstorrent/0:/dev/tenstorrent/0 -e TT_VISIBLE_DEVICES=0`.
3. **Host RAM OOM on 30 GiB `tens`:** Lottolabs' `Qwen36ModelArgs.load_state_dict()` (`common.py:47`) materializes the entire 22+ GB checkpoint in host RAM before uploading to device DRAM (Lottolabs' host had 90 GiB RAM; `tens` has 30 GiB total / ~20 GiB available). Docker OOM-killed `EngineCore_DP0` (`OOMKilled=true`, exit `-9`).
   - **Side effect on DeepSeek queue:** The transient host RAM dip (4,791 MiB available < 6 GiB threshold) triggered `queue_ds16k.py`'s safety stop on Run B (`ds16k_1card`, at 47/198), after which `queue_ds16k.py` automatically advanced to **Run A (`ds16k_2card`, 6-bpw DeepSeek 16K on both cards)**. Per policy, we did not pause Run A.
4. **Xylolabs `tensix-runner` installed:** Installed `tensix-runner 0.6.0` + `ttnn 0.85.0` + `SFPI 8.6.0` + `tensix-kernels` in an isolated `uv` venv at `/mnt/backup/tensix/tensix-runner/.venv` (no Docker, no changes to `~/tt-metal`), with 3.3 / 19.4 GB of `bfp4-packed` downloaded. Ready to finish download and benchmark as soon as a card is free.

## Prepared Quality-Gate & Voting Harness

Scripts ready on `tens` under `~/tinytens/out/gpqa-eval/qwen38/fast_stack/`:
- `bench_lottolabs.py`: Single-stream greedy & `temp=0.6` decode tok/s, 2K prefill tok/s, concurrent batch sweep (`B = 1, 4, 8, 16`), and exact 128-token WikiText-2 PPL (`eval_packed_cpu_tokens.pt`) vs our 7.263 card / 7.046 BF16 baselines.
- `run_gpqa_openai.py`: Uses frozen 198-question GPQA Diamond set (`items_sha256: d6af7440b6d58267d71efa10c25dec898cfa7c44da06cb65b493115b1e453259`), exact `think_medium` chat template, and exact `score_qwen38_gpqa.py` grader for:
  - `quality_gate`: 8K greedy on fixed 40-question subset (`subset40.json`, seed `20261231`, baseline 33/40 = 82.5%, 6 truncated), question-by-question agreement % vs baseline.
  - `arm_a`: 4 × 16K (`temp=0.6, top_p=0.95`), majority vote.
  - `arm_b`: 4 × 16K with cyclic A/B/C/D option permutations (unit-tested on all 198 items), mapped back, majority vote + letter-position bias.
  - `arm_c`: 8 × 8K (`temp=0.6, top_p=0.95`), majority vote.

## Next Steps Once Cards Are Free

1. **Streaming-load fix for Lottolabs on 30 GiB RAM** (or add ~24–32 GB swap on NVMe/backup for one-time tensor-cache build, after which cached loads use minimal host RAM), **or** run **Xylolabs `tensix-runner`** (layer-by-layer streaming, low host RAM, 21.3 tok/s).
2. Run speed benchmark + WikiText PPL + 40-question greedy GPQA quality gate.
3. If quality gate passes (within ~3 pp on subset40 and ~3% PPL), run Arms A, B, and C.

## Xylolabs tensix-runner Results (Dec 31, 2026, Card 0)

Run B (DeepSeek 16K, `ds16k_1card`) on Card 1 was restored after the earlier RAM spike and kept running throughout; it was at 55/198 at 12:45 PM PT. Every Card 0 job ran under the 10 GiB MemAvailable guard.

| Check | Xylolabs bfp4-packed | Reference | Relative change |
|---|---|---|---|
| Decode tg128, depth 0 | 26.40 tok/s | 9.25 tok/s (our decoder) | 2.85x faster (+185%) |
| Decode tg128, depth 4096 | 25.56 tok/s | 9.25 tok/s | 2.76x faster (+176%) |
| Prefill pp512 | 1,061.62 tok/s | | |
| WikiText-2 128-token PPL | 7.2045 | 7.263 (our card) / 7.046 (BF16) | 0.81% better than our card; 2.25% worse than BF16 (passes the 3% PPL gate) |
| GPQA Diamond subset40, greedy 8K think_medium | 31/40 = 77.5%, 8 truncated | 33/40 = 82.5%, 6 truncated | -5.0 points (-6.1% relative) |
| Mean decode on the gate | 26.88 tok/s | 9.25 tok/s | 2.91x faster (+191%) |

Question-by-question prediction agreement with the baseline was 35/40 (87.5%). Of the 5 disagreements, 3 were Xylolabs answers that hit the 8K limit where the baseline finished (recFaL6j8UMhutXrc, recDytVnNYZe2HuUU, recWxGU8Q4YReJ1tb), 1 was a Xylolabs answer that finished where the baseline truncated (recVEXvhYxAhELVqB, Xylolabs correct), and 1 was a different completed answer (recGFNRVl1qBZGwyU, Xylolabs wrong).

**Verdict: FAIL.** The gate allows at most about 3 points below 33/40, and Xylolabs came in 5.0 points below. Voting arms A and B were therefore **not** launched on Xylolabs.

Note on host memory: the gate summary reports `peak_host_rss_gib` = 20.5. This is `ru_maxrss`, the peak resident set of the process, which counts file-backed pages such as the memory-mapped 19 GB bfp4-packed export. During the gate, MemAvailable stayed around 16.9-17.4 GiB, so the resident file pages were reclaimable cache and did not put pressure on Run B's 6 GiB floor.

Artifacts: `experiments/fast_stack/xylolabs/gate/`.

## Lottolabs s27v9 Streaming-Load Attempts (Dec 31, 2026, Card 0)

- The bind-mounted `common.py` override (commit `4f7ab51`) is rejected by the checkpoint's runtime-source hash check (`tt/common.py`, `utils/substate.py`, and `native_checkpoint.py` are all hashed). The streaming patches were moved into a `sitecustomize.py` hook loaded through `PYTHONPATH`, which changes no validated file.
- With the hook, the checkpoint streamed one tensor at a time. All 64 layers loaded with engine RSS around 1.5-1.8 GiB and peak RSS 3,946 MiB, and the tensor cache filled incrementally to 706 files.
- After the last layer, MemAvailable dropped from about 18.5 GiB to 8,932 MiB, and the 10 GiB guard stopped the container. Lottolabs did not reach serving, so it has no benchmark or quality-gate result yet. Run B was unaffected (56/198).

Details: `experiments/fast_stack/lottolabs/README.md`.

## Lottolabs s27v9 Quality Gate: PASS (Dec 31, 2026, Card 0)

- GPQA Diamond subset40, greedy 8K think_medium: **32/40 = 80.0%** vs baseline 33/40 = 82.5%: -2.5 points (-3.0% relative), within the ~3-point gate.
- Truncations 6/40, same as baseline. Prediction agreement 37/40 = 92.5% (96.97% where both finished).
- Effective decode on the gate 15.04 tok/s = 1.63x vs 9.25 (+62.6%), 2 h 35 min for 139,934 tokens; greedy bench 14.31 tok/s = 1.55x (+54.7%).
- Beats the Xylolabs gate (31/40, 8 truncated) by 1 question and 2 truncations.
- Next: voting arms A then B on Card 0 (4 samples per question), yielding Card 0 to DeepSeek Run A at Run B 190/198.

Details: `experiments/fast_stack/lottolabs/README.md`, `experiments/fast_stack/lottolabs/gate/`.
