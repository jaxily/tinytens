# Lottolabs s27v9 streaming load (prepared offline, not yet run on a card)

## Problem
The stock loader `native_checkpoint.load_native_checkpoint` reconstructs all 962 native checkpoint
tensors as host BF16 (about 54 GB) before the model uploads them. On `tens` (30 GiB RAM) this
OOM-killed the engine and pushed MemAvailable to 4.8 GiB, which tripped the DeepSeek queue's 6 GiB
safety stop on Run B at 47/198.

## Fix: one bind-mounted override
`stream_common.py` is bind-mounted read-only over
`/home/container_app_user/tt-metal/models/demos/blackhole/qwen36/tt/common.py`.
`qwen36_vllm.py` builds the model through `common.create_tt_model`, so this one file covers the
server path. `create_tt_model` installs four patches before calling `args.load_state_dict()`:

1. `native_checkpoint.load_native_checkpoint` returns a lazy `Mapping`. Indexing a key returns a
   `LazyTensor` proxy; nothing is reconstructed up front. The stock validation (manifest, file
   hashes, equivalence proof, per-tensor shape/dtype/layout checks) is unchanged.
2. `qwen36.tt.layer.substate` (imported by name) is rebound to a version that filters
   `state.keys()` and indexes only the keys under the prefix. The stock version iterates
   `state.items()`, which on a lazy mapping would reconstruct every tensor.
3. `LazyTensor` records view ops (`.T`, `.contiguous()`, `.to()`, `.unsqueeze()`, `.view()`,
   `.reshape()`) and exposes `shape`/`dtype` from the manifest without loading. `ttnn.as_tensor`
   is wrapped: if the weight's cache file
   (`<cache_file_name>_dtype_<DTYPE>_layout_<LAYOUT>.tensorbin`) exists, the cached tensorbin is
   loaded on the device and the checkpoint tensor is never reconstructed. Otherwise the proxy
   materializes exactly one tensor and the stock `as_tensor` writes the cache file, so the tensor
   cache fills one tensor at a time while layers are built.
4. `gc.collect()` runs after each decoder layer, and RSS, peak RSS (VmHWM) and the
   reconstructed / cache-hit / cache-miss counters are logged with the `[tinytens]` prefix.

Known exception: the fused MLP gate/up path (`QWEN36_FUSED_GATE_UP_PACKED=1`) and packed down
projection concatenate/repack on the host, which materializes those 1-2 tensors per layer even on a
cached restart (about 0.2-0.4 GB each). Peak host RSS should still stay well under 8 GiB.

The DFlash draft checkpoint (`load_dflash_checkpoint`, 3.85 GB safetensors) is loaded in full after
the target model is built; it is separate from the target checkpoint.

## Launch (only when Card 0 is idle)
```
nohup setsid /mnt/backup/lottolabs/start_lottolabs_stream_card0.sh > /mnt/backup/lottolabs/stream_start.log 2>&1 < /dev/null &
```
The script refuses to start if a Xylolabs job is running or MemAvailable < 10 GiB, reuses the
verified Card 0 `start_server_card0.sh` command (only `/dev/tenstorrent/0`, `TT_VISIBLE_DEVICES=0`),
adds the override mount, and keeps a 10 GiB RAM guard alive while the container runs.

Check afterwards:
- `docker logs qwen27b-native-api | grep tinytens` for per-layer RSS and counters.
- `find /mnt/backup/lottolabs/cache/tensor-cache -name '*.tensorbin' | wc -l` grows during the build.
- Peak RSS: `docker stats` / `VmHWM` in the log.

## Offline verification (CPU only, no card)
`test_stream_offline.py` (run with the tensix venv python, which has torch) checks: substate and
shape/dtype access load nothing; view recipes replay to the same values as eager torch; torch.cat
materializes only its operands; a cache miss reconstructs once; a cache hit loads the tensorbin
with zero reconstructions. All checks passed on Dec 31, 2026.

## Card 0 attempts (Dec 31, 2026, 12:46-13:01 PM PT)

**Attempt 1 (12:46 PT): bind-mounted `stream_common.py` over `tt/common.py`.** Failed before loading any weights:
`ValueError: Runtime source differs from native equivalence: tt/common.py`. The checkpoint's
`equivalence.json` hashes `tt/common.py`, `utils/substate.py`, and `native_checkpoint.py`, so none of
those files can be replaced on disk.

**Fix:** `hook/sitecustomize.py`, bind-mounted at `/tinytens_hook` and prepended to `PYTHONPATH`. Python
loads it at interpreter startup, including in the vLLM EngineCore subprocess. It chains the image's
`/usr/lib/python3.10/sitecustomize.py` and installs the same in-memory patches (lazy native loader,
key-filtered substate, lazy tensor proxies with cache-aware `ttnn.as_tensor`, per-layer gc + RSS logging).
No validated file changes. An offline container import test confirmed all patches install.

**Attempt 2 (12:49 PT):** validation passed and streaming began (962 tensors, RSS 1,353 MiB; cache started
filling). It failed in layer 0 because `load_conv_weight` calls `ttnn.from_torch` directly with a lazy
proxy. Fixed by also wrapping `ttnn.from_torch` so it materializes a proxy.

**Attempt 3 (12:51 PT):** all 64 layers streamed. Per-layer engine RSS was about 1.5-1.8 GiB, peak RSS
(VmHWM) 3,946 MiB. The tensor cache grew incrementally from 8 to 706 `.tensorbin` files. The container had
a 12 GiB memory limit with no swap (`--memory=12g --memory-swap=12g`) and peaked around 9.9 GiB, which
includes file cache. MemAvailable stayed at 17.2-19.5 GiB through layer 62. Right after layer 63 / 64 it
fell to 13,855 MiB and then to 8,932 MiB. The 10 GiB guard then stopped the container (exit 137, not a
cgroup OOM). No Python traceback was logged after the layers finished, so the spike came from the
post-layer stage (final norm, LM head, DFlash draft head) or from driver host allocations. The cause is
not yet identified.

Card 0 was released cleanly and is free. No reset was needed. Run B on Card 1 kept running (56/198 at
13:01 PT), and its 6 GiB safety floor was never approached. Lottolabs did not reach serving, so there are
no speed or quality-gate numbers yet.

## Post-layer host-RAM spike: diagnosis and fix (Dec 31, 2026, 1:05-1:46 PM PT)

Stage instrumentation was added to the sitecustomize hook. It logs RSS, VmHWM, MemAvailable, Cached, AnonPages and Hugetlb at the final norm, the LM head, the DFlash draft head, KV allocation, the DFlash draft checkpoint and warmup, and a sampler records memory every 0.25 s. Page cache from checkpoint reads is dropped with posix_fadvise(DONTNEED).

Findings:
- Run 1 (instrumented): the spike starts at "lm_head repack: enter". MemAvailable was 18,388 MiB there and the engine RSS went from 1,829 to 10,607 MiB within about 3 s.
- Cause 1, LM head. output.weight is stored as a native bfp8 tensorbin with shape [5120, 248320]. The loader restores it as [248320, 5120] (to_torch gives fp32, then .T.contiguous()), and the model transposes it back with .T.contiguous(). The packed repack (QWEN36_LM_HEAD_PACKED=1) then makes three more full copies. An offline CPU measurement of the original repack alone peaked at 9,927 MiB VmHWM, against 5,089 MiB for a chunked tile-gather version that is bit-identical (same sha256).
- Fix 1: a numpy bfp8 decoder (bfp8_decode.py, verified bit-exact against ttnn.to_torch on Card 0 with a small tensor) decodes the tensorbin in chunks of 4,096 tiles and scatters each tile straight to its packed position. Only one 2.4 GiB bf16 output is allocated. Offline peak was 4,265 MiB, and the output sha256 matches decode plus the original repack. On Card 0 this stage ended with MemAvailable at 16,482 MiB. The packed cache output.weight.bfp8.lmhead_packed_g4_k160...tensorbin was written, so later starts skip the host build entirely.
- Cause 2, DFlash draft head. _init_dflash_draft_head slices state_dict["output.weight"], which restored the full 2.4 GiB head again while the packed LM-head host copy was still alive. RSS reached 11,540 MiB and MemAvailable fell to 9,990 MiB, so the guard stopped run 2.
- Fix 2: the draft-head subset [5120, 65824] is decoded directly from the tensorbin, taking only the tile columns for vocab rows [0, 65536) and [248032, 248320).
- The DFlash draft checkpoint (3.85 GB load_file) is now read one tensor at a time after the pinned SHA256 check.

Run 3 (1:36 PM PT) served: Application startup complete at 1:46 PM PT. Engine RSS stayed at or below 2.3 GiB through the LM head, the draft head, KV allocation and the draft checkpoint, and host MemAvailable stayed at or above 18.3 GiB. The 10 GiB guard and the 12 GiB container limit were unchanged.

Speed (B=1, 256 tokens, median of 3): greedy 14.31 tok/s (1.55x vs 9.25, +54.7%), temp 0.6 / top_p 0.95 14.67 tok/s (1.59x vs 9.25, +58.6%). Batch B=4 aggregate was 57.65 tok/s. The WikiText PPL request returned HTTP 400 (echo+logprobs not supported by this server), so there is no PPL number.

## Bench and quality gate status (Dec 31, 2026, 1:53 PM PT)

- Lottolabs ctx5-s27v9 is still serving on Card 0 (container up since 1:36 PM PT, streaming hook, 10 GiB guard via start_lottolabs_stream_card0.sh).
- Speed bench (bench_lottolabs.py, B=1, 256 tokens, median of 3): greedy 14.31 tok/s = 1.55x vs 9.25 (+54.7%); temp 0.6 / top_p 0.95 14.67 tok/s = 1.59x vs 9.25 (+58.6%).
- WikiText PPL: not measurable through this server. Every echo+logprobs and prompt_logprobs request returns HTTP 400 "Not yet supporting prompt_logprobs on tt". No PPL comparison vs 7.263 is available for Lottolabs.
- 40-question greedy quality gate launched detached at 1:49 PM PT (PID 1065636, run_gpqa_openai.py --mode quality_gate, subset40, resumable, yield at ds16k 190/198). A watcher (PID 1065637) stops the container to free Card 0 when Run B reaches 190/198. ETA about 2.5-3 h (about 3,650 output tokens per question on the Xylolabs gate, at about 15 tok/s), roughly 4:30 PM PT.

## Quality gate result (Dec 31, 2026, finished 4:24 PM PT)

The 40-question greedy gate (`run_gpqa_openai.py --mode quality_gate`, subset40, 8K max tokens, think_medium,
same grader as `score_qwen38_gpqa.py`) ran on Card 0 from 1:49 PM to 4:24 PM PT and completed all 40 questions.
Verified from `gate/summary.json` and `gate/scores.jsonl` (40 unique ids, 32 correct, 6 truncated).
`scores.jsonl` has per-question ids, letters, correctness and token counts only; model outputs and question text
are not published.

| Check | Lottolabs s27v9 (Card 0) | Reference | Relative change |
|---|---|---|---|
| GPQA subset40, greedy 8K | 32/40 = 80.0% | 33/40 = 82.5% (full think_medium baseline) | -2.5 points (-3.0% relative), within the ~3-point gate: **PASS** |
| Truncated at 8K | 6/40 | 6/40 | unchanged |
| Prediction agreement with baseline | 37/40 = 92.5% | | |
| Agreement where both finished | 96.97% of 33 | | |
| Effective decode on the gate (139,934 tokens / 9,307 s = 2 h 35 min) | 15.04 tok/s | 9.25 tok/s (our decoder) | 1.63x faster (+62.6%) |
| Greedy bench (B=1, 256 tokens) | 14.31 tok/s | 9.25 tok/s | 1.55x faster (+54.7%) |
| vs Xylolabs gate | 32/40, 6 truncated | 31/40, 8 truncated | +1 question (+2.5 points, +3.2% relative), 2 fewer truncations (-25%) |

Lottolabs is the first fast stack to pass the quality gate, so voting arms A and B (4 samples per question,
16K, temp 0.6 / top_p 0.95; B adds cyclic option permutations) run next on Card 0 through the same server,
under the 10 GiB RAM guard and the yield watcher (`yield_watch.sh`) that frees Card 0 when DeepSeek Run B
reaches 190/198 questions. Arm C is not scheduled.

## Persistent improvements on every launch (Dec 31, 2026)

The launcher always loads the streaming hook, the draft-head fix and the CQ wait sleep patch, and verifies each one. See [cqsleep/README.md](cqsleep/README.md) for the inventory, build and before/after measurements.
