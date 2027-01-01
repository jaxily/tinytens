# Lottolabs Qwen3.8-27B s27v9: why single-user decode is ~14–15 tok/s instead of ~50–55

Investigated read-only on Dec 31, 2026 (PT), while the server was still up. Server: `qwen27b-native-api`, image `lottolabs/qwen27b-tt-p150:ctx5-s27v9`, checkpoint s27v9-20261201, Card 0, started with our streaming-load hook.

## Summary

**Most likely cause: our streaming hook builds the DFlash2 draft head with every 32x32 tile transposed.** The drafter therefore proposes mostly wrong tokens. DFlash2 speculation is enabled and runs every step, but it accepts almost nothing. Each shared verify round still costs about 69.6 ms and returns about 1 token, so decode lands at about 14.4 tok/s. That is the plain (non-speculative) speed of this stack, which Lottolabs reports as about 18 tok/s per user, minus the drafter overhead.

The final answers are still verified against the full target LM head, so bad drafts cost speed but not quality. This fits the gate result: 32/40, 2.5 points below our 33/40 baseline.

## Evidence

### 1. Speculation is on, but acceptance is ~0

- Launch args: `--speculative-config {"method": "dflash", "model": "/draft", "num_speculative_tokens": 7}`, env `QWEN36_DFLASH=1`, `QWEN36_DFLASH_BLOCK_SIZE=8`. The log shows `speculative_config=SpeculativeConfig(method='dflash', ... num_spec_tokens=7)`.
- `/metrics` at about 4:59 PM PT:
  - `spec_decode_num_drafts_total` = 104,549
  - `spec_decode_num_draft_tokens_total` = 602,072
  - `spec_decode_num_accepted_tokens_total` = 42
  - Accepted per position: pos0 = 42, pos1–6 = 0
- So 42 of 602,072 drafted tokens were accepted, which is **0.007%**. That is about **0.0004 accepted draft tokens per step**, and the mean acceptance length is about **1.0004**.
- Of 756 periodic "SpecDecoding metrics" log lines, 720 report "Accepted: 0 tokens". The rest report 1–3.
- The "TT dflash shared" log line stays at `mean_round_ms` ≈ 69.4–69.7 for the whole run. 1000 / 69.6 ms = **14.4 tok/s**, which matches the measured 14.31 tok/s greedy and 14.67 tok/s at temp 0.6.
- Acceptance was already 0 during the 1:47 PM PT speed bench, before any voting. So this is not caused by voting temperatures or prompts.
- For comparison, the DFlash2 draft model's own card reports acceptance lengths of 4.1–5.5 on H200. Lottolabs' ~3.6× gain over plain decode implies an acceptance length of roughly 3.5–4.

### 2. The draft head built by our hook is tile-transposed

- The hook function `_draft_head_subset_from_tensorbin` (`sitecustomize.py` line 623) does:
  `col = bf.transpose(0, 2, 1).reshape(K, 32)`
  where `bf` is `[k_tiles, 32, 32]`, decoded row-major within each tile. `transpose(0, 2, 1)` swaps the two axes inside each tile. A plain `reshape(K, 32)` would stack the tiles correctly. The original code is `torch.cat([head[:main], head[tail:]], dim=0).T.contiguous()`, with `head` = restored `output.weight` `[vocab, dim]`.
- The server log shows `dflash draft head: subset built from tensorbin (5120, 65824)`. The shape is right: 65,536 + (248,320 − 248,032) = 65,824. The cache file `dflash.draft_head.65536.bfp8_dtype_BFLOAT8_B_layout_TILE.tensorbin` was written at 1:40:38 PM PT, during this hooked load. No earlier draft-head cache existed.
- Offline comparison on the host CPU, reading the tensorbin files directly with numpy and without touching the device:
  - 0 of 65,824 sampled tiles match the source `output.weight` tiles in the same orientation.
  - 99.69% of elements match the **within-tile transpose** of the source tiles, within bfp8 rounding. The mean relative L1 difference is 0.18%.
  - Re-running the hook formula on a source column gives exactly the transposed tiles.
- The draft checkpoint itself is fine. The hook checks its size and SHA256 against the pinned values ("hash verified, streamed per tensor").

### 3. Things ruled out

- **Env flags:** the running container's env matches `start_server_card0.sh` (the Lottolabs launcher) for all 61 `-e` settings, and `QWEN36_EVAL_PRECISION` is identical (64 layers, `lm_head: bfp8`). The only additions are `PYTHONPATH=/tinytens_hook:...` and `TINYTENS_STREAM_LOAD=1`.
- **Trace capture:** on. The log shows `trace_mode=all`, "Decode trace replay active", decode traces captured for bucket width 4, the exact-sampling trace captured, "Warming shared verify rounds and drafter passes (capture=True)", and prefill traces captured. Kernels were compiled at startup and round time stayed flat afterwards, so this is not a program-cache problem.
- **LM head:** `lm_head repack: skipped, packed cache exists`. Every sampled tile of `output.weight.bfp8.lmhead_packed_g4_k160...tensorbin` is byte-identical to some source `output.weight` tile (413,867 of 413,867). So it is a pure permutation of the original bfp8 data, with no decode error.
- **ctx5 vs ctx6-kv4:** ctx5-s27v9 (`sha256:8b5e2691...`) is the image for the 8K and 128K profiles. ctx6-kv4-s27v9 (`sha256:4b3dce19...`) is only for the 262K profile. Our server runs `--max-model-len 32768`, which is the 128K profile, so ctx5 is the right image. On s27v9 the 262K image gives 58.2–70.2 tok/s greedy for one user, the same range, so the image choice does not explain the gap.
- **AICLK:** Card 0 and Card 1 both read 1350 MHz from sysfs. The Lottolabs card does not state a clock, and nothing suggests a clock difference.
- **Multi-user server:** we run `--max-num-seqs 4`. Lottolabs says a lone user on a multi-user server gets 0.88–0.99× the single-user server, because a shared round plus a drafter pass costs ~70 ms against ~65 ms. Our 69.6 ms rounds match their ~70 ms shared-round cost. This is a few percent, not 3.5×.

### 4. What the 50–55 tok/s claim means

From the Lottolabs HF card (`Lottolabs/Qwen3.8-27B-TT-Mixed-BFP4-BFP8-P150`):

- "The single-user server (`--users 1`) is unchanged: 50.3 / 54.7 tok/s **greedy** at 128 / 2K-token prompts." This is the 50–55 figure: **single user, greedy, short prompts, over HTTP**.
- s27v9 live HTTP: 128K `u4` DFlash2, lone user **64.9 tok/s** (~3.6× vs s27v8 plain). 262K `u1`: 58.2–70.2 tok/s greedy.
- Plain (non-speculative) per-user decode is about 18 tok/s. Model-level B=1 decode is 48.83 ms, about 20.5 tok/s.
- Sampled presets are slower: a lone chat request with the non-thinking preset (presence penalty 1.5, temp 0.7) gets about 28 tok/s, against about 42 tok/s greedy.
- LocalMaxxing at T=1.0 is much lower (for example 38.4 tok/s decode at 0 context on 262K u1), so sampling settings matter.

Our 14.31 tok/s is **about 3.5–3.8× slower** than 50.3–54.7, and **about 4.5× slower** than 64.9.

## Fixes to try once Card 0 is free (ranked by expected gain)

1. **Fix the draft-head tile transpose (expected ~3.5–4.5×, from ~14.4 to ~50–65 tok/s single user).**
   - In `_draft_head_subset_from_tensorbin`, replace `bf.transpose(0, 2, 1).reshape(K, 32)` with `bf.reshape(K, 32)`, or equivalently `bf.transpose(0, 1, 2).reshape(K, 32)`.
   - **Delete the bad cache file** `tensor_cache_bfp4_mixed/dflash.draft_head.65536.bfp8_dtype_BFLOAT8_B_layout_TILE.tensorbin`. Otherwise the next load finds the cache and reuses the transposed weights.
   - Before serving, check offline on the host that the rebuilt subset matches the reference: `torch.cat([W[:, :65536], W[:, 248032:]], 1)`, where W is the native `[5120, 248320]` `output.weight`.
   - After the reload, check `/metrics`: accepted tokens should be well above 0, and the mean acceptance length should be about 3–5. Then rerun the speed bench and the 40-question gate.
2. **Match their benchmark setup (a few percent, up to ~1.1×).** Compare a `--max-num-seqs 1` single-user server against our `--max-num-seqs 4`, using greedy decoding and short prompts, as in their 50.3 / 54.7 measurement.
3. **Keep speculation on for greedy and low-temperature requests.** If acceptance is still low after fix 1, look at the draft-model weights and the draft-to-target vocab mapping (`main`, `tail`). Nothing seen so far points there.

Note: if speculation cannot be fixed right away, turning it off (`--speculative-config` removed) would probably give about 18 tok/s instead of 14.4, because the drafter pass would no longer run. That is still far below 50+.

## Incident during this investigation

At 5:07:45 PM PT the Lottolabs container `qwen27b-native-api` was killed (exit 137). The cause was a diagnostic I ran inside the container. It imported ttnn and loaded the full LM head tensor, and its RSS grew to about 7.6 GiB. Host MemAvailable fell from about 15.5 GiB to about 10.0 GiB, and the voting arm's RAM guard then stopped the server: `[RAM_GUARD] MemAvailable=10015 MiB < 10240 MiB`.

- Voting arm A had finished 3 of 40 questions and stopped with rc=137. The driver logged "stopping sequence after arm_a failure", so arm B did not start.
- I did not restart anything. DeepSeek Run B on Card 1 was still running.
- The later comparisons ran on the host with numpy only and stayed small.

## Fix applied (Dec 31, 2026, ~5:15 PM PT)

- Offline host check (numpy decoder only, no ttnn, no container): the corrected bf.reshape(K, 32) matches an explicit tile-by-tile placement of the native [5120, 248320] output.weight subset columns in **337,018,880 / 337,018,880 elements (100%)**. The old bf.transpose(0, 2, 1).reshape(K, 32) matches only 12,493,246 / 337,018,880 (3.7%).
- sitecustomize.py line 623 changed to col = bf.reshape(K, 32). Backup: sitecustomize.py.pre_draftfix.
- Deleted only the bad cache file tensor_cache_bfp4_mixed/dflash.draft_head.65536.bfp8_dtype_BFLOAT8_B_layout_TILE.tensorbin (358,082,920 bytes, written 1:40 PM PT).

## Relaunch and speed bench after the fix (Dec 31, 2026, PT)

- Relaunched with start_lottolabs_stream_card0.sh (RAM guard on) at about 5:14 PM PT. The log shows the draft head "subset built from tensorbin (5120, 65824)", and the server was healthy at about 5:26 PM PT.
- The rebuilt draft-head cache (written 5:19:25 PM PT) is **byte-identical to the source output.weight tiles in 329,120 / 329,120 tiles**, and 0 tiles match the transposed orientation.
- /metrics after the bench: drafts 1,836, draft tokens 8,064, accepted 3,126. That is **38.8% of drafted tokens accepted**, about **1.70 accepted draft tokens per step**, and a mean acceptance length of about **2.70**. Before the fix it was 42 of 602,072 (0.007%).
- Recent 10-second windows: average draft acceptance 45–49%, mean acceptance length 2.5–2.7.

| Bench (bench_lottolabs_fixed.py) | Before fix | After fix | After / before | After / 9.25 |
|---|---:|---:|---:|---:|
| Single-stream greedy, median | 14.31 tok/s | **40.06 tok/s** | 2.80x | 4.33x |
| Single-stream temp 0.6, median | 14.67 tok/s | 43.67 tok/s | 2.98x | 4.72x |
| Batch B=1 aggregate | 13.98 tok/s | 42.67 tok/s | 3.05x | 4.61x |
| Batch B=4 aggregate | 57.65 tok/s | 78.45 tok/s | 1.36x | 8.48x |
| Prefill 2K | 1309.6 tok/s | 1308.5 tok/s | 1.00x | |

40.06 tok/s is still below Lottolabs' claimed 50.3 / 54.7 tok/s greedy single-user (about 73–80% of it).

The 40-question gate was started detached at 5:31 PM PT (gate_draftfix/, concurrency 1, RAM guard, yield at DeepSeek 190/198).

## Quality gate after the fix (Dec 31, 2026, 5:31–6:06 PM PT)

- **Passed: 32/40 (80.0%)**, equal to the pre-fix Lottolabs run (32/40). Our baseline is 33/40 (82.5%): one question, or 2.5 percentage points, lower (3.0% lower relative accuracy).
- Greedy decoding (temperature 0). Question by question against the pre-fix run: **0 flips** (0 wrong-to-right, 0 right-to-wrong), 40/40 identical answers, and 40/40 identical generated texts and token counts. Truncations: 6 before and 6 after, on the same questions. This is neither sampling noise nor a regression; the output is unchanged.
- Mean speed **66.59 tok/s** (139,934 tokens in 2,101.5 s, about 35.0 min). That is **7.20×** our 9.25 tok/s baseline, **4.43×** the pre-fix gate's 15.04 tok/s, and 4.65× the broken bench's 14.31 tok/s. The pre-fix gate took 9,307.2 s (about 155 min).
- Speculation counters during the gate (between the end of the bench and the start of voting): 111143 accepted of 200904 drafted tokens (**55.3%**), 3.87 accepted draft tokens per step over 28707 steps, mean acceptance length 4.87. Before the fix: 42 / 602,072 (0.007%).
- Scores: gate_draftfix/ (scores only).

## Voting relaunched (Dec 31, 2026, 6:08 PM PT)

- run_voting_ab.sh relaunched detached at 6:08 PM PT: arm A, then arm B, with concurrency 4 and the RAM guard. Arm A resumed from its 3 saved questions (37 left). Those 3 were generated before the fix with the same seeded sampling.
- The same yield_watch.sh is running detached and stops the Lottolabs server when DeepSeek Run B reaches 190/198 (85/198 at relaunch).
- Early arm A throughput is about 127–135 tok/s aggregate, about 2× the roughly 61–65 tok/s before the fix.
- Rough ETA: arm A around 7:30–8:30 PM PT, arm B around 9:00–10:30 PM PT.
