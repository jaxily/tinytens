# Lottolabs: every applicable TinyTens improvement loaded on each launch

Dec 31, 2026. `start_lottolabs_stream_card0.sh` starts Lottolabs Qwen3.8-27B s27v9 on Card 0 only.
Every launch mounts the patched `libtt_metal.so`, sets `TT_METAL_CQ_WAIT_SLEEP_US=50`, and loads the
`sitecustomize.py` hook. It checks these before launch and again after the server is ready, writing
`[IMPROVEMENTS]` lines to `/mnt/backup/lottolabs/cqsleep/verify.log`.
If an improvement is missing, the launcher stops the container and exits with an error.

## Applied and skipped improvements

| Improvement | Decision | Reason |
|---|---|---|
| Streaming checkpoint loader, chunked LM-head repack, streaming DFlash draft loader | Applied (hook) | Required to fit in 30 GiB host RAM. |
| DFlash2 draft-head tile-orientation fix | Applied (hook) | Restores speculative decoding acceptance. |
| CQ wait sleep (`fix/cq-wait-sleep-us` 0d65228bdbd, plus the 128-poll spin and default-on behavior of `fix/cq-wait-sleep-us-default-on` b01cbf0f8b8) | Applied (patched lib) | The engine busy-waited on one CPU core. |
| Local uncommitted ttt_compat changes and stashes | Skipped | Experimental; the dispatch IRQ part needs driver MSI support. |
| `jaxily/gated-delta-decode-fpu` | Skipped | Lottolabs already uses its own fused GDN kernels (`QWEN_GDN_RECURRENT_FUSED`, `QWEN_GDN_MEGA_*`). Adding the op needs new ttnn binaries and changes to hashed model code. |
| `jaxily/mixed-bfp-matmul` | Skipped | Targets TinyTens compressed BFP packs. Lottolabs already has its own packed BFP8/BFP4 dual-NoC kernels. |
| `fix/p150-meta-llama-base-name` | Skipped | Llama-specific ttt_compat paths. |
| `mistral-small-32-p150-vllm-fixes` | Skipped | Mistral-specific ttt_compat paths. |
| TinyTens decoder kernels (flash-decode attention, independent DRAM streams, BRISC argmax, compression packs) | Skipped | Written for the custom decoder. Lottolabs has its own custom kernels for these. |

The scope of this change is Lottolabs. Other stacks (DeepSeek and other runs on `~/tt-metal`, which already
has the default-on CQ sleep) were not relaunched.

## Build and runtime hash check

The container image `lottolabs/qwen27b-tt-p150:ctx5-s27v9` uses tt-metal de59f8a (Aug 13, 2026).
That version has no `cq_backing.cpp`; the same wait loop is in
`tt_metal/impl/dispatch/system_memory_manager.cpp`, and it is compiled into `libtt_metal.so`.
The original patch therefore does not apply verbatim. `cq_wait_sleep_lottolabs.patch` ports it to that file.
After 128 polls the host sleeps 50 µs. `TT_METAL_CQ_WAIT_SLEEP_US=0` restores the old busy-wait.

`build_cqsleep_lib.sh` recompiles one unity object (`unity_12`) and relinks `libtt_metal.so`, using at most
2 CPUs in a container with no Tenstorrent devices. The unchanged rebuild matched the shipped object and library
byte for byte. The patched library exports the same dynamic symbols. Run builds while the Lottolabs server is
stopped when possible.

`native_checkpoint.py` also hashes `build/lib/libtt_metal.so`, so replacing it initially failed with
"Installed runtime support source differs". The hook now accepts only the exact patched library
(SHA256 `543bbe31af7c815ba2bded9d4728d83d609a9c26cf79a675eb8f4567e5a0d126`). Every other hash check is unchanged,
and no hash-validated file is changed on disk. A rebuild that produces a different library needs its new SHA256
in the hook.

Rollback: the previous launcher is `/mnt/backup/lottolabs/start_lottolabs_stream_card0.sh.pre_cqsleep`.

## Measurements (Card 0, same server settings; DeepSeek Run B on Card 1 throughout)

| Metric | Before | After | Relative change |
|---|---|---|---|
| Single-user greedy decode | 40.02 tok/s | 39.96 tok/s median of 5 (range 39.88–39.98) | −0.15% |
| Single-user temp 0.6 | 43.60 tok/s | 43.52 tok/s median | −0.18% |
| B=4 aggregate | 89.65 tok/s (earlier unpatched run: 78.45) | 87.90 tok/s median of 5: 75.55, 89.96, 87.97, 87.90, 87.90 | −1.95% |
| 2K prefill, first run | 1303.3 tok/s | 1302.7 tok/s | −0.05% |
| Engine CPU during bench, median | 100.3% of one core | 20.7% first run, 18.5% repeat | 4.8–5.4× lower (−79% to −82%) |
| CPU k10temp Tctl during bench, median | 95.0°C | 66.5°C first run, 64.5°C repeat | 28.5–30.5°C cooler |

The first patched B=4 run was low (75.55 tok/s). The four repeats recovered to 87.90–89.96 tok/s, and the
earlier unpatched post-draft-fix run measured 78.45, so B=4 varies between runs. Only one unpatched run was
taken immediately before switching. Repeated prefill measurements hit the prefix cache and are not compared.
Decision: keep the CQ sleep patch enabled by default at 50 µs.


## Quality gate with the CQ sleep patch

- GPQA Diamond subset40, greedy 8K think_medium: **32/40 (80.0%)**, same as before the patch; 6 truncated.
- Identical generated text: 40/40; identical predictions: 40/40; identical token counts: 40/40, compared with gate_draftfix.
- Effective decode 66.38 tok/s vs 66.59 before (-0.32%); wall time 35.1 min vs 35.0 min.
- During the gate: median engine CPU 18.5%, median k10temp 60.9°C (max 71.6°C), minimum MemAvailable 16600 MiB.
