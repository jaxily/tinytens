# Static vs. Modular Kernel Profiles & Host Tuning (Qwen3.8-27B on Blackhole P150a)

Applying the classic Linux "static kernel for speed / modular kernel for adaptability" split to the Lottolabs Qwen3.8-27B (`ctx5-s27v9`) stack on `tens` (2x Blackhole P150a, Ryzen 7 9700X, 30 GiB RAM, tt-kmd 2.11.0, firmware 19.15.0.0).

---

## 1. Why JIT Kernels Were Recompiling Every Launch (and the Fix)

### Root Cause (Measured)
Inspecting the exited `qwen27b-native-api` container with `docker diff`, `docker inspect`, and `docker cp`:
- `TT_METAL_CACHE` was unset, so `tt-metal` wrote all compiled RISC-V kernels into the container's ephemeral overlay2 layer at `/home/container_app_user/.cache/tt-metal-cache/`.
- On the previous run, that directory accumulated **31,528 files (5,082 directories, 3,169.7 MiB / 3.10 GiB)** from **650 compiler invocations over 271.8 s** (42.4% of the 640.9 s total startup).
- Both `start_server_card0.sh` and `start_lottolabs_stream_card0.sh` run `docker rm -f qwen27b-native-api` on every launch and only bind-mount `/cache` (tensor-cache), never `/home/container_app_user/.cache/tt-metal-cache`. Every restart wiped all 3.10 GiB of compiled ELFs and recompiled from scratch.
- Side effect on disk space: the stopped container's overlay2 layer on `/` (only 7.6 GiB free) was holding those 3.10 GiB of ephemeral kernels.

### Cache Key Stability Proof
Inspecting the actual cache metadata from the stopped container:
- All 31,528 files live under a single build-root hash directory: `tt-metal-cache/15570547042316605318/kernels/`.
- Individual `.dephash` files reference the immutable pre-compiled firmware directory inside the Docker image (`/home/container_app_user/tt-metal/tt_metal/pre-compiled/15570547042316605318/ncrisc/ncrisc_weakened.elf`) and toolchain linker scripts, and `.build_state` stores a deterministic content hash (e.g. `2700988176701628731`). No PID, hostname, timestamp, or container ID enters the key.
- Host user `jake` is `uid=1000, gid=1000`, matching the container's `User=1000:1000` (`container_app_user`), so a host bind mount needs no `chown` or sudo.

### Fix (`start_lottolabs_stream_card0_v2.sh`)
- Bind-mount `/mnt/backup/lottolabs/jit-cache` (on `/mnt/backup`, 26 GiB free) to `/home/container_app_user/.cache/tt-metal-cache` and export `TT_METAL_CACHE=/home/container_app_user/.cache/tt-metal-cache`.
- **Expected startup improvement:** drops from **640.9 s (10.7 min)** to **~369 s (~6.2 min)** — **1.74x faster (~42% shorter)** — and permanently keeps **3.10 GiB** off the root `/` filesystem.

---

## 2. Metal Trace Audit (Decode Replay)

**Finding: Metal Trace is already enabled end-to-end on Lottolabs `qwen27b-native-api`.**

Verified via `docker inspect qwen27b-native-api` and `src_inspect/qwen36/tt/{qwen36_vllm,dflash,multiuser,verify_accept}.py`:
- Launch args already pass:
  `--additional-config {"tt":{"trace_mode":"all","enable_model_warmup":true,"trace_region_size":1073741824,"l1_small_size":24576,"sample_on_device_mode":"decode_only"}}`
  and `TT_DECODE_BUCKETING=1`.
- All four execution paths are already captured and replayed via `ttnn.begin_trace_capture` / `ttnn.execute_trace`:
  1. **Chunked prefill** (`prefill_traced_chunked`)
  2. **Plain & multi-user decode buckets** (`decode_forward`, `_tt_allow_decode_trace_buffer_reuse = True`)
  3. **On-device decode sampler** (`_sampler_decode_traces`, `sample_on_device_mode="decode_only"`)
  4. **DFlash speculative verify + commit + draft** (`dflash_warmup(capture=True)` -> `cycle.trace`, `cycle.first_trace`, `cycle.sampled_trace`)
- DRAM free drops from 3.52 GiB (after drafter load) to 1.69 GiB after trace capture, confirming the 1 GiB trace region is populated at warmup.
- **Implication for decode speed:** Because per-token host dispatch is already trace-replayed, steady-state single-user decode (**78.9 ms/round**, **4.58 tok/round**, **61.5 tok/s median**) is bound by Blackhole DRAM bandwidth (~19 GB weight read/round -> **241 GB/s**, 47% of the 512 GB/s peak) plus DFlash verify/draft overhead — not host dispatch. Turning on trace is not a missing flag here; preserving the compiled kernels across restarts is the real "static" win.

---

## 3. Static vs. Modular Profiles

| Profile | Launcher Invocation | JIT Cache Path | Trace / Warmup | Use Case |
|---|---|---|---|---|
| **Static** (default) | `start_lottolabs_stream_card0_v2.sh --profile static` | `/mnt/backup/lottolabs/jit-cache` (persistent) | `trace_mode=all`, `enable_model_warmup=true` | Production Qwen3.8-27B serving & GPQA runs (fixed 32K / 4-seq shapes, 0 recompiles on restart) |
| **Modular** | `start_lottolabs_stream_card0_v2.sh --profile modular [--trace-mode none]` | `/mnt/backup/lottolabs/jit-cache-modular` (isolated) | Configurable (`--trace-mode none` skips 1 GiB trace capture) | Bring-up, flag sweeps, new models (Inkling 2 Mini, Gemma 4 26B) without polluting the static cache |

---

## 4. Host & Driver Tuning Audit (Evidence-Backed)

No driver or firmware reinstall is needed or recommended (keep `tt-kmd 2.11.0`, firmware `19.15.0.0`).

| Knob | Measured State on `tens` | Recommendation | Sudo? | Evidence / Expected Gain |
|---|---|---|---|---|
| **CPU core pinning** | Ryzen 7 9700X: 8 cores / 16 threads, 1 CCD (siblings `0,8` .. `7,15`) | **Apply (in v2 launcher):** `--cpuset-cpus=0-3,8-11` for Card 0 (leaves `4-7,12-15` for Card 1) | **No** | Prevents cross-card thread migration & L1/L2 thrashing when Card 0 and Card 1 run simultaneously |
| **CPU governor / EPP** | `amd-pstate-epp`, governor `powersave`, EPP `balance_performance` (0.61–5.58 GHz) | **Optional:** switch to `performance` during heavy runs: `echo performance \| sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` | **Yes** | Eliminates P-state ramp latency on CQ-sleep wakeups and speeds up host model streaming load (~5–10% faster cold load; 0–3% on DRAM-bound decode) |
| **IRQ affinity** | IRQ 95 (Card 0) = **0 interrupts**; IRQ 97 (Card 1) = **0 interrupts** | **Do not touch** | — | `tt-metal` uses user-space MMIO/DMA polling (with `TT_METAL_CQ_WAIT_SLEEP_US=50`), not MSI interrupts; IRQ affinity has zero effect |
| **NUMA** | 1 socket, 1 NUMA node (`node0`, CPUs 0–15), PCIe `numa_node=-1` | **Do not touch** | — | Single-socket system; no cross-NUMA latency exists |
| **Hugepages & THP** | 8 GiB of 1 GiB hugepages (`/dev/hugepages-1G`); THP `[madvise]`, defrag `[madvise]` | **Already optimal** | — | Static 1 GiB hugepages already active for `tt-kmd` DMA; `madvise` THP avoids compaction latency spikes |
| **PCIe link & ASPM** | Card 0 (`01:00.0`): **Gen5 x16 (32 GT/s)**; Card 1 (`04:00.0`): **Gen4 x1 (16 GT/s)** (hardware slot limit); `pcie_aspm=[default]`, `power/control=on` | **Optional inspect:** run `sudo lspci -vv -d 1e52:` to check `LnkCtl` ASPM L0s/L1 and `MaxPayload`/`MaxReadReq` | **Yes** (to read/change) | Card 0 is already at full Gen5 x16. Only consider `pcie_aspm=off` if `lspci -vv` shows L0s/L1 active; steady-state decode is device-resident |
| **`tt-kmd` module params** | `power_policy=Y`, `idle_power_down_grace_ms=5000`, `auto_reset_timeout=10`, `fw_logging=Y`, `fw_log_level=2` | **Do not touch** | — | 5 s idle grace already prevents power-state thrashing on restarts; `fw_log_level=2` is low-overhead; none cap decode throughput |

---

## 5. Test Plan (Run Once Card 0 Is Free)

Do **not** run while DeepSeek 2-card validation or the Qwen 32K rerun chain is active.

1. **Dry-run preflight (safe anytime, touches no cards):**
   ```bash
   /mnt/backup/lottolabs/start_lottolabs_stream_card0_v2.sh --dry-run
   ```
2. **Cold cache populate (Run 1):**
   ```bash
   /mnt/backup/lottolabs/start_lottolabs_stream_card0_v2.sh --profile static
   ```
   - Expected: `verify_v2.log` reports `ALL ACTIVE`, `startup ~640s`, `cache_files=0->~31528 (~3170 MiB)` on `/mnt/backup/lottolabs/jit-cache`, and `df -h /` stays flat (no 3.1 GiB overlay2 growth).
3. **Warm cache restart (Run 2):**
   Stop `qwen27b-native-api` (`docker rm -f qwen27b-native-api`) and re-run:
   ```bash
   /mnt/backup/lottolabs/start_lottolabs_stream_card0_v2.sh --profile static
   ```
   - Expected: **0 compiler invocations**, `startup ~369s (~6.2 min)` (**1.74x faster / ~42% shorter** vs 640.9 s), identical `cache_files`, and all improvements verified in `verify_v2.log`.
4. **Throughput & correctness check:**
   Run a 1-user and 4-user smoke request against `http://127.0.0.1:8000/v1/chat/completions` and verify single-user median remains ~61.5 tok/s (greedy bench ~40 tok/s) and 4-user throughput ~125 tok/s, with engine CPU ~18–21% (CQ sleep active).

## Pending 32K rerun handoff

The running handoff chain stored the v1 launcher path when it started, so the chain itself was left unchanged. That v1 path now execs `start_lottolabs_stream_card0_v2.sh --profile static`. Set `TINYTENS_USE_ORIGINAL_V1=1` only to use the original v1 behavior. The 32K stall watchdog relaunches v2 static directly. v2 mirrors verification output to the caller's launcher log as well as both verification files.
