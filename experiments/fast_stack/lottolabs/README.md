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
