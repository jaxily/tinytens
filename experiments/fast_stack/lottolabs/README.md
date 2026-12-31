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
