# Inkling 2 Mini on Card 1 (TEN-32 setup)

Port: `jannisai/inkling-2-mini-p150` (tt-model container bundle, vLLM 0.26.0, image
`tt-model/inkling-2-mini-p150:c3a51c0bb954`), default profile: one P150, 1,048,576-token context,
16 sequences, DSpark speculative decoding (7 drafts). Weights
`jannisai/Inkling-2-Mini-BFP4-BFP8-P150A` @ `d8dae6cf` (19.58 GB) in `/mnt/backup/inkling/hf`.

Why this port: Raahem Nabeel's `raahemnabeel/inkling-2-mini` serves the unmodified checkpoint, but on one
P150 its profiles cap context at 32,768 (with speculation) or 57,344 (p150-long, no speculation), and its
GPQA evals used a 65,536-token output budget. Inkling reasons for 10,000-50,000 tokens on hard questions,
so those caps would truncate. The jannisai bundle keeps a 1M-token context on one P150a and reports
89.2 tok/s single-user. Its experts are BFP4 for layers 0-21 and BFP8 for layers 22-23, so quantization
may cost some accuracy. Lottolabs' P150 bundle needs about 36 GB of weights plus about 10 GB of caches,
more than the free space on /mnt/backup. Xylolabs' bundle does 4.99 tok/s with a 1,280-token context.

## Files (on tens in /mnt/backup/inkling)
- `dl_weights.py`: single-stream, 40 MB/s capped, resumable, sha256-verified download into an HF cache on /mnt/backup.
- `cqsleep/build_cqsleep_lib.sh`: rebuilds libtt_metal.so for this image with the CQ wait sleep patch
  (port of jaxily tt-metal 0d65228bdbd). Relink of unchanged objects matches the shipped lib (md5 5968635b...);
  patched lib md5 ce8899ed3ce5992a72712647ff7de2f6.
- `start_inkling_card1.sh`: Card 1 only launcher (tt-model `--device-id 1`, host port 8011), refuses without
  `~/tinytens/out/card1_free.flag`, keeps caches on /mnt/backup, applies and verifies the CQ sleep fix,
  runs under the 10 GiB host RAM guard.
- `queue_inkling_card1.sh`: waits for the flag, launches, smoke test, speed bench, GPQA vote@2, watchdog.
- `bench_inkling.py`: single-user decode tok/s and 4-concurrent aggregate tok/s.
- `run_gpqa_inkling.py`, `run_gpqa_vote2.sh`: GPQA Diamond all 198, vote@2, seed base 20261230,
  temperature 1.0, reasoning_effort high (0.9), max_tokens 65536, chat completions.
- `stall_watchdog_card1.sh`: restarts on a 10 min token stall or non-zero eval exit, max 3; Card 1 only.

## Improvements
| Improvement | Status |
| --- | --- |
| CQ wait sleep (TT_METAL_CQ_WAIT_SLEEP_US=50) | Applied: image tt-metal 978f93b busy-waits (yield / spin) in system_memory_manager.cpp. Verified at launch by mounted lib md5 and env; container stopped if missing. |
| Streaming / low-RSS loader hook | Not applicable: Qwen/Lottolabs-specific hook; this port reads its own native tensorbin pack. RAM guard watches host memory. |
| Chunked LM-head / draft-head repack | Not applicable: Lottolabs Qwen loader patch. |
| DFlash draft-head tile fix | Not applicable: Inkling uses its checkpoint's DSpark drafter. |
| Compiled kernel cache | Already persisted by the bundle (TT_METAL_CACHE, TT_CACHE_PATH), redirected to /mnt/backup. |
