# Lottolabs arm A, full GPQA Diamond (198) vote@4: stall on Jan 1 and recovery watchdog

Scores only. No question text and no model outputs are included here.

## What happened
- The overnight run on Card 0 stopped at 71/198. The last question was written at 01:43:38 AM PT.
- At 01:43:38 AM PT the eval started question 72 (id `recRgabRzMaEoBRcM`) with its 4 samples.
- From 01:43:38 to 01:50:04 AM PT the engine decoded normally at about 110 tok/s total, with KV cache use rising steadily to 34.9%.
- At 01:50:14 AM PT generation throughput fell to 28.6 tok/s, and by 01:50:24 AM PT it was 0.0 tok/s. KV cache use stayed frozen at 35.2%, with 4 requests still marked running.
- The engine logged nothing after 01:50:24 AM PT: no error, no traceback. The API server kept answering `/metrics`.
- The eval's 1800 s request timeout fired, and the run logged "exited rc=1" at 02:13:39 AM PT.
- `dmesg` needs root, so it could not be read. `journalctl -k` showed no Tenstorrent messages.
- Card 0's firmware heartbeat kept advancing, and the card sat at full clock (1350) drawing about 53 W.
- The hang was not caused by running out of KV cache: usage was 35%, while earlier questions had reached about 50%. It came about 7 minutes into question 72, so it was not tied to hitting the 16K cap either. Question 70 had hit the cap on all 4 samples and still finished normally.
- Likely cause: the engine core or the device stalled in the middle of decoding question 72. The cause inside the engine is unknown because it logged nothing.

## Recovery
1. Stopped `qwen27b-native-api` cleanly. Card 0 was released.
2. Relaunched with `start_lottolabs_stream_card0.sh`. The load then hung before "Loading 64 transformer layers", at the same point the previous launch passed in about 7 s. It stayed stuck for about 13 minutes with the engine core spinning.
3. Stopped the container and reset Card 0 only (`tt-smi -r /dev/tenstorrent/0`). Card 1 and DeepSeek were not touched.
4. Relaunched. All 64 layers loaded normally, and the launcher verified that every improvement was active: streaming loader, chunked LM-head repack, streaming draft loader, draft-head fix path, CQ sleep hash allowance, patched lib md5 9c8bdb5efe24fd8740a0bdb126565c21, and TT_METAL_CQ_WAIT_SLEEP_US=50.
5. Resumed with `run_arm_a_all198.sh` from question 72 (71 already done). It is decoding at about 120 tok/s total with 4 requests running.

So the device was left wedged by the hang, even though the container stopped cleanly. A recovery therefore has to be ready to reset Card 0.

## Watchdog
`stall_watchdog.sh` runs detached on tens. It logs to `lottolabs_stream/watchdog/watchdog.log` and keeps its restart count in `watchdog/restarts`.

It triggers on either of these:
- `vllm:generation_tokens_total` from `/metrics` does not change for 600 s while `num_requests_running` is above 0 and the eval is running.
- The eval is not running, the run is incomplete, there is no PAUSE file, and the last "exited rc=" in run.log is non-zero.

On a trigger it:
1. Stops the stalled eval client.
2. Runs `docker stop` on `qwen27b-native-api`.
3. Resets `/dev/tenstorrent/0` only if Card 0 looks wedged: the container is still up, something still holds Card 0, or tt-smi fails.
4. Relaunches with the improvements-verifying launcher and waits until the server is ready.
5. Checks that the launcher logged ALL ACTIVE.
6. Resumes with `run_arm_a_all198.sh`, which skips completed questions.

Limits and safety:
- It allows at most 3 restarts, and logs each one with its reason.
- It exits when DeepSeek reaches 190, because Card 0 is then handed to DeepSeek. It also exits when the run reaches 198/198 or the eval exits rc=0.
- It never touches `/dev/tenstorrent/1` or DeepSeek's processes.
