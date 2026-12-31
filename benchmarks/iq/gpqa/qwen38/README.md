# Qwen3.8-27B GPQA Diamond on Card 0

Runs the same 198 frozen GPQA Diamond questions as the Card 1 harness (official idavidrein/gpqa release, seed-20261230 option shuffle, same answer extraction and grader) on the resident traced Qwen3.8-27B decoder on Card 0 (TT_VISIBLE_DEVICES=0), using Qwen's chat template. The runner refuses to start unless TT_VISIBLE_DEVICES=0, refuses if another process holds Card 0, and aborts if it opens /dev/tenstorrent/1.

Question text and free-form responses stay in the local output directory and are not committed.

## Files

- run_qwen38_gpqa.py: resumable greedy runner. --mode is one of think_xhigh, think_medium, think_low, nothink. --tokens is the maximum number of new tokens, --max-len the context size. --limit-n or --ids selects a pilot subset. Completed answers are appended to outputs.jsonl and fsynced, so a restart continues with the remaining questions. Records think_closed_at, the token index of the end-of-thinking token.
- score_qwen38_gpqa.py: the Card 1 grader. In thinking modes only the text after the last closing think tag is graded; an unfinished trace counts as unparsed. Truncated and unparsed answers stay in the denominator.
- watchdog_qwen38.py: detached watchdog. Restarts the runner after ordinary crashes (up to 5 times). Stops and latches on accelerator faults, a Card 0 thermal trip, Card 0 ASIC temperature at or above 85 C, runner RSS above 6 GiB, available RAM below 4 GiB, or unexpected Card 1 access. On a stop it sends SIGTERM, which the runner treats as "finish the current question", and waits up to 30 minutes before killing it.

## Pilot (first 5 questions, flash-decode attention)

| Mode | Correct | Output tokens | Seconds | Decode tok/s | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| nothink | 5/5 | 8,800 | 1,063 | 9.27 | 0 |
| think_medium | 5/5 | 6,570 | 821 | 9.28 | 0 |

think_medium was chosen for the full run: same pilot accuracy, fewer tokens and less time, and thinking is preferred for GPQA. Budget: 8,192 new tokens, 12,288-token context.

## Launch

    cd ~/tinytens/out/gpqa-eval/qwen38
    nohup setsid python -u watchdog_qwen38.py --mode think_medium --tokens 8192 --max-len 12288 --out-dir full_think_medium > watchdog.log 2>&1 < /dev/null &

Create PAUSE in the output directory to pause at the next question boundary.

## Full results (think_medium)

Completed on **Card 0** from Dec 30, 2026, 10:47 AM PT to Dec 31, 2026, 8:50 AM PT. Greedy decoding, up to 8,192 new tokens, 12,288-token context.

| Metric | Result |
| --- | ---: |
| Score | 147/198 = 74.2% |
| 95% Wilson CI | 67.7–79.8% |
| Mean decode throughput | 9.25 tok/s |
| Total time | 22.05 hours |
| Truncated answers | 28/198 (14.1%) |
| Unparsed answers | 28/198 (14.1%) |

Throughput is total decode steps divided by total decode time. Total time is the watchdog's wall-clock time for the run. Truncated and unparsed answers remain in the denominator.

| GPQA Diamond comparison | Accuracy | Local Qwen3.8-27B relative to this score |
| --- | ---: | ---: |
| Local Qwen3.8-27B (5.5 bpw) | 74.2% | — |
| [Local Llama-3.3-70B r5_cal](../../results/r5_cal/RESULTS.md) | 30.3% (60/198) | 2.45× |
| [Local DeepSeek-R1-Distill-Llama-70B](../../results/ds70_r1/RESULTS.md) | 22.7% (45/198) | 3.27× |
| Llama-3.3-70B BF16 (Meta) | 50.5% | 1.47× |
| GPT-6.2 Sol (OpenAI system card) | 96.0% | 0.77× (22.7% lower) |

Published reference scores use their authors' evaluation settings.
