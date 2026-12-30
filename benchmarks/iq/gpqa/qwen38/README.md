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
