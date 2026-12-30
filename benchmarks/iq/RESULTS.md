# Standard benchmarks: Llama-3.3-70B-Instruct on TinyTens

Real 80-layer **r5_cal (3.30 bpw)** model on **Tenstorrent P150a Card 1**. Status at this checkpoint: **loading**; updated 2026-12-29T20:09:41-08:00 (Pacific time). Incomplete rows are interim results.

Reference scores were verified against [Meta's Llama-3.3-70B-Instruct model card on Hugging Face](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct). Meta does not list GSM8K in its English benchmark table.

## Scores

| Benchmark | Answered / planned | Correct | Local accuracy | 95% Wilson CI | Meta BF16 | Truncated | Local decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| HumanEval (incomplete) | 2/164 | 2 | 100.0% | 34.2–100.0% | 88.4% | 0 | 14.14 |
| IFEval (not started) | 0/250 | — | — | — | 92.1% | 0 | — |
| GSM8K (not started) | 0/300 | — | — | — | Not listed | 0 | — |
| MMLU-Pro (not started) | 0/300 | — | — | — | 68.9% | 0 | — |
| MATH-500 (not started) | 0/200 | — | — | — | 77.0% | 0 | — |

![Local benchmark scores compared with Meta BF16](../../assets/chart-iq-r5cal.png)

## Scheduling and runtime

Order: HumanEval → IFEval → GSM8K → MMLU-Pro → MATH-500. The budget ends at approximately 7:00 AM PT on December 30, 2026. Initial sizes: 164, 250, 300, 300 and 200.

An initial throughput-based reduction was reversed after revising the scheduler; all original items are currently active.


The full history is in [r5_cal/plan.json](r5_cal/plan.json).

Total answer time so far: 0.02 hours, excluding loading. Every answer is saved immediately; restarting skips saved answers.

- Session 1: 2026-12-29T20:02:58-08:00 to 2026-12-29T20:06:32-08:00; loading 141.5 s; device memory 28.26 GiB; peak host RSS 3.39 GiB; thermal trips 0 → 0.
- Session 2: 2026-12-29T20:09:40-08:00 to ongoing; peak host RSS 0.86 GiB; thermal trips 0 → ongoing.

Truncated answers remain in the denominator and are scored on the generated text.

## Methodology

- Fixed seed: **20261229**. Dataset revisions, file hashes and exact IDs: [manifest.json](manifest.json). Frozen prompts and reference data: [items.jsonl](items.jsonl). Active subsets after any time-based reduction: [r5_cal/plan.json](r5_cal/plan.json).
- MMLU-Pro is balanced across 14 categories and interleaved, keeping shortened prefixes balanced.
- Each item uses an independent chat with the model's own chat template. Greedy decoding, up to 1,024 new tokens, 2,048-token context. Every selected prompt fits.
- **HumanEval:** pass@1. Extracted code runs against official tests in a Linux bubblewrap sandbox without network access and with a 10-second timeout.
- **IFEval:** official [Google IFEval checks](https://github.com/google-research/google-research/tree/master/instruction_following_eval). Main score is strict prompt-level accuracy.
- **GSM8K:** numeric equality of the final answer, preferring the requested final-answer line and otherwise using the last number.
- **MMLU-Pro:** zero-shot chain of thought followed by extraction of the final answer letter. Meta reports **5-shot** macro-average accuracy.
- **MATH-500:** extracts the last complete boxed answer; compares normalized LaTeX and then mathematical equivalence using Math-Verify. Meta reports MATH with a sympy intersection score and does not specify that it used MATH-500.
- Confidence intervals capture sampling uncertainty only. Prompting, subsets and grading differ from Meta's evaluation, so these results are indicative rather than a controlled measurement of compression loss.
- Runtime limits: nice 10, two OpenMP/PyTorch threads, maximum two concurrent build processes.

## Files and reproduction

- [r5_cal/outputs.jsonl](r5_cal/outputs.jsonl): raw answers and timings.
- [r5_cal/scores.jsonl](r5_cal/scores.jsonl), [r5_cal/summary.json](r5_cal/summary.json): grades and aggregates.
- [r5_cal/run.json](r5_cal/run.json): sessions and resource usage.

Copy `run_iq.py`, `supervise_iq.py`, `items.jsonl`, `manifest.json` and `limit_compile.c` into `~/tinytens/out/iq-eval/` on the test machine. Repeating a command resumes that model's saved progress. Pass `--plan-file /absolute/path/to/plan.json` to reuse the same active subsets for another model.

```bash
cd ~/tinytens/out/iq-eval
gcc -shared -fPIC -o limit_compile.so limit_compile.c -ldl -pthread
/home/jake/tt-metal/python_env/bin/python supervise_iq.py r5
# For another model:
# /home/jake/tt-metal/python_env/bin/python supervise_iq.py r6 --plan-file /home/jake/tinytens/out/iq-eval/r5/plan.json --no-shrink --deadline 2099-01-01T00:00:00-08:00
# Create r5/PAUSE to stop at an item boundary; remove it before resuming.
```

Score on Linux with bubblewrap installed, from the repository root:

```bash
python3 -m pip install numpy sympy math-verify nltk langdetect immutabledict absl-py
python3 -m nltk.downloader punkt punkt_tab
python3 benchmarks/iq/score_iq.py benchmarks/iq/r5_cal
```

Official IFEval code is vendored unchanged; see [license](instruction_following_eval/LICENSE) and [upstream revision](instruction_following_eval/UPSTREAM_COMMIT).
