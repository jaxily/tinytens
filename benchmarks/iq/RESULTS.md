# Standard benchmarks: Llama-3.3-70B-Instruct on TinyTens

Real 80-layer **r5_cal (3.30 bpw)** model on **Tenstorrent P150a Card 1**. Status at this checkpoint: **running**; updated 2026-12-30T01:05:29-08:00 (Pacific time). Incomplete rows are interim results.

Reference scores were verified against [Meta's Llama-3.3-70B-Instruct model card on Hugging Face](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct). Meta does not list GSM8K in its English benchmark table.

## Scores

| Benchmark | Answered / planned | Correct | Local accuracy | 95% Wilson CI | Meta BF16 | Truncated | Local decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| HumanEval | 164/164 | 127 | 77.4% | 70.5–83.2% | 88.4% | 0 | 14.48 |
| IFEval | 205/205 | 173 | 84.4% | 78.8–88.7% | 92.1% | 10 | 14.80 |
| GSM8K | 248/248 | 225 | 90.7% | 86.5–93.7% | Not listed | 1 | 15.13 |
| MMLU-Pro (incomplete) | 3/253 | 2 | 66.7% | 20.8–93.9% | 68.9% | 0 | 14.51 |
| MATH-500 (not started) | 0/175 | — | — | — | 77.0% | 0 | — |

![Local benchmark scores compared with Meta BF16](../../assets/chart-iq-r5cal.png)

## Scheduling and runtime

Order: HumanEval → IFEval → GSM8K → MMLU-Pro → MATH-500. The budget ends at approximately 7:00 AM PT on December 30, 2026. Initial sizes: 164, 250, 300, 300 and 200.

Subsets differ from initial sizes following throughput-based scheduling:

- IFEval: 250 → 205.
- GSM8K: 300 → 248.
- MMLU-Pro: 300 → 253.
- MATH-500: 200 → 175.

The full history is in [r5_cal/plan.json](r5_cal/plan.json).

Total answer time so far: 4.60 hours, excluding loading. Every answer is saved immediately; restarting skips saved answers.

- Session 1: 2026-12-29T20:02:58-08:00 to 2026-12-29T20:06:32-08:00; loading 141.5 s; device memory 28.26 GiB; peak host RSS 3.39 GiB; thermal trips 0 → 0.
- Session 2: 2026-12-29T20:09:40-08:00 to 2026-12-29T22:14:16-08:00; loading 830.6 s; device memory 28.26 GiB; peak host RSS 3.18 GiB; thermal trips 0 → 0.
- Session 3: 2026-12-29T22:15:09-08:00 to ongoing; loading 83.5 s; device memory 28.26 GiB; peak host RSS 3.42 GiB; thermal trips 0 → ongoing.
- Session 4: 2026-12-30T00:38:30-08:00 to ongoing; loading 151.9 s; device memory 28.26 GiB; peak host RSS 3.35 GiB; thermal trips 0 → ongoing.

Truncated answers remain in the denominator and are scored on the generated text.

DeepSeek-R1-Distill-Llama-70B packing completed; detected at 2026-12-29T22:14:16-08:00. This evaluation paused at an item boundary. DeepSeek was not evaluated here.

## IFEval details

| Metric | Passed | Rate | 95% Wilson CI |
|---|---:|---:|---:|
| Strict prompt | 173/205 | 84.4% | 78.8–88.7% |
| Loose prompt | 178/205 | 86.8% | 81.5–90.8% |
| Strict instruction | 274/307 | 89.3% | 85.3–92.2% |
| Loose instruction | 280/307 | 91.2% | 87.5–93.9% |

## MMLU-Pro details

Macro-average across evaluated categories: **66.7%**.

| Category | Correct | Total |
|---|---:|---:|
| engineering | 0 | 1 |
| math | 1 | 1 |
| physics | 1 | 1 |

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
