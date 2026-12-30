# Standard benchmarks: Llama-3.3-70B-Instruct on TinyTens

Real 80-layer **r5_cal (3.30 bpw)** model on **Tenstorrent P150a Card 1**. Status at this checkpoint: **completed**; updated 2026-12-30T06:36:19-08:00 (Pacific time). Incomplete rows are interim results.

Reference scores were verified against [Meta's Llama-3.3-70B-Instruct model card on Hugging Face](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct). Meta does not list GSM8K in its English benchmark table.

**Cloud comparison:** [GPT-6.2 Sol Medium on the same benchmark items](../../../local-vs-cloud/results/gpt-6.2-sol-medium-iq/RESULTS.md) (GPQA Diamond partial). <!-- gpt-6.2-sol-iq-link -->

## Scores

| Benchmark | Answered / planned | Correct | Local accuracy | 95% Wilson CI | Meta BF16 | Truncated | Local decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| HumanEval | 164/164 | 127 | 77.4% | 70.5–83.2% | 88.4% | 0 | 14.48 |
| IFEval | 205/205 | 173 | 84.4% | 78.8–88.7% | 92.1% | 10 | 14.80 |
| GSM8K | 248/248 | 225 | 90.7% | 86.5–93.7% | Not listed | 1 | 15.13 |
| MMLU-Pro | 255/255 | 148 | 58.0% | 51.9–63.9% | 68.9% | 13 | 14.55 |
| MATH-500 | 173/173 | 102 | 59.0% | 51.5–66.0% | 77.0% | 27 | 14.70 |
| GPQA Diamond | 198/198 | 60 | 30.3% | 24.3–37.0% | 50.5% | 14 | 14.42 |

![Local benchmark scores compared with Meta BF16](../../../../assets/chart-iq-r5cal.png)

## Scheduling and runtime

Order: HumanEval → IFEval → GSM8K → MMLU-Pro → MATH-500. The budget ends at approximately 7:00 AM PT on December 30, 2026. Initial sizes: 164, 250, 300, 300 and 200.

Subsets differ from initial sizes following throughput-based scheduling:

- IFEval: 250 → 205.
- GSM8K: 300 → 248.
- MMLU-Pro: 300 → 255.
- MATH-500: 200 → 173.

The full history is in [r5_cal/plan.json](plan.json).

Total answer time so far: 10.09 hours, excluding loading. Every answer is saved immediately; restarting skips saved answers.

- Session 1: 2026-12-29T20:02:58-08:00 to 2026-12-29T20:06:32-08:00; loading 141.5 s; device memory 28.26 GiB; peak host RSS 3.39 GiB; thermal trips 0 → 0.
- Session 2: 2026-12-29T20:09:40-08:00 to 2026-12-29T22:14:16-08:00; loading 830.6 s; device memory 28.26 GiB; peak host RSS 3.18 GiB; thermal trips 0 → 0.
- Session 3: 2026-12-29T22:15:09-08:00 to ongoing; loading 83.5 s; device memory 28.26 GiB; peak host RSS 3.42 GiB; thermal trips 0 → ongoing.
- Session 4: 2026-12-30T00:38:30-08:00 to 2026-12-30T06:36:19-08:00; loading 151.9 s; device memory 28.26 GiB; peak host RSS 3.35 GiB; thermal trips 0 → 0.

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

Macro-average across evaluated categories: **58.2%**.

| Category | Correct | Total |
|---|---:|---:|
| biology | 16 | 18 |
| business | 10 | 18 |
| chemistry | 9 | 18 |
| computer science | 12 | 18 |
| economics | 15 | 18 |
| engineering | 4 | 19 |
| health | 12 | 18 |
| history | 10 | 18 |
| law | 4 | 18 |
| math | 11 | 19 |
| other | 10 | 18 |
| philosophy | 11 | 18 |
| physics | 9 | 19 |
| psychology | 15 | 18 |

## Methodology

- Fixed seed: **20261229**. Dataset revisions, file hashes and exact IDs: [manifest.json](../../manifest.json). Frozen prompts and reference data: [items.jsonl](../../items.jsonl). Active subsets after any time-based reduction: [r5_cal/plan.json](plan.json).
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

- [r5_cal/outputs.jsonl](outputs.jsonl): raw answers and timings.
- [r5_cal/scores.jsonl](scores.jsonl), [r5_cal/summary.json](summary.json): grades and aggregates.
- [r5_cal/run.json](run.json): sessions and resource usage.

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
python3 benchmarks/iq/score_iq.py benchmarks/iq/results/r5_cal
```

Official IFEval code is vendored unchanged; see [license](../../instruction_following_eval/LICENSE) and [upstream revision](../../instruction_following_eval/UPSTREAM_COMMIT).

<!-- gpqa-diamond:start -->
## GPQA Diamond

Status: **complete**, 198/198 questions on **Card 1**. Local accuracy **30.3%** (60/198), 95% Wilson CI **24.3–37.0%**.
Truncated answers: **14**; answers without an extracted choice: **14**; prompts with a reduced generation budget: **0**.

| GPQA Diamond comparison | Accuracy |
|---|---:|
| Local 3.3-bit model | 30.3% |
| Llama-3.3-70B BF16 (Meta) | 50.5% |
| DeepSeek-R1-Distill-Llama-70B (DeepSeek paper) | 65.2% |
| GPT-6.2 Sol (OpenAI system card) | 96.0% |
| GPT-6.2 Sol (Epoch AI) | 96.2% |

Random guessing gives 25%. Published reference scores use their authors' evaluation settings.

| Domain | Correct | Accuracy |
|---|---:|---:|
| Biology | 9/19 | 47.4% |
| Chemistry | 26/93 | 28.0% |
| Physics | 25/86 | 29.1% |

- Dataset: [GPQA authors' official release](https://github.com/idavidrein/gpqa), all 198 Diamond questions. Answer options shuffled with fixed seed **20261230**.
- Zero-shot chain of thought, greedy decoding, up to **1,024 new tokens**, **4,096-token context**.
- Letter-match scoring. Truncated answers remain in the denominator.
- Runtime: 1 session(s); observed devices: /dev/tenstorrent/1; peak monitored host RSS 3324 MiB; Card 1 thermal trips at latest recorded check: 0; monitor stops: none.
- [Grades](gpqa_diamond_scores.jsonl), [summary](gpqa_diamond_summary.json), [run details](gpqa_diamond_run.json), [harness](../../gpqa/README.md). Questions and free-form responses are kept local at the dataset authors' request to avoid benchmark leakage.
<!-- gpqa-diamond:end -->
