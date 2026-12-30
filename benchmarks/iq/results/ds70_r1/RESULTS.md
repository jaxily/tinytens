# Standard benchmarks: DeepSeek-R1-Distill-Llama-70B on TinyTens

Real 80-layer **r5_cal (3.30 bpw)** model on **Tenstorrent P150a Card 0**. GSM8K is complete. MATH-500 is in progress, and HumanEval has not started. The overnight run is ongoing.

| Benchmark | Answered / planned | Correct | DeepSeek local | 95% Wilson CI | DeepSeek published | Llama-3.3-70B r5_cal local | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 117/117 | 105 | 89.7% | 82.9–94.0% | Not listed | Not yet evaluated | 2 |
| MATH-500 (incomplete) | 1/115 | 1 | 100.0% | 20.7–100.0% | 94.5% | Not yet evaluated | 0 |
| HumanEval (not started) | 0/96 | — | — | — | Not listed | 127/164 = 77.4% (70.5–83.2%) | 0 |

![DeepSeek GSM8K score](../../../../assets/chart-iq-ds70-r1.png)

## Reference and methodology

- The [DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948) reports DeepSeek-R1-Distill-Llama-70B at MATH-500 94.5%, GPQA Diamond 65.2%, LiveCodeBench 57.5% and AIME 2024 70.0%. It does not report GSM8K or HumanEval for this model. GPQA is not part of this run.
- DeepSeek evaluated with sampling (temperature 0.6, top-p 0.95) and a much longer generation limit. This run uses greedy decoding, like the local r5_cal run.
- Same frozen samples, seed 20261229, and same grader as [r5_cal](../../RESULTS.md). Order: GSM8K → MATH-500 → HumanEval.
- GSM8K and MATH grading uses exact final-answer match after stripping the DeepSeek think span.
- DeepSeek chat template; up to 4,096 new tokens and a 4,864-token context. The runner automatically rebalances to finish by 6:45 AM PT on December 30, 2026.
- The first 18 GSM8K answers came from a preliminary session with a 1,024-token limit. All 18 ended at EOS, so the longer greedy run would produce the same answers.
- Planned subset sizes were reduced from the initial allocation: GSM8K 119 → 117, MATH-500 119 → 115, HumanEval 99 → 96. See [plan.json](plan.json).
- Current session: device memory 29.12 GiB; only /dev/tenstorrent/0 open; Card 0 thermal trips 0.
- Truncated answers remain in the denominator and are scored on the generated text. Two GSM8K answers hit the 4,096-token limit.
- MATH-500 has only one answered item so far; that row is partial and is not a result.
- Launcher and restart supervisor: [benchmarks/iq/ds70](../../ds70/README.md).

Score from the repository root:

~~~bash
python3 benchmarks/iq/score_iq.py benchmarks/iq/results/ds70_r1
~~~
