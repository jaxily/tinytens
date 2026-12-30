# Standard benchmarks: DeepSeek-R1-Distill-Llama-70B on TinyTens

Real 80-layer **r5_cal (3.30 bpw)** model on **Tenstorrent P150a Card 0**. GSM8K and MATH-500 are complete. HumanEval is in progress. The overnight run is ongoing.

| Benchmark | Answered / planned | Correct | DeepSeek local | 95% Wilson CI | DeepSeek published | Llama-3.3-70B r5_cal local | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 117/117 | 105 | 89.7% | 82.9–94.0% | Not listed | 225/248 = 90.7% (86.5–93.7%) | 2 |
| MATH-500 | 74/74 | 44 | 59.5% | 48.1–69.9% | 94.5% | In progress | 29 |
| HumanEval (incomplete) | 5/51 | — | — | — | Not listed | 127/164 = 77.4% (70.5–83.2%) | 1 |

![DeepSeek GSM8K and MATH-500 scores](../../../../assets/chart-iq-ds70-r1.png)

## Reference and methodology

- The [DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948) reports DeepSeek-R1-Distill-Llama-70B at MATH-500 94.5%, GPQA Diamond 65.2%, LiveCodeBench 57.5% and AIME 2024 70.0%. It does not report GSM8K or HumanEval for this model. GPQA is not part of this run.
- DeepSeek evaluated with sampling (temperature 0.6, top-p 0.95) and a much longer generation limit. This run uses greedy decoding, like the local r5_cal run.
- Same frozen samples, seed 20261229, and same grader as [r5_cal](../../RESULTS.md). Order: GSM8K → MATH-500 → HumanEval.
- GSM8K and MATH grading uses exact final-answer match after stripping the DeepSeek think span.
- DeepSeek chat template; up to 4,096 new tokens and a 4,864-token context. The runner automatically rebalances to finish by 6:45 AM PT on December 30, 2026.
- The first 18 GSM8K answers came from a preliminary session with a 1,024-token limit. All 18 ended at EOS, so the longer greedy run would produce the same answers.
- Planned subset sizes were reduced from the initial allocation: GSM8K 119 → 117, MATH-500 119 → 74, HumanEval 99 → 51. See [plan.json](plan.json).
- Current session: only /dev/tenstorrent/0 open; Card 0 thermal trips 0.
- Truncated answers remain in the denominator and are scored on the generated text. Two GSM8K answers and 29 MATH-500 answers hit the 4,096-token limit.
- Of the 45 MATH-500 answers that ended at EOS, 44 matched. None of the 29 truncated MATH-500 answers had a boxed final answer after the think span. Three of those truncated answers did contain a boxed answer inside the think span; after stripping that span they are scored incorrect.
- HumanEval has 5 of 51 planned items answered. That row is partial and is not a result.
- Launcher and restart supervisor: [benchmarks/iq/ds70](../../ds70/README.md).

Score from the repository root:

~~~bash
python3 benchmarks/iq/score_iq.py benchmarks/iq/results/ds70_r1
~~~

The repository scorer does not strip the think span. Re-scoring these raw outputs without stripping counts three truncated MATH-500 answers as correct from a boxed answer inside the think span (47/74 instead of 44/74). The published MATH-500 score uses the stripped text.
