# Standard benchmarks: DeepSeek-R1-Distill-Llama-70B on TinyTens

Real 80-layer **r5_cal (3.30 bpw)** model on **Tenstorrent P150a Card 0**. Interim checkpoint; the run is ongoing overnight.

| Benchmark | Answered / planned | Correct | DeepSeek local | 95% Wilson CI | DeepSeek published | Llama-3.3-70B r5_cal local | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K (incomplete) | 19/119 | 19 | 100.0% | 83.2–100.0% | Not listed | Not yet evaluated | 0 |
| MATH-500 (not started) | 0/119 | — | — | — | 94.5% | Not yet evaluated | 0 |
| HumanEval (not started) | 0/99 | — | — | — | Not listed | 127/164 = 77.4% (70.5–83.2%) | 0 |

![DeepSeek interim benchmark scores](../../../../assets/chart-iq-ds70-r1.png)

## Reference and methodology

- The [DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948) reports DeepSeek-R1-Distill-Llama-70B at MATH-500 94.5%, GPQA Diamond 65.2%, LiveCodeBench 57.5% and AIME 2024 70.0%. It does not report GSM8K or HumanEval for this model. GPQA is not part of this run.
- DeepSeek evaluated with sampling (temperature 0.6, top-p 0.95) and a much longer generation limit. This run uses greedy decoding, like the local r5_cal run.
- Same frozen samples, seed 20261229, and same grader as [r5_cal](../../RESULTS.md). Order: GSM8K → MATH-500 → HumanEval.
- DeepSeek chat template; up to 4,096 new tokens and a 4,864-token context. The runner automatically rebalances to finish by 6:45 AM PT on December 30, 2026.
- The first 18 GSM8K answers came from a preliminary session with a 1,024-token limit. All 18 ended at EOS, so the longer greedy run would produce the same answers.
- Current session: device memory 29.12 GiB; only /dev/tenstorrent/0 open; Card 0 thermal trips 0.
- The initial GSM8K scores are from a small prefix and should not be treated as a final result.
- Launcher and restart supervisor: [benchmarks/iq/ds70](../../ds70/README.md).

Score from the repository root:

~~~bash
python3 benchmarks/iq/score_iq.py benchmarks/iq/results/ds70_r1
~~~
