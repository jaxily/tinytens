# TinyTens DeepSeek-R1-Distill-Llama-70B local pilot: r5_cal, 3.30 bpw

Real 80-layer DeepSeek-R1-Distill-Llama-70B on Tenstorrent Blackhole P150a **Card 0**, compared with the recorded [GPT-6.2 Sol Medium pilot](../gpt-6.2-sol-medium-pilot/RESULTS.md) and the earlier Llama-3.3-70B pilots ([r5_cal](../tinytens-70b-r5cal-pilot/RESULTS.md), [r6_70b](../tinytens-70b-r6-pilot/RESULTS.md)). DeepSeek fully passed **2/5** tasks, the same as Llama-3.3-70B r5_cal (**2/5**) and r6_70b (**2/5**); GPT-6.2 Sol Medium fully passed **5/5**. These are standalone, single-attempt pilot tasks without tools, Graphify or GrokBot orchestration.

## Prompt provenance

The prompts are the same reconstructed prompts used for the r5_cal and r6_70b pilots ([prompts.json](prompts.json), SHA-256 `127ea74a…06eea`). **The original prompts sent to GPT-6.2 Sol Medium are not recorded in the repository**, so this is not a strictly identical-prompt comparison with the cloud model.

## Run setup

- Started 2026-12-29T22:38:46-0800; ended 2026-12-29T22:55:53-0800 (Pacific time). Runtime base commit: [ca676eb](https://github.com/jaxily/tinytens/commit/ca676eb).
- Weights: `weights/ds70_real`, `deepseek-ai/DeepSeek-R1-Distill-Llama-70B`, `r5_cal` at 3.30 bpw, 80 layers.
- DeepSeek's own chat template was used, which ends the prompt with `<｜Assistant｜><think>`, and no custom system prompt. Greedy decoding, up to **4,096** new tokens, stopping at EOS; 4,608-token BF16 KV cache. The earlier Llama pilots allowed 1,024 new tokens.
- Loading and warmup: **58.4 s**, excluded from per-task times. Card 0 uses PCIe Gen5 x16.
- Device memory: **29.04 GiB** of 31.58 GiB; peak host RSS: **3.19 GiB**. The runner opened only `/dev/tenstorrent/0`.
- Card 0 thermal trips: 0 before, 0 after. Status: **completed**. Supervisor minimum available host RAM: 19,838 MiB.
- Resource limits: `nice -n 10`, two OpenMP/PyTorch threads, and a limiter allowing at most two concurrent build processes. The overnight r5_cal IQ evaluation ran concurrently on Card 1 and was not touched.

DeepSeek-R1 distills write a reasoning trace before `</think>` and then the final answer. Code and JSON checks were run on the final answer after `</think>` ([outputs_final_answer.json](outputs_final_answer.json), [evaluation.json](evaluation.json)). Scoring the raw output instead fails the JSON task, because the reasoning also contains a JSON draft and the extractor spans both objects ([evaluation_raw_output.json](evaluation_raw_output.json)).

## Scorecard

| Task | DeepSeek-R1-Distill-Llama-70B | Llama-3.3-70B r5_cal | Llama-3.3-70B r6_70b | GPT-6.2 Sol Medium | Decode tok/s | TTFT | Time to answer | Output tokens |
|---|---|---|---|---|---:|---:|---:|---:|
| Coding: merge_intervals | **Fail (truncated in reasoning)** | **Fail (13/19 tests)** | **Fail (16/19 tests)** | **Pass (19/19 tests)** | 11.93 | 8.26 s | 352.82 s | 4096 (length) |
| Debugging: mutable-default add_item | **Pass (6/6 tests)** | **Pass (6/6 tests)** | **Pass (6/6 tests)** | **Pass (6/6 tests)** | 14.00 | 4.95 s | 117.10 s | 1563 (eos) |
| Mathematical reasoning: Server A/B electricity and tok/s | **Fail (unit errors, truncated)** | **Partial (truncated)** | **Partial (truncated, errors)** | **Pass** | 11.96 | 6.88 s | 350.67 s | 4096 (length) |
| Structured extraction: property NOI | **Pass (7/7 fields)** | **Pass (7/7 fields)** | **Pass (7/7 fields)** | **Pass (7/7 fields)** | 14.78 | 8.95 s | 52.99 s | 648 (eos) |
| AI system architecture: dual P150a + Graphify + GrokBot | **Partial (generic)** | **Partial (generic)** | **Partial (generic)** | **Pass** | 14.24 | 7.47 s | 93.88 s | 1225 (eos) |

Aggregate decode: **12.54 tok/s** (lower than the 15.5 tok/s short-context rate because attention slows as the context grows toward 4,000 tokens). All five answers: **967.5 s**, 11,628 output tokens. Including loading and warmup: 1,034.0 s.

## Answer notes

- **merge_intervals:** the model spent all 4,096 tokens reasoning and never emitted `</think>`. Its reasoning contains an unfenced draft of `merge_intervals` with validation and merging logic, followed by manual test walkthroughs, but no final answer. Scored as a failure because no final implementation was delivered.
- **add_item:** correct explanation of mutable default arguments, the `None`-based fix that preserves a caller-supplied list, and regression tests. 6/6 checks passed.
- **Server math:** it closed `</think>` and began a final answer, then repeated the per-server calculations and hit 4,096 tokens. The final answer gives daily electricity as 10,800 kWh and 4,800 kWh (correct: 10.8 and 4.8 kWh) and energy per token as about 3,780 J (correct: 3.75 J). Daily tokens (10,368,000 and 6,912,000) are correct. No efficiency comparison was produced.
- **Property NOI:** the final answer is a JSON code fence with exactly the seven requested keys and correct values, including `unlevered_yield_pct` 8.
- **Architecture:** a generic overview of TinyTens, the two cards, GrokBot, Graphify and cloud fallback, with cost and reliability metrics. It lacks a concrete coding workflow, automated tests and cost per successful task.

## Limitations

- One attempt per task on five small pilot tasks cannot establish general parity.
- Greedy decoding is not DeepSeek's recommended sampling (temperature 0.6, top-p 0.95); it matches the greedy decoding used for the Llama pilots.
- Two answers hit the 4,096-token cap, so a longer cap might change those two results.
- Architecture was assessed qualitatively. Power, energy and cost were not measured.

## Files and reproduction

- [outputs.json](outputs.json): verbatim prompts, formatted prompts, full outputs including reasoning, token IDs and timings.
- [outputs_final_answer.json](outputs_final_answer.json): the same records with `output` reduced to the text after `</think>`.
- [evaluation.json](evaluation.json), [evaluation_raw_output.json](evaluation_raw_output.json): automated checks.
- [metadata.json](metadata.json), [tasks.jsonl](tasks.jsonl), [monitor.json](monitor.json): run and resource metadata.
- [run_pilot.py](run_pilot.py), [supervise.py](supervise.py): Card 0 runner and supervisor.

```bash
cd ~/tinytens/out/ds70/pilot
/home/jake/tt-metal/python_env/bin/python supervise.py ds
```
