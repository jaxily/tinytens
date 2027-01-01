# Qwen3.8-27B roadmap analysis (Jan 1, 2027)

Scores and timings only. No GPQA question text or model outputs are included.

- vote@k: mean over every subset of the 4 stored samples per question; ties go to the earliest sample.
  vote@1 148.5, vote@2 152.33, vote@3 153.75, vote@4 153 (of 198).
- Truncation: 66/792 answers hit the 16K cap; 19 of 45 vote misses had at least one capped answer.
  Ceiling if all 19 became correct: 172/198. Estimate if capped answers finished like average finished answers: ~165.8/198.
- Decode: 1 request ~78.9 ms per speculative round, ~4.58 tokens per round, ~58 tok/s derived.
- Startup of last launch: 640.9 s; 650 kernel compiler invocations (kernel cache not persisted across container removal).
