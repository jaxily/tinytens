# DeepSeek-R1-Distill-Llama-70B overnight IQ run on Card 0

These scripts run from ~/tinytens/out/ds70/iq on the test machine, separate from the Card 1 evaluation in ~/tinytens/out/iq-eval. Copy this directory's scripts there together with the frozen items.jsonl and manifest.json from ../, and build limit_compile.so from ../limit_compile.c.

- Order: GSM8K, MATH-500, HumanEval, using the same frozen samples as r5_cal.
- DeepSeek chat template, greedy decoding, up to 4,096 new tokens, 4,864-token context.
- Initial allocation: 120 GSM8K, 120 MATH-500 and 100 HumanEval items. The runner rebalances automatically to finish by 6:45 AM PT on December 30, 2026, restoring items from the frozen samples when there is spare time.
- Answers are appended to ~/tinytens/out/ds70/iq/ds/outputs.jsonl.
- The first 18 GSM8K answers were carried over from a preliminary run with a 1,024-token limit. All ended at EOS, so greedy decoding with the longer limit produces the same answers.
- watchdog_ds.py restarts ordinary crashes up to five times. It does not restart after thermal trips, accelerator faults, memory problems or unexpected access to Card 1. Create ds/PAUSE to stop at an item boundary; remove it before launching again.
- The five-task bakeoff is already complete and published in ../../local-vs-cloud/results/tinytens-ds70-r1-pilot/.

~~~bash
~/tinytens/out/ds70/iq/launch_ds.sh
~~~
