# TinyTens Local vs Cloud Agent Bake-off

Status: planned, no benchmark results implied. Owner: GrokBot / TinyTens maintainers.
Protocol v1.0 (2026-12-29).

## Executive objective

Determine whether TinyTens + Graphify + GrokBot on one or two P150a cards and, later, QuietBox 2 can deliver comparable repository-task quality to GPT-6.2 Sol (Medium reasoning), with better throughput and cost per successful task. An H100 comparison is a separate, controlled hardware experiment, not an inference from RAM capacity or a claim of superiority.

Primary hypothesis: local 70B + Graphify reaches at least 80% of cloud absolute pass rate (ratio, not percentage points) at lower measured cost per passed task. Stretch: 90% and comparable or better passed tasks/hour. No claim until evaluated. For 80% cloud pass rate, the 80%-relative target is 64% local pass rate. Report absolute rates and confidence intervals as well.

## Experiment matrix

| ID | Model / runtime | Retrieval | Hardware |
|---|---|---|---|
| C0 | GPT-6.2 Sol, Medium | normal bounded file discovery | cloud |
| C1 | GPT-6.2 Sol, Medium | Graphify | cloud |
| L8 | real 8B, pin checkpoint and recipe | normal | 1 P150a |
| L8G | same checkpoint/recipe | Graphify | 1 P150a |
| L32 | real 27–32B candidate | normal | 1–2 P150a |
| L32G | same checkpoint/recipe | Graphify | same |
| L70 | real Llama-3.3-70B TinyTens, pin recipe | normal | 1 P150a if validated |
| L70G | same checkpoint/recipe | Graphify | same |
| L70B4/G | same original 70B model, BFP4 | normal / Graphify (separate rows) | 2 P150a |
| L70X2G | two validated 70B independent agents | Graphify | 2 P150a |
| Q120/G | real 120B candidate | normal / Graphify (separate rows) | QuietBox 2 |
| Q235/G | real 235B candidate | normal / Graphify (separate rows) | QuietBox 2 when validated |
| H100 | same model and precision where feasible | normal / Graphify (separate rows) | actual rented/owned H100 |

Minimum first comparison: C0, C1, L70, L70G, L70B4/G. Start with L8 if 70B is not ready. Do not publish a model-quality score for synthetic weights or incomplete checkpoint runs. Use identical GrokBot orchestration, tools, budgets, prompts, timeouts and tests across matched single-agent arms where supported. If cloud uses ChatGPT UI instead of the same harness, label it a distinct UI arm, disclose tool availability and token/latency limitations, and never invent an API model ID. Record the displayed model label and reasoning setting at run time; exact cloud version can be opaque. Multi-agent throughput is a separate experiment from single-agent quality.

## Frozen task suite

GrokBot prepares 5 pilot tasks (excluded from score), then freezes 50 independently authored, held-out tasks, ideally across public repos with permission and realistic representative workflows: 10 bug fixes, 10 features, 10 refactors, 10 diagnostics/root-cause analyses, 10 cross-file integration/test tasks. Use varied difficulty and repository sizes. Prefer reproducible tasks built from untouched snapshots; do not expose known fixes, hidden tests, expected patches or future history to solvers. Use fresh isolated worktrees, pin base SHAs, dependencies, fixtures, test commands, network policy and scoring before any scored runs. Do not select tasks based on model performance. Where practical use at least three runs per task/arm, same task order randomized per run, fresh context, no access to prior answers; report first attempt separately from retries. A pilot can be run once per arm but cannot support a definitive claim.

For each task create a manifest entry:
- task_id, category, difficulty, public repo URL, base commit SHA, task_prompt, permitted paths/tools, limits, visible tests, hidden acceptance-test identifier/hash, grading rubric, task/context bundle SHA-256.
- Fixed budget initially: 30 minutes wall clock, max 20 tool calls, max 3 test attempts, max 24k supplied context tokens and 8k generated tokens where observable. Same limits per paired comparison; use deterministic seeds/settings where supported. If platform cannot enforce/observe a limit, record null and compare separately.
- Graphify mode: build graph from base SHA only; first query at budget 1000, at most four further initial lookups, verify selected source, document any further question-driven lookup within total tool budget. Normal mode: source search/read tools allowed under same budgets, Graphify unavailable. Record returned context size, all rereads and graph construction overhead separately. No access to hidden tests or patch history.
- To keep comparisons fair, each arm receives the same task specification; context retrieval is the treatment. For a direct model-quality control, provide identical frozen context bundles to both models with no additional retrieval, then compare.

Store the public manifest at benchmarks/local-vs-cloud/manifests/v1.json and sanitized fixtures in that subtree. Pin manifest commit/hash in every result. Keep holdout solutions and tests in a trusted evaluator outside the solver-visible tree. Private code, prompts, secrets, customer data, logs or proprietary assets must never be uploaded to this public repository. Use a private artifact store for any confidential material and only commit sanitized aggregates and provenance if authorized.

## Identical solver prompt (all arms)

Use the following verbatim except for populated placeholders. Arm-specific retrieval rules are made explicit in [RETRIEVAL_POLICY] and are the only intentional discovery difference. The evaluator, not the solver, supplies scores.

```
You are a software engineering agent completing one task in a controlled benchmark.

TASK_ID: [TASK_ID]
REPOSITORY: [REPO_URL]
BASE_COMMIT: [BASE_SHA]
TASK: [TASK_PROMPT]
PERMITTED TOOLS/PATHS: [TOOLS_AND_PATHS]
RETRIEVAL POLICY: [RETRIEVAL_POLICY]
BUDGET: [TIME_TOOL_CONTEXT_OUTPUT_BUDGET]
VISIBLE TEST COMMANDS: [VISIBLE_TESTS]

Work from the exact base snapshot. Solve only the stated task. Inspect relevant
source, implement the smallest correct change, and run the allowed tests.
Do not inspect hidden tests, future commits, solution branches, other model
outputs or previous attempts. Do not install dependencies or access the network
unless the manifest explicitly permits it. If you cannot complete the task under
the constraints, stop and report the blocker. Do not invent execution results.

Return: task ID, brief solution summary, files changed, unified diff or commit
SHA from the isolated worktree, commands and observed outcomes, and remaining
limitations. Do not self-grade or claim benchmark success.
```

Context-only alternative when code tools are unavailable: replace edit/test wording with "Return a unified diff and proposed test commands; do not claim to have executed them." The evaluator applies and tests it. Run as a separately labeled context-only arm and use identical source bundles for paired comparisons.

## GPT-6.2 Sol Medium baseline instructions (operator prompt)

Select GPT-6.2 Sol and Medium reasoning in the available UI or supported harness. Open a fresh run with no prior benchmark answers. Paste this prompt to the cloud coding agent, or use it as an operator instruction for the automated harness:

```
Read https://github.com/jaxily/tinytens/blob/main/docs/LOCAL_VS_CLOUD_BAKEOFF.md.
Use its frozen task manifest at the pinned commit supplied by GrokBot.
If the manifest has not been frozen, stop and report NOT_READY; do not create
tasks or substitute your own examples.

Run the cloud baseline for C0 (normal discovery) and C1 (Graphify) as separate
fresh sessions with identical solver prompts, budgets, tools and test access.
Use GPT-6.2 Sol with Medium reasoning as selected by the operator; record the
actual observed model label, platform, setting and unavailable capabilities.
Do not use another model or silently substitute retrieval.

For each task save the raw solution, actual tool log and observed timings in the
approved artifact location. The independent evaluator must apply the patch and
run the frozen acceptance tests in a clean checkout. Do not score your own work.
Record unknown or unavailable measurements as null. Never manufacture results.

Commit a sanitized per-task result JSONL, summary report and run metadata to a
new result branch in jaxily/tinytens under
benchmarks/local-vs-cloud/results/<run_id>/, following the protocol.
Use one commit per completed run. Do not expose private source, secrets, hidden
tests, raw confidential logs or prior task solutions. If GitHub write access is
unavailable, return the result file contents to the operator for committing.
Report the commit SHA, artifact paths, pass rate, observed timing/cost and gaps.
```

Operator/harness must actually initiate fresh processes/sessions. A single chat response cannot independently prove it ran 50 tasks or is using the requested model setting. No scored run until frozen suite exists.

## Scoring and instrumentation

Primary pass = patch applies cleanly, all required hidden acceptance tests pass, no prohibited regression, and rubric requirements met. Binary per task, measured by independent evaluator. Diagnostic tasks use pre-registered ground truth and objective rubric. Scoring agent blind to model arm if human judgment required. Report failures/timeouts in denominator; retries do not silently replace first attempts.

Measure pass rate, partial rubric score, wall-clock time (including retrieval, agent/tool/test overhead), successful tasks/hour, TTFT, decode tok/s/user, aggregate tok/s at concurrency 1/2/4/8 when feasible, p50/p95 task latency, input/output tokens where observable, retrieval context size, peak accelerator DRAM/host RAM, power and joules per task (measured at wall when feasible), and cost per successful task. Report median and tails with sample counts, confidence intervals (paired bootstrap by task), and raw task-level outcomes. Compare C0 vs C1, L70 vs L70G, C1 vs L70G on same tasks and C0 vs L70G for practical replacement. Mark unsupported/unknown measurements null and disclose.

Cloud cost: actual API charge if metered; otherwise show subscription allocation separately with explicit usage assumptions. Local cost: measured wall kWh × actual tariff + depreciation (purchase price, assumed useful life and utilization stated) + hosting/maintenance costs. Report electricity-only and fully loaded cost separately. No claim of free inference. Cost per passed task = all attempted task costs / count passed (undefined if zero). Document setup/index compilation and model-load times separately and provide both cold and warm results.

For H100 comparison pin variant, card count, precision, model, runtime, batch, context, sampling, host, power limits and software versions. Prefer same actual model weights and precision, or report quality-matched configurations separately. Compare hardware raw inference separately from end-to-end Graphify/GrokBot outcome. Do not compare aggregate tok/s to per-user tok/s, projected linear matmul timings to real full decode, or theoretical peak bandwidth to measured speed.

## Result contract

One JSON object per task attempt (JSONL), fields:
```json
{"schema":"tinytens-bakeoff/1","run_id":"example","arm":"C0","task_id":"example","attempt":1,"manifest_sha256":null,"base_sha":null,"model_label":null,"reasoning_effort":null,"checkpoint_revision":null,"quant_recipe":null,"hardware":null,"runtime_revision":null,"graphify_revision":null,"retrieval_policy":null,"status":"not_run","passed":null,"rubric_score":null,"wall_seconds":null,"ttft_ms":null,"decode_tokens_per_second":null,"input_tokens":null,"output_tokens":null,"retrieval_tokens":null,"tool_calls":null,"test_attempts":null,"peak_device_memory_bytes":null,"peak_host_memory_bytes":null,"wall_energy_wh":null,"metered_cloud_cost_usd":null,"local_cost_usd":null,"patch_sha256":null,"evaluator_revision":null,"failure_reason":null,"limitations":[]}
```
Example is a schema placeholder only. Status values: not_run, pass, fail, timeout, blocked, invalid. Invalid runs must be explained, never dropped silently; report denominator policy.

Result paths:
- benchmarks/local-vs-cloud/results/<run_id>/metadata.json
- benchmarks/local-vs-cloud/results/<run_id>/tasks.jsonl
- benchmarks/local-vs-cloud/results/<run_id>/SUMMARY.md

Summary table: arm, passed/attempted, pass rate, successful tasks/hour, median task latency, input/output tokens, measured energy, cost/pass, unknown fields, snapshot and manifest hashes. Include comparison of Graphify effect, compression quality tradeoff, and constraint violations. Do not publish private logs or solver-visible holdout solutions.

## GrokBot execution order

1. Verify actual current hardware, native runtime, interconnect and model quality; preserve active services.
2. Implement manifest/evaluator and result recorder with tests on synthetic fixtures (not model results).
3. Freeze suites and baseline prompts before scored runs.
4. Pilot 5 tasks, fix instrumentation, record changes; freeze protocol again if changed.
5. Run cloud baseline C0/C1, then local L8/L8G or real L70/L70G as available. Complete counterbalanced runs.
6. Run separate 2-card and QuietBox 2 concurrency/large-model comparisons only when real weights pass quality gates.
7. Add H100 measurements when actual comparable hardware is available. Otherwise mark untested.
8. Commit sanitized artifacts and provide links/SHAs; do not claim cloud/H100 parity until evidence supports it.

No benchmark has been run or claimed by this protocol commit.

<!-- local-70b-pilot-scorecard:start -->
## Standalone pilot scorecard (2026-12-29)

Local models ran on Card 1 only. The original cloud prompts were not saved; local prompts were reconstructed from the recorded cloud pilot, so this is an indicative comparison. These tasks did not use Graphify or agent tools.

| Task | Local r5_cal (3.30 bpw) | Local r6_70b (3.56 bpw) | GPT-6.2 Sol Medium |
|---|---|---|---|
| 1. merge_intervals coding | Fail — 14.52 tok/s, 61.6 s | Fail — 11.29 tok/s, 78.2 s | Pass |
| 2. add_item debugging | Pass — 14.76 tok/s, 47.7 s | Pass — 13.52 tok/s, 48.0 s | Pass |
| 3. Server A/B electricity math | Partial — 13.88 tok/s, 83.3 s | Partial — 13.01 tok/s, 89.0 s | Pass |
| 4. Property NOI JSON | Pass — 15.06 tok/s, 16.4 s | Pass — 12.90 tok/s, 19.0 s | Pass |
| 5. Dual-P150a architecture | Partial — 14.37 tok/s, 58.7 s | Partial — 10.69 tok/s, 78.7 s | Pass |
| **Full passes** | **2/5** | **2/5** | **5/5** |

See the detailed reports for verbatim answers. Cloud timing was not measured. These pilot results do not score the official 50-task suite.

- [r5_cal (3.30 bpw): full results and raw outputs](../benchmarks/local-vs-cloud/results/tinytens-70b-r5cal-pilot/RESULTS.md) — aggregate decode 14.33 tok/s; 267.7 s for five answers, excluding loading.
- [r6_70b (3.56 bpw): full results and raw outputs](../benchmarks/local-vs-cloud/results/tinytens-70b-r6-pilot/RESULTS.md) — aggregate decode 12.06 tok/s; 313.0 s for five answers, excluding loading.
- [GPT-6.2 Sol Medium baseline](../benchmarks/local-vs-cloud/results/gpt-6.2-sol-medium-pilot/RESULTS.md)
<!-- local-70b-pilot-scorecard:end -->
