# TinyTens Cloud AI Baseline Pilot

Requested model: GPT-6.2 Sol, Medium reasoning. The model selection and reasoning setting were supplied by the operator; they were not independently verified by the response. This is the five-task standalone pilot, not the official 50-task repository bake-off.

No external research was used. Python tests are provided but were not executed. Model token usage and generation timings were not measured. No self-grading was performed.

## Task 1: Coding

Treat intervals as closed ranges with finite integer or floating-point endpoints in the same unit. Touching boundaries merge, so (1, 3) and (3, 5) become (1, 5). Reversed, malformed, nonnumeric, boolean or nonfinite endpoints raise ValueError. Empty input returns an empty list. The input is not mutated.

```python
from collections.abc import Iterable
from math import isfinite

Number = int | float
Interval = tuple[Number, Number]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping or touching closed intervals."""
    def valid_endpoint(value: object) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (not isinstance(value, float) or isfinite(value))
        )

    ordered: list[Interval] = []

    for index, interval in enumerate(intervals):
        try:
            start, end = interval
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Interval {index} must have exactly two endpoints"
            ) from exc

        if not valid_endpoint(start) or not valid_endpoint(end):
            raise ValueError(f"Interval {index} has invalid endpoints")

        if start > end:
            raise ValueError(f"Interval {index} starts after it ends")

        ordered.append((start, end))

    ordered.sort(key=lambda interval: interval[0])

    merged: list[Interval] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))

    return merged
```

Validation and merging require O(n) time; sorting requires O(n log n). Additional space is O(n).

Unit tests:

```python
import unittest

# Import merge_intervals from its implementation module.


class MergeIntervalsTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(merge_intervals([]), [])

    def test_single(self):
        self.assertEqual(merge_intervals([(1, 3)]), [(1, 3)])

    def test_unsorted_overlaps(self):
        self.assertEqual(
            merge_intervals([(8, 10), (2, 6), (1, 3), (15, 18)]),
            [(1, 6), (8, 10), (15, 18)],
        )

    def test_touching_boundaries(self):
        self.assertEqual(
            merge_intervals([(3, 5), (1, 3), (5, 7)]),
            [(1, 7)],
        )

    def test_nested_duplicates_and_points(self):
        self.assertEqual(
            merge_intervals([(1, 6), (2, 3), (1, 6), (6, 6)]),
            [(1, 6)],
        )

    def test_negative_and_fractional(self):
        self.assertEqual(
            merge_intervals([(-4, -2), (-3, 0.5), (2, 2)]),
            [(-4, 0.5), (2, 2)],
        )

    def test_generator_and_nonmutation(self):
        source = [(5, 7), (1, 3)]
        original = source.copy()
        self.assertEqual(merge_intervals(iter(source)), [(1, 3), (5, 7)])
        self.assertEqual(merge_intervals(source), [(1, 3), (5, 7)])
        self.assertEqual(source, original)

    def test_invalid_intervals(self):
        bad = [
            (5, 1),
            (1,),
            (1, 2, 3),
            None,
            ("1", 2),
            (True, 2),
            (0, float("inf")),
            (float("nan"), 1),
        ]
        for interval in bad:
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError):
                    merge_intervals([interval])


if __name__ == "__main__":
    unittest.main()
```

These tests were not executed.

## Task 2: Debugging

Python evaluates default parameter expressions once when the function is defined. Consequently, the original default list is shared between calls that omit the second argument.

Use None as the default and create a new list inside the function. Preserve the caller-supplied list, including an empty list, by checking identity rather than truthiness.

```python
def add_item(item, items=None):
    if items is None:
        items = []

    items.append(item)
    return items
```

Regression tests:

```python
import unittest

# Import add_item from its implementation module.


class AddItemTests(unittest.TestCase):
    def test_independent_defaults(self):
        first = add_item("a")
        second = add_item("b")
        self.assertEqual(first, ["a"])
        self.assertEqual(second, ["b"])
        self.assertIsNot(first, second)

    def test_existing_list(self):
        supplied = ["a"]
        result = add_item("b", supplied)
        self.assertIs(result, supplied)
        self.assertEqual(supplied, ["a", "b"])

    def test_empty_supplied_list(self):
        supplied = []
        self.assertIs(add_item("a", supplied), supplied)
        self.assertEqual(supplied, ["a"])

    def test_explicit_none(self):
        self.assertEqual(add_item("a", None), ["a"])

    def test_defaults_after_supplied_list(self):
        supplied = ["existing"]
        add_item("new", supplied)
        self.assertEqual(add_item("fresh"), ["fresh"])


if __name__ == "__main__":
    unittest.main()
```

These tests were not executed.

## Task 3: Mathematical reasoning

A day has 86,400 seconds and 24 hours.

- Daily tokens = tokens per second × 86,400.
- Daily electricity = power in kW × 24 hours.
- Daily energy cost = daily kWh × $0.30.
- Cost per million tokens = daily cost ÷ daily tokens in millions.

| Metric | Server A | Server B |
|---|---:|---:|
| Generation rate | 120 tok/s | 80 tok/s |
| Power | 450 W | 200 W |
| Daily tokens | 10,368,000 | 6,912,000 |
| Daily electricity | 10.8 kWh | 4.8 kWh |
| Daily electricity cost | $3.24 | $1.44 |
| Electricity cost per million tokens | $0.3125 | $0.208333 |
| Energy per token | 3.75 J | 2.50 J |
| Tokens per joule | 0.2667 | 0.4000 |

Server B is more energy efficient: it delivers 50% more tokens per joule and uses 33.33% less electricity per token. Server A generates 50% more tokens per day, so it may be preferable where absolute throughput matters more than energy efficiency. These are electricity-only costs, not total ownership costs.

## Task 4: Structured data extraction

```json
{
  "purchase_price": 700000,
  "renovation_cost": 50000,
  "total_investment": 750000,
  "annual_rental_income": 78000,
  "annual_operating_expenses": 18000,
  "annual_noi": 60000,
  "unlevered_yield_pct": 8.0
}
```

## Task 5: AI system architecture

### Proposed design

Operate two independent local 70B inference endpoints, each assigned to one P150a with 32 GB accelerator memory. The validated model-fit assumption does not guarantee arbitrary context length or concurrency; enforce each runtime's measured KV-cache and memory limits.

- Card 0: planning, architecture, problem decomposition and review.
- Card 1: implementation, debugging and test repair.
- GrokBot orchestrator: durable task queue, routing, budgets, state and escalation.
- Graphify: shared repository graph pinned to the exact source commit, with bounded retrieval and direct source verification.
- Test environment: isolated worktrees and sandboxed test runners, with an independent evaluator and a human-controlled merge gate.
- Cloud fallback: escalated tasks only, sending approved minimal context.

Flow:

```text
Task intake -> GrokBot -> Graphify -> planner (card 0)
                            |             |
                            |             v
                            +----> implementer (card 1)
                                          |
                                 isolated test runner
                                          |
                                 planner/reviewer (card 0)
                                          |
                               pass -> proposed change
                               fail -> retry or escalate
```

### Execution and recovery

1. Assign a unique task ID, freeze the repository revision, record acceptance criteria and create an isolated worktree.
2. Retrieve relevant graph nodes, then verify their contents against source. Limit context and prevent indexing secrets or unrelated repositories.
3. Planner produces a bounded plan. Implementer edits and runs visible tests. Reviewer inspects the diff for correctness, regressions and security issues. These roles can be scheduled dynamically to keep cards utilized; avoid simultaneous conflicting edits.
4. Apply independent acceptance tests to the clean candidate. Require human approval before merging production changes.
5. On failing tests, return concrete failure logs and allow bounded retries. Persist checkpoints and leases so interrupted jobs resume safely. Detect timeouts, repeated failures, out-of-memory errors and card health problems. Reduce context, requeue or temporarily route to the other card when feasible.
6. Escalate to a cloud model after the retry/time budget expires, if policy permits. Send only approved context and record cloud calls. Keep a rollback point and do not treat unverified model responses as successful changes.
7. Reindex or update Graphify after accepted commits, and keep graph revision aligned with every task snapshot.

### Economic benchmark

Use a frozen, representative repository task suite, identical acceptance tests, tool access, budgets and comparable runtime conditions. Compare cloud alone, cloud + Graphify, local alone and local + Graphify, then separately test the two-agent system. Record local-only and hybrid results separately. Run repeat trials and include failures and retries in cost and elapsed time.

| Metric | Measurement |
|---|---|
| Task success rate | Independently accepted tasks / all attempted tasks |
| Successful tasks per hour | Accepted tasks / measured elapsed hours |
| Cost per successful task | All attributable costs / accepted tasks |
| Time to completion | Median and p95, including retrieval, tool and test time |
| Inference throughput | Single-user and aggregate tokens/s, reported separately |
| Energy | Whole-system wall kWh and energy per accepted task |
| Cloud dependency | Escalation rate and actual fallback spend |

Local attributable cost includes measured wall electricity at the tariff, amortized hardware cost based on stated lifetime and utilization, maintenance/hosting, and any fallback API spend. Cloud cost includes actual metered charges or separately disclosed subscription allocation. Include Graphify indexing, setup and orchestration overhead; report cold and warm runs separately.

Let C be total attributable cost, S accepted tasks, and H elapsed hours. Compare C/S and S/H, alongside pass rate and uncertainty. If no tasks pass, cost per success is undefined. Local outperforms economically if it achieves the predeclared quality threshold while delivering lower measured cost per accepted task; throughput superiority is a separate claim requiring measured evidence.

A successful pilot is evidence to justify further testing, not proof that two P150a cards or TinyTens outperform cloud AI or an H100. Neither model quality nor hardware performance is claimed from this architecture proposal.

## Pilot provenance

- Model and reasoning setting: operator-requested GPT-6.2 Sol Medium; not independently verified.
- External research: none.
- Test execution: not performed.
- Timing, token usage, power and actual benchmark scores: not measured.
- Self-grading: none.
- Scope: five standalone tasks; this does not measure Graphify's contribution.
