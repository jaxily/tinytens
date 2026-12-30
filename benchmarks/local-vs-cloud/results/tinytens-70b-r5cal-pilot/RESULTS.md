# TinyTens Llama-3.3-70B local pilot: r5_cal, 3.30 bpw

Real 80-layer Llama-3.3-70B-Instruct on Tenstorrent Blackhole P150a **Card 1**, compared with the recorded [GPT-6.2 Sol Medium pilot](../gpt-6.2-sol-medium-pilot/RESULTS.md). Local fully passed **2/5** tasks; GPT-6.2 Sol Medium fully passed **5/5** under the same evaluation. These are standalone, single-attempt pilot tasks without tools, Graphify or GrokBot orchestration.

## Prompt provenance

**The original prompts sent to GPT-6.2 Sol Medium are not recorded in the repository.** The prompts below were reconstructed from [the bakeoff protocol](../../../../docs/LOCAL_VS_CLOUD_BAKEOFF.md) and the scope of the [cloud pilot](../gpt-6.2-sol-medium-pilot/RESULTS.md). Input values and requirements came from the recorded cloud answers; computed answers were not supplied to the local model. This is therefore not a strictly identical-prompt comparison. The reconstructed prompts make some requirements explicit, including the property JSON keys and formulas. The cloud answers were saved as one report, while each local task started with a fresh context.

## Run setup

- Started 2026-12-29T19:43:38-0800; ended 2026-12-29T19:50:42-0800 (Pacific time). Runtime base commit: [cbda140](https://github.com/jaxily/tinytens/commit/cbda140a20c98f6f10dce89ea4eca63739e0b0e1), using the default independent DRAM streaming kernel.
- Weights: `weights/llama70b_real`, `unsloth/Llama-3.3-70B-Instruct` (recorded revision: `main`), 80 layers.
- The model's own chat template was used, with date 29 Dec 2026 and no custom system prompt. Greedy decoding, up to 1,024 new tokens, stopping at EOS; 1,536-token BF16 KV cache. `run_pilot.py` reuses `probes/decode_llama_card.py` to accept arbitrary prompts, apply that template and record per-task timings.
- Loading and warmup: **151.3 s**, excluded from per-task times. Card 1 uses PCIe Gen4 x1.
- Device memory: **28.11 GiB**; peak host RSS: **3.21 GiB**. The runner was observed with only `/dev/tenstorrent/1` open.
- Card 1 thermal trips: 0 before, 0 after. Status: **completed**. All layer-0 matmul checks passed (minimum PCC 0.999992).
- Resource limits: `nice -n 10`, two OpenMP/PyTorch threads, and a limiter allowing at most two concurrent build processes.
- A background 70B packing job ran concurrently. System available RAM fell to a sampled minimum of 5,053 MiB, and swap usage increased during the run. The monitor exited during final process shutdown because `/proc` became inaccessible, after the completed model output and final thermal check were saved.

Time to answer runs from the start of prefill to the final token. Time to first token (TTFT) is noticeable because this runtime prefills one token at a time. Decode speed counts only subsequent generated tokens. Cloud latency, token usage, power and cost were not measured, so this pilot cannot compare cloud and local speed or cost.

## Scorecard

| Task | Local | GPT-6.2 Sol Medium | Local decode tok/s | TTFT | Time to answer | Output tokens |
|---|---|---|---:|---:|---:|---:|
| Coding: merge_intervals | **Fail (13/19 tests)** | **Pass (19/19 tests)** | 14.52 | 10.26 s | 61.57 s | 740 (eos) |
| Debugging: mutable-default add_item | **Pass (6/6 tests)** | **Pass (6/6 tests)** | 14.76 | 6.93 s | 47.71 s | 598 (eos) |
| Mathematical reasoning: Server A/B electricity and tok/s | **Partial (truncated)** | **Pass** | 13.88 | 9.08 s | 83.26 s | 1024 (length) |
| Structured extraction: property NOI | **Pass (7/7 fields)** | **Pass (7/7 fields)** | 15.06 | 11.12 s | 16.39 s | 79 (eos) |
| AI system architecture: dual P150a + Graphify + GrokBot | **Partial (generic)** | **Pass** | 14.37 | 10.49 s | 58.74 s | 689 (eos) |

Aggregate local decode: **14.33 tok/s**. All five answers: **267.7 s**, 3,130 output tokens, median 58.7 s per task. Including loading and warmup: 418.9 s.

![Local pilot time per task](../../../../assets/chart-local-vs-cloud-r5cal.svg)

## Side-by-side comparison

| Task | Local answer | GPT-6.2 Sol Medium answer |
|---|---|---|
| Coding: merge_intervals | Correctly merges ordinary tuple lists, including touching and nested intervals, and states the correct complexity. Accepts booleans, infinity and NaN; crashes on a generator; rejects list-based intervals. Two of its own eight tests fail. | Passes all 19 tests. Handles generators and validates malformed, boolean and nonfinite endpoints. States the same complexity and provides eight passing tests. |
| Debugging: mutable-default add_item | Correctly explains that default arguments are evaluated once and uses None to create a new list. Preserves caller-supplied lists. All four supplied tests pass. | Equivalent fix and explanation. Five supplied tests, all passing, including an explicit empty-list case. |
| Mathematical reasoning: Server A/B electricity and tok/s | All 12 per-server numerical values are correct and it identifies Server B as more efficient. Gives only absolute differences (1.25 J/token and 0.1333 tokens/J); reaches 1,024 tokens mid-sentence without a complete final comparison. | All numerical values are correct. Quantifies the difference as 50% more tokens per joule and 33.33% less energy per token, and notes Server A's throughput advantage. |
| Structured extraction: property NOI | Exactly the seven requested keys, with all numeric values correct, in a JSON code fence. | Same seven keys and same numeric values, also in a JSON code fence. |
| AI system architecture: dual P150a + Graphify + GrokBot | Touches on the requested topics generically and mentions capital costs, operating costs and break-even analysis. Omits automated code tests, a concrete execution pipeline, specific recovery steps and cost per successful task. Describes Graphify vaguely as validating model outputs. | Defines planner and implementer roles, commit-pinned graph retrieval, isolated worktrees, independent tests, human merge approval, bounded retries, checkpoints and controlled cloud fallback. Defines cost per successful task and comparative experiments. |

## Verification details

The same evaluator tests ran in Python against both models' extracted code, using the first complete definition of each requested function. Returned intervals may be either lists or tuples.

| Code task | Local evaluator tests | Cloud evaluator tests | Local model's own tests | Cloud model's own tests |
|---|---:|---:|---:|---:|
| Coding: merge_intervals | 13/19 | 19/19 | 6/8 | 8/8 |
| Debugging: mutable-default add_item | 6/6 | 6/6 | 4/4 | 5/5 |

Failed evaluator tests for the local model:

- `task1_merge_intervals` — generator: `IndexError: list index out of range`
- `task1_merge_intervals` — list-interval input (nonmutation check): `ValueError: Malformed interval`
- `task1_merge_intervals` — invalid: boolean: `AssertionError: returned [(True, 2)], expected ValueError`
- `task1_merge_intervals` — invalid: infinity: `AssertionError: returned [(0, inf)], expected ValueError`
- `task1_merge_intervals` — invalid: negative infinity: `AssertionError: returned [(-inf, 0)], expected ValueError`
- `task1_merge_intervals` — invalid: nan: `AssertionError: returned [(nan, 1)], expected ValueError`

The list-interval test supplies intervals as two-element lists. The cloud implementation supports this form, but the prompt did not explicitly require it; excluding that test, the local model passes 13 of 18. A separate test confirms that a list of tuple intervals is not mutated.

Independently recomputed math values:

| Metric | Server A | Server B |
|---|---:|---:|
| Daily tokens | 10,368,000 | 6,912,000 |
| Daily kWh | 10.80 | 4.80 |
| Daily electricity cost | USD 3.24 | USD 1.44 |
| Cost per million tokens | USD 0.312500 | USD 0.208333 |
| Joules per token | 3.75 | 2.50 |
| Tokens per joule | 0.2667 | 0.4000 |

Each of the local model's 12 per-server values matches the independently calculated value at the displayed precision. The prompt also asked which server is more efficient and by how much. The answer named Server B but was cut off before completing that comparison, so it is counted as partial rather than a full pass.

Both JSON objects were parsed and compared with the expected values: purchase price 700000, renovation 50000, total investment 750000, rental income 78000, operating expenses 18000, NOI 60000 and unlevered yield 8%. Both match exactly and contain no extra keys. The local prompt explicitly requested these keys and defined NOI and yield.

## Limitations

- One attempt per task on five small pilot tasks cannot establish general parity or replace the planned 50-task repository benchmark.
- Architecture was assessed qualitatively and not blindly. Local answers are first attempts without retries or tool feedback.
- The cloud model and reasoning setting were operator-reported and not independently verified.
- Power, energy and cost were not measured. This run does not test Graphify, multi-agent operation or DeepSeek-R1-Distill-Llama-70B.

## Files and reproduction

- [outputs.json](outputs.json): verbatim prompts, formatted prompts, outputs, token IDs and timings.
- [prompts.json](prompts.json): the five reconstructed prompts.
- [evaluation.json](evaluation.json): individual checks for local and cloud answers.
- [metadata.json](metadata.json), [tasks.jsonl](tasks.jsonl), [monitor.json](monitor.json): run and resource metadata.

After copying the runner files from this directory to the test machine:

```bash
cd ~/tinytens/out/local-vs-cloud-pilot
gcc -shared -fPIC -o limit_compile.so limit_compile.c -ldl -pthread
/home/jake/tt-metal/python_env/bin/python supervise.py r5
```

Evaluate saved answers without an accelerator, from the repository root:

```bash
python3 benchmarks/local-vs-cloud/results/tinytens-70b-r5cal-pilot/evaluate.py benchmarks/local-vs-cloud/results/gpt-6.2-sol-medium-pilot/RESULTS.md benchmarks/local-vs-cloud/results/tinytens-70b-r5cal-pilot/outputs.json /tmp/tinytens-evaluation.json
python3 benchmarks/local-vs-cloud/results/tinytens-70b-r5cal-pilot/model_tests.py benchmarks/local-vs-cloud/results/tinytens-70b-r5cal-pilot/outputs.json benchmarks/local-vs-cloud/results/gpt-6.2-sol-medium-pilot/RESULTS.md
```

## Verbatim prompts and answers

### Task 1: Coding: merge_intervals

#### Reconstructed prompt

```text
Write a Python function merge_intervals(intervals) that merges a collection of closed intervals and returns a sorted list.

Treat intervals as closed ranges with finite integer or floating-point endpoints in the same unit. The input may be any iterable and may be unsorted. Overlapping intervals and touching boundaries merge, so (1, 3) and (3, 5) become (1, 5). Reversed, malformed, nonnumeric, boolean or nonfinite endpoints raise ValueError. Empty input returns an empty list. The input must not be mutated.

Also state the time and space complexity and provide unit tests.
```

#### Local TinyTens (r5_cal, 3.30 bpw)

740 output tokens; 14.52 decode tok/s; 61.57 s to answer; finish: eos.

````text
### Interval Merging Function

Here's a Python function that merges a collection of closed intervals and returns a sorted list.

```python
def merge_intervals(intervals):
    """
    Merge a collection of closed intervals and return a sorted list.

    Args:
    intervals: An iterable of intervals, where each interval is a tuple of two endpoints.

    Returns:
    A sorted list of merged intervals.

    Raises:
    ValueError: If any interval has reversed, malformed, nonnumeric, boolean, or nonfinite endpoints.

    Time complexity: O(n log n) due to sorting.
    Space complexity: O(n) for storing the merged intervals.
    """
    if not intervals:
        return []

    # Check for valid intervals
    for interval in intervals:
        if not isinstance(interval, tuple) or len(interval) != 2:
            raise ValueError("Malformed interval")
        if not (isinstance(interval[0], (int, float)) and isinstance(interval[1], (int, float))):
            raise ValueError("Nonnumeric endpoints")
        if interval[0] > interval[1]:
            raise ValueError("Reversed interval")
        if not (isinstance(interval[0], int) or isinstance(interval[0], float)):
            raise ValueError("Nonfinite endpoints")
        if not (isinstance(interval[1], int) or isinstance(interval[1], float)):
            raise ValueError("Nonfinite endpoints")

    # Sort intervals by their start points
    sorted_intervals = sorted(intervals, key=lambda x: x[0])

    # Merge overlapping intervals
    merged_intervals = [sorted_intervals[0]]
    for interval in sorted_intervals[1:]:
        if merged_intervals[-1][1] >= interval[0]:
            merged_intervals[-1] = (min(merged_intervals[-1][0], interval[0]), max(merged_intervals[-1][1], interval[1]))
        else:
            merged_intervals.append(interval)

    return merged_intervals
```

### Unit Tests

Here are some unit tests for the `merge_intervals` function using the `unittest` module.

```python
import unittest

class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(merge_intervals([]), [])

    def test_single_interval(self):
        self.assertEqual(merge_intervals([(1, 3)]), [(1, 3)])

    def test_non_overlapping_intervals(self):
        self.assertEqual(merge_intervals([(1, 3), (5, 7)]), [(1, 3), (5, 7)])

    def test_overlapping_intervals(self):
        self.assertEqual(merge_intervals([(1, 3), (3, 5)]), [(1, 5)])

    def test_reversed_interval(self):
        with self.assertRaises(ValueError):
            merge_intervals([(3, 1)])

    def test_malformed_interval(self):
        with self.assertRaises(ValueError):
            merge_intervals([("a", 3)])

    def test_nonnumeric_endpoints(self):
        with self.assertRaises(ValueError):
            merge_intervals([(1, True)])

    def test_nonfinite_endpoints(self):
        with self.assertRaises(ValueError):
            merge_intervals([(1, float("inf"))])

if __name__ == "__main__":
    unittest.main()
```

### Example Usage

Here's an example usage of the `merge_intervals` function.

```python
intervals = [(1, 3), (3, 5), (2, 4), (6, 8)]
merged_intervals = merge_intervals(intervals)
print(merged_intervals)  # Output: [(1, 5), (6, 8)]
```
````

#### GPT-6.2 Sol Medium

````text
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
````

### Task 2: Debugging: mutable-default add_item

#### Reconstructed prompt

````text
Debug the following Python function. Calls that omit the second argument unexpectedly share items across calls:

```python
def add_item(item, items=[]):
    items.append(item)
    return items
```

Explain the cause and provide a corrected function. If the caller supplies a list, the function should append to and return that same list. Include regression tests.
````

#### Local TinyTens (r5_cal, 3.30 bpw)

598 output tokens; 14.76 decode tok/s; 47.71 s to answer; finish: eos.

````text
# Step-by-step analysis of the problem:
1. **Default argument behavior**: In Python, default arguments are evaluated only once, when the function is defined. This means that if a function has a default argument that is a mutable object (like a list), and if that object is modified, then all future calls to that function will see the modified object.
2. **Sharing items across calls**: In the `add_item` function, `items` is a default argument with a default value of `[]`. When `add_item` is called without a second argument, it uses this default list. Since lists are mutable objects, when `add_item` appends an item to this list, it modifies the list. As a result, all future calls to `add_item` without a second argument will see the same list, which now contains the previously added items.

# Fixed solution:
```python
def add_item(item, items=None):
    """Add an item to a list.

    Args:
        item: The item to add.
        items: The list to which the item should be added. If None, a new list will be created.

    Returns:
        The list with the item added.
    """
    if items is None:
        items = []
    items.append(item)
    return items
```

# Explanation of changes:
*   **Default argument changed**: The default argument `items` is now `None` instead of `[]`. This means that a new list will be created every time `add_item` is called without a second argument, instead of sharing the same list across calls.
*   **Check for `None`**: Before appending the item, the function checks if `items` is `None`. If it is, a new list is created.

# Tests:
```python
import unittest

class TestAddItem(unittest.TestCase):
    def test_add_item_to_new_list(self):
        item = 'apple'
        result = add_item(item)
        self.assertEqual(result, [item])

    def test_add_item_to_existing_list(self):
        item = 'banana'
        existing_list = ['apple']
        result = add_item(item, existing_list)
        self.assertEqual(result, existing_list)

    def test_add_item_to_new_list_twice(self):
        item1 = 'apple'
        item2 = 'banana'
        result1 = add_item(item1)
        result2 = add_item(item2)
        self.assertEqual(result1, [item1])
        self.assertEqual(result2, [item2])

    def test_add_item_to_new_list_then_to_another_list(self):
        item1 = 'apple'
        item2 = 'banana'
        result1 = add_item(item1)
        result2 = add_item(item2, ['orange'])
        self.assertEqual(result1, [item1])
        self.assertEqual(result2, ['orange', item2])

if __name__ == '__main__':
    unittest.main()
```
````

#### GPT-6.2 Sol Medium

````text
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
````

### Task 3: Mathematical reasoning: Server A/B electricity and tok/s

#### Reconstructed prompt

```text
Two inference servers run continuously for 24 hours. Server A generates 120 tokens per second and uses 450 W. Server B generates 80 tokens per second and uses 200 W. Electricity costs $0.30 per kWh.

For each server, calculate the daily tokens generated, daily electricity use in kWh, daily electricity cost, electricity cost per million tokens, energy per token in joules, and tokens per joule. Which server is more energy efficient, and by how much? Show your calculations.
```

#### Local TinyTens (r5_cal, 3.30 bpw)

1024 output tokens; 13.88 decode tok/s; 83.26 s to answer; finish: length.

```text
### Server A Calculations

1. **Daily tokens generated**: 
   - Tokens per second: 120
   - Seconds per day: 24 hours * 60 minutes * 60 seconds = 86,400 seconds
   - Daily tokens: 120 * 86,400 = 10,368,000 tokens

2. **Daily electricity use in kWh**:
   - Power usage: 450 W
   - Convert watts to kilowatts: 450 W / 1000 = 0.45 kW
   - Daily electricity use: 0.45 kW * 86,400 seconds / (1000 * 3600) = 0.45 * 24 = 10.8 kWh

   Alternatively, directly:
   - Daily electricity use: 450 W * 24 hours = 10,800 Wh
   - Convert Wh to kWh: 10,800 Wh / 1000 = 10.8 kWh

3. **Daily electricity cost**:
   - Cost per kWh: $0.30
   - Daily electricity cost: 10.8 kWh * $0.30 = $3.24

4. **Electricity cost per million tokens**:
   - Cost: $3.24
   - Tokens: 10,368,000 tokens
   - Cost per million tokens: $3.24 / (10,368,000 / 1,000,000) = $3.24 / 10.368 = $0.3125 per million tokens

5. **Energy per token in joules**:
   - Energy used per day: 450 W * 86,400 seconds = 38,880,000 joules (since 1 watt = 1 joule/second)
   - Energy per token: 38,880,000 joules / 10,368,000 tokens = 3.75 joules per token

6. **Tokens per joule**:
   - Tokens: 10,368,000 tokens
   - Energy: 38,880,000 joules
   - Tokens per joule: 10,368,000 / 38,880,000 = 0.2667 tokens per joule

### Server B Calculations

1. **Daily tokens generated**:
   - Tokens per second: 80
   - Daily tokens: 80 * 86,400 = 6,912,000 tokens

2. **Daily electricity use in kWh**:
   - Power usage: 200 W
   - Convert watts to kilowatts: 200 W / 1000 = 0.2 kW
   - Daily electricity use: 0.2 kW * 24 hours = 4.8 kWh

   Alternatively, directly:
   - Daily electricity use: 200 W * 24 hours = 4,800 Wh
   - Convert Wh to kWh: 4,800 Wh / 1000 = 4.8 kWh

3. **Daily electricity cost**:
   - Cost per kWh: $0.30
   - Daily electricity cost: 4.8 kWh * $0.30 = $1.44

4. **Electricity cost per million tokens**:
   - Cost: $1.44
   - Tokens: 6,912,000 tokens
   - Cost per million tokens: $1.44 / (6,912,000 / 1,000,000) = $1.44 / 6.912 = $0.2083 per million tokens

5. **Energy per token in joules**:
   - Energy used per day: 200 W * 86,400 seconds = 17,280,000 joules
   - Energy per token: 17,280,000 joules / 6,912,000 tokens = 2.5 joules per token

6. **Tokens per joule**:
   - Tokens: 6,912,000 tokens
   - Energy: 17,280,000 joules
   - Tokens per joule: 6,912,000 / 17,280,000 = 0.4 tokens per joule

### Comparison

- **Energy efficiency**: Server B is more energy efficient because it generates tokens at a lower energy cost per token (2.5 joules per token vs 3.75 joules per token for Server A) and has a higher tokens per joule ratio (0.4 vs 0.2667).

- **Difference in energy efficiency**: 
   - Energy per token difference: 3.75 joules (Server A) - 2.5 joules (Server B) = 1.25 joules per token
   - Tokens per joule difference: 0.4 (Server B) - 0.2667 (Server A) = 0.1333 tokens per joule

Server B is
```

#### GPT-6.2 Sol Medium

```text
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
```

### Task 4: Structured extraction: property NOI

#### Reconstructed prompt

```text
Extract the property information and return only a JSON object.

An investor buys a rental property for $700,000 and spends another $50,000 on renovations. The property brings in $78,000 in annual rental income, and its annual operating expenses are $18,000.

Use these keys: purchase_price, renovation_cost, total_investment, annual_rental_income, annual_operating_expenses, annual_noi, and unlevered_yield_pct. Total investment is purchase price plus renovation cost. Annual NOI is annual rental income minus annual operating expenses. The unlevered yield is annual NOI divided by total investment, expressed as a percentage. Use numeric values.
```

#### Local TinyTens (r5_cal, 3.30 bpw)

79 output tokens; 15.06 decode tok/s; 16.39 s to answer; finish: eos.

````text
```json
{
  "purchase_price": 700000,
  "renovation_cost": 50000,
  "total_investment": 750000,
  "annual_rental_income": 78000,
  "annual_operating_expenses": 18000,
  "annual_noi": 60000,
  "unlevered_yield_pct": 8
}
```
````

#### GPT-6.2 Sol Medium

````text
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
````

### Task 5: AI system architecture: dual P150a + Graphify + GrokBot

#### Reconstructed prompt

```text
Design an AI coding system with TinyTens running two independent local 70B models, one on each of two Tenstorrent P150a cards with 32 GB of accelerator memory per card. GrokBot orchestrates the agents, and Graphify provides repository knowledge graph retrieval. Cloud models are available as a fallback.

Describe the proposed design and workflow, including execution, testing, error recovery, and when to use the cloud. Then describe how to benchmark whether this system is economically better than cloud AI alone, including the metrics and costs to measure.
```

#### Local TinyTens (r5_cal, 3.30 bpw)

689 output tokens; 14.37 decode tok/s; 58.74 s to answer; finish: eos.

```text
**Proposed Design and Workflow**

The proposed design consists of two independent local 70B models, one on each of two Tenstorrent P150a cards, with 32 GB of accelerator memory per card. These models are powered by TinyTens and are orchestrated by GrokBot. Graphify provides repository knowledge graph retrieval, allowing the models to access and utilize relevant knowledge.

The workflow of the system is as follows:

1. **Execution**: The two local models execute independently, processing tasks and generating outputs. GrokBot orchestrates the agents, ensuring that tasks are distributed efficiently and that the models are utilized to their full potential.
2. **Testing**: The system is tested by feeding it a variety of inputs and tasks, allowing it to learn and adapt. Graphify's repository knowledge graph retrieval is used to validate the models' outputs and provide feedback.
3. **Error Recovery**: In case of errors or failures, the system relies on GrokBot's orchestration to recover and resume execution. If one model fails, the other model can continue to operate, minimizing downtime and ensuring continuity.
4. **Cloud Fallback**: If both models fail or are unable to execute tasks, the system can fall back to cloud models, ensuring that critical tasks are not interrupted.

**Benchmarking and Cost Measurement**

To benchmark whether this system is economically better than cloud AI alone, the following metrics and costs should be measured:

1. **Compute Cost**: Measure the cost of running the two local models, including the cost of electricity, maintenance, and accelerator memory.
2. **Cloud Cost**: Measure the cost of using cloud models, including the cost of compute resources, storage, and data transfer.
3. **Throughput**: Measure the number of tasks that can be executed per unit of time, comparing the local models to cloud models.
4. **Accuracy**: Measure the accuracy of the models, comparing the local models to cloud models.
5. **Latency**: Measure the latency of the models, comparing the local models to cloud models.
6. **Utilization**: Measure the utilization of the local models, comparing it to cloud models.

**Economic Comparison**

To compare the economic viability of the proposed system to cloud AI alone, the following costs should be considered:

1. **Capital Expenditure**: Measure the initial cost of purchasing and setting up the Tenstorrent P150a cards, TinyTens, and Graphify.
2. **Operating Expenditure**: Measure the ongoing cost of running the system, including electricity, maintenance, and accelerator memory.
3. **Opportunity Cost**: Measure the cost of not using cloud models, including the potential loss of business or revenue.

**Break-Even Analysis**

A break-even analysis should be conducted to determine when the proposed system becomes economically viable compared to cloud AI alone. This analysis should consider the following factors:

1. **Task Volume**: Determine the volume of tasks that can be executed by the local models, comparing it to cloud models.
2. **Task Complexity**: Determine the complexity of tasks that can be executed by the local models, comparing it to cloud models.
3. **Cost Savings**: Determine the cost savings of using the proposed system compared to cloud AI alone.

By measuring these metrics and costs, it is possible to determine whether the proposed system is economically better than cloud AI alone, and when it becomes viable to use the proposed system instead of cloud models.
```

#### GPT-6.2 Sol Medium

````text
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
````
