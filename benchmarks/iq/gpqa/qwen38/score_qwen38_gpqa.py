#!/usr/bin/env python3
"""Score Qwen3.8-27B GPQA Diamond by matching the extracted answer letter.

Same extraction and grader as the Card 1 harness (r5/score_gpqa.py). In thinking modes only
the text after the last </think> is graded, as for DeepSeek; an unfinished trace is unparsed.
"""
import argparse, collections, hashlib, json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))

def read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
    return rows

def atomic_text(path, text):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)

PATTERNS = [
    # The answer is (C). / **Answer:** C / Final answer: **C**
    r"\b(?i:answer)(?:\*\*|__)*\s*(?i:is\b|would\s+be\b|should\s+be\b|:|=)\s*"
    r"[:*_$\x60\s]*(?:\\\(\s*)?(?i:option\s+|choice\s+)?[(\[]?\s*[*_$\x60]*\s*([A-D])(?![A-Za-z0-9_])",
    r"\\(?:boxed|fbox)\s*\{\s*(?:\\(?:text|mathrm|mathbf)\s*\{\s*)?\(?\s*([A-D])\s*\)?\s*\}",
    r"\b(?i:correct)\s+(?i:option|choice)\s+(?i:is)\s+[*(\s]*([A-D])(?![A-Za-z0-9_])",
]

def extract_letter(text):
    found = []
    for p in PATTERNS:
        for m in re.finditer(p, text):
            found.append((m.start(1), m.group(1)))
    lines = [l for l in text.splitlines() if l.strip()]
    if lines:
        m = re.fullmatch(r"[\s*_#(\[]*([A-D])[\s*_\x60).$:\]]*", lines[-1].replace("\x60", ""))
        if m:
            found.append((text.rfind(lines[-1]) + len(lines[-1]), m.group(1)))
    return max(found)[1] if found else None

def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [max(0.0, c-h), min(1.0, c+h)]

REFERENCES = {
    "GPT-6.2 Sol (OpenAI system card)": 96.0,
    "GPT-6.2 Sol (Epoch AI)": 96.2,
    "Llama-3.3-70B BF16 (Meta)": 50.5,
    "DeepSeek-R1-Distill-Llama-70B (DeepSeek paper)": 65.2,
}

def score(run_dir, model=None, items_path=None):
    items_path = items_path or os.path.join(HERE, "..", "r5", "items.jsonl")
    raw = open(items_path, "rb").read()
    items = {str(x["id"]): x for x in read_jsonl(items_path)}
    run_path = os.path.join(run_dir, "run.json")
    run = json.load(open(run_path)) if os.path.exists(run_path) else {}
    if run and run["identity"]["items_sha256"] != hashlib.sha256(raw).hexdigest():
        raise SystemExit("Run and scoring dataset differ")
    if model is None:
        model = "qwen38_27b_" + run.get("identity", {}).get("mode", "unknown")
    outputs = read_jsonl(os.path.join(run_dir, "outputs.jsonl"))
    scores, seen = [], set()
    for o in outputs:
        k = str(o["id"])
        if o["benchmark"] != "gpqa_diamond" or k not in items or k in seen:
            raise SystemExit("Unexpected or duplicate output: " + k)
        seen.add(k)
        item = items[k]
        text = o["output"]
        mode = run.get("identity", {}).get("mode", "")
        if model == "ds70_r1" or mode.startswith("think"):
            # Do not grade tentative choices inside unfinished reasoning.
            text = text.rsplit("</think>", 1)[1] if "</think>" in text else ""
        pred = extract_letter(text)
        gold = item["reference"]["answer"]
        scores.append(dict(benchmark="gpqa_diamond", id=o["id"],
                           correct=pred == gold, predicted=pred, expected=gold,
                           category=item["reference"]["category"],
                           truncated=o["finish_reason"] != "eos",
                           output_tokens=o["output_tokens"],
                           finish_reason=o["finish_reason"]))
    n = len(scores)
    k = sum(s["correct"] for s in scores)
    cats = collections.defaultdict(list)
    for s in scores:
        cats[s["category"]].append(s["correct"])
    steps = sum(o.get("decode_steps", 0) for o in outputs)
    ds = sum(o.get("decode_seconds", 0) for o in outputs)
    summary = dict(
        benchmark="gpqa_diamond", model=model, n=n, planned=198, correct=k,
        accuracy=k/n if n else None, wilson95=wilson(k, n),
        complete=n == 198 and len(items) == 198,
        truncated=sum(s["truncated"] for s in scores),
        truncated_correct=sum(s["truncated"] and s["correct"] for s in scores),
        unparsed=sum(s["predicted"] is None for s in scores),
        context_reduced=sum(o.get("token_limit", 0) < run.get("identity", {}).get("tokens", 0) for o in outputs),
        categories={c: dict(correct=sum(v), n=len(v), wilson95=wilson(sum(v), len(v)))
                    for c, v in sorted(cats.items())},
        predicted_distribution=dict(collections.Counter(s["predicted"] or "unparsed" for s in scores)),
        seconds=sum(o["time_to_answer_seconds"] for o in outputs),
        output_tokens=sum(o["output_tokens"] for o in outputs),
        decode_tokens_per_second=steps/ds if ds else None,
        identity=run.get("identity"), shuffle_seed=20261230,
        references=REFERENCES)
    atomic_text(os.path.join(run_dir, "gpqa_diamond_scores.jsonl"),
                "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scores))
    atomic_text(os.path.join(run_dir, "gpqa_diamond_summary.json"), json.dumps(summary, indent=2) + "\n")
    return summary

def selftest():
    cases = [
        ("Reasoning.\nThe answer is (A)", "A"),
        ("The answer is (B).\nActually, the answer is (D).", "D"),
        ("**Answer:** C", "C"),
        ("**Answer**: **B**", "B"),
        ("Final answer: A.", "A"),
        (r"So \(\boxed{D}\)", "D"),
        (r"\boxed{\text{(C)}}", "C"),
        ("(B)", "B"),
        ("C", "C"),
        ("The answer is a combination of factors.", None),
        ("The answer is (X)", None),
        ("A particle moves. B is unlikely.", None),
    ]
    for text, expected in cases:
        got = extract_letter(text)
        assert got == expected, (text, expected, got)
    lo, hi = wilson(99, 198)
    assert abs(lo - 0.4310) < 0.001 and abs(hi - 0.5690) < 0.001, (lo, hi)
    print("scoring self-test passed")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--model", default=None)
    ap.add_argument("--items")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        if not a.run_dir:
            ap.error("run_dir is required")
        print(json.dumps(score(a.run_dir, a.model, a.items), indent=2))
