#!/usr/bin/env python3
"""Write scores-only comparison of vote@4 and single stream s0. Never copies generated text."""
import json, os, sys
from datetime import datetime
d = sys.argv[1]
rows = []
seen = set()
p = os.path.join(d, "outputs.jsonl")
if os.path.exists(p):
    with open(p, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            try:
                x = json.loads(l)
            except json.JSONDecodeError:
                break
            if str(x["id"]) not in seen:
                seen.add(str(x["id"]))
                rows.append(x)
n = len(rows)
if not n:
    sys.exit(0)
vote = sum(bool(x["correct"]) for x in rows)
s0 = sum(bool(x["stream0_correct"]) for x in rows)
out = {
    "mode": "arm_a", "subset": "all198", "n": n, "planned": 198, "complete": n == 198,
    "vote_at_4_correct": vote, "vote_at_4_accuracy": round(vote / n, 4),
    "s0_single_correct": s0, "s0_single_accuracy": round(s0 / n, 4),
    "s0_note": "s0 is the first of the four sampled answers (temp=0.6, top_p=0.95, max 16384), not greedy decoding.",
    "vote_minus_s0_questions": vote - s0,
    "vote_minus_s0_pp": round(100 * (vote - s0) / n, 2),
    "vote_relative_to_s0_pct": round(100 * (vote - s0) / s0, 2) if s0 else None,
    "only_vote_correct": sum(bool(x["correct"]) and not bool(x["stream0_correct"]) for x in rows),
    "only_s0_correct": sum(bool(x["stream0_correct"]) and not bool(x["correct"]) for x in rows),
    "mean_wall_s_per_question": round(sum(x["wall_s"] for x in rows) / n, 2),
    "estimated_remaining_h": round(sum(x["wall_s"] for x in rows) / n * (198 - n) / 3600, 2),
    "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
}
tmp = os.path.join(d, "single_vs_vote.json.tmp")
with open(tmp, "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
os.replace(tmp, os.path.join(d, "single_vs_vote.json"))

