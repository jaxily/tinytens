#!/usr/bin/env python3
"""TEN-45 roadmap analysis for the Qwen3.8-27B Lottolabs stack. Scores and timings only; never writes question text or model output."""
import json, itertools, collections, statistics as st, re, sys
from datetime import datetime

RUN = "/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack/lottolabs_stream/arm_a_all198/outputs.jsonl"
SRV = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ten45_qwen.log"
LET = "ABCD"
isL = lambda x: isinstance(x, str) and x in LET

def vote(letters):
    valid = [x for x in letters if isL(x)]
    if not valid:
        return None
    c = collections.Counter(valid)
    top = c.most_common(1)[0][1]
    tied = [l for l, n in c.items() if n == top]
    for x in valid:
        if x in tied:
            return x
    return tied[0]

L = [json.loads(l) for l in open(RUN) if l.strip()]
N = len(L)
out = {"n_questions": N, "tie_break": "majority of parsed letters; ties go to the earliest sample in the subset (same rule as xylolabs_voting.majority_vote)",
       "reproduced_recorded_vote": sum((vote([s["mapped_predicted"] for s in r["streams"]]) or None) == (r["voted"] or None) for r in L)}

# ---- vote@k over all subsets of the 4 stored samples
vk = {}
for k in (1, 2, 3, 4):
    combos = list(itertools.combinations(range(4), k))
    per, per_rand, ties = [], [], 0
    par, ser, toks = [], [], 0
    for combo in combos:
        c = 0; rnd = 0.0
        for r in L:
            ss = [r["streams"][i] for i in combo]
            preds = [s["mapped_predicted"] for s in ss]
            c += vote(preds) == r["expected"]
            valid = [x for x in preds if isL(x)]
            if valid:
                cnt = collections.Counter(valid); top = cnt.most_common(1)[0][1]
                tied = [l for l, n in cnt.items() if n == top]
                ties += len(tied) > 1
                rnd += (1 / len(tied)) if r["expected"] in tied else 0
            e = [s["elapsed_s"] for s in ss]
            par.append(max(e)); ser.append(sum(e))
            toks += sum(s["completion_tokens"] for s in ss)
        per.append(c); per_rand.append(rnd)
    mean_c = sum(per) / len(per)
    vk[k] = {"subsets": [list(c) for c in combos], "correct_per_subset": per,
             "mean_correct": round(mean_c, 2), "mean_accuracy": round(mean_c / N, 4),
             "min_correct": min(per), "max_correct": max(per),
             "random_tiebreak_mean_correct": round(sum(per_rand) / len(per_rand), 2),
             "tie_share": round(ties / (len(combos) * N), 4),
             "mean_parallel_s_per_question": round(st.mean(par), 1),
             "mean_serial_s_per_question": round(st.mean(ser), 1),
             "completion_tokens_total": toks // len(combos)}
out["vote_at_k"] = vk
out["oracle_any_of_4_correct"] = sum(any(s["mapped_predicted"] == r["expected"] for s in r["streams"]) for r in L)
out["per_stream_correct"] = [sum(r["streams"][i]["mapped_predicted"] == r["expected"] for r in L) for i in range(4)]

# ---- truncation
S = [s for r in L for s in r["streams"]]
tr = [s for s in S if s["truncated"]]
wrong = [r for r in L if not r["correct"]]
toks_all = sum(s["completion_tokens"] for s in S)
ct = sorted(s["completion_tokens"] for s in S)
q = lambda p: ct[int(p * (len(ct) - 1))]
# 32K ceiling estimates: truncated samples re-scored as an average finished sample
fin_acc = sum(s["mapped_predicted"] == r["expected"] for r in L for s in r["streams"] if not s["truncated"]) / (len(S) - len(tr))
def sim_vote4(r):
    # replace truncated samples by their expected correctness fin_acc; expectation over the vote is approximated by
    # sampling: enumerate all 2^t outcomes of truncated samples being correct/incorrect with probability fin_acc
    fixed = [s["mapped_predicted"] for s in r["streams"] if not s["truncated"]]
    t = sum(s["truncated"] for s in r["streams"])
    if t == 0:
        return float(vote(fixed) == r["expected"])
    exp_ok = 0.0
    others = [x for x in LET if x != r["expected"]]
    # an incorrect finished sample picks uniformly among 3 wrong letters (approximation)
    for mask in itertools.product([0, 1], repeat=t):
        p = 1.0
        letters = list(fixed)
        for b in mask:
            if b: letters.append(r["expected"]); p *= fin_acc
            else: p *= (1 - fin_acc)
        if all(mask):
            exp_ok += p * (vote(letters) == r["expected"])
        else:
            # average over wrong-letter assignments
            wrong_idx = [i for i, b in enumerate(mask) if not b]
            acc = 0.0
            for assign in itertools.product(others, repeat=len(wrong_idx)):
                ll = list(letters)
                ll += list(assign)
                acc += (vote(ll) == r["expected"])
            exp_ok += p * acc / (len(others) ** len(wrong_idx))
    return exp_ok
sim = sum(sim_vote4(r) for r in L)
pt = [s["prompt_tokens"] for s in S]
out["truncation"] = {
    "streams": len(S), "truncated_streams": len(tr), "truncated_share": round(len(tr) / len(S), 4),
    "truncated_streams_with_parsed_answer": sum(isL(s["mapped_predicted"]) for s in tr),
    "questions_by_truncated_samples": dict(sorted(collections.Counter(r["n_truncated"] for r in L).items())),
    "questions_with_any_truncation": sum(r["n_truncated"] > 0 for r in L),
    "vote_wrong": len(wrong), "vote_wrong_with_truncation": sum(r["n_truncated"] > 0 for r in wrong),
    "vote_wrong_all_4_truncated": sum(r["n_truncated"] == 4 for r in wrong),
    "vote_wrong_no_truncation": sum(r["n_truncated"] == 0 for r in wrong),
    "vote_correct_with_truncation": sum(r["n_truncated"] > 0 for r in L if r["correct"]),
    "vote_accuracy_by_truncated_samples": {str(k): [sum(r["correct"] for r in L if r["n_truncated"] == k), sum(1 for r in L if r["n_truncated"] == k)] for k in range(5)},
    "truncated_streams_by_category": dict(collections.Counter(r["category"] for r in L for s in r["streams"] if s["truncated"])),
    "token_share_in_truncated_streams": round(sum(s["completion_tokens"] for s in tr) / toks_all, 4),
    "completion_tokens_percentiles": {"p50": q(.5), "p75": q(.75), "p90": q(.9), "p95": q(.95), "max": ct[-1]},
    "finished_sample_accuracy": round(fin_acc, 4),
    "ceiling_all_wrong_with_truncation_fixed_correct": 153 + sum(r["n_truncated"] > 0 for r in wrong),
    "estimate_vote4_correct_if_truncated_samples_finished_like_average": round(sim, 1),
    "prompt_tokens_max": max(pt),
    "server_max_model_len": 32768, "server_kv_cache_tokens": 131328, "server_max_concurrency_at_32768": 4.01,
}

# ---- server log: startup, spec decode rounds by concurrency
lines = open(SRV, errors="replace").read().splitlines()
def ts(l): return datetime.fromisoformat(l[:26] + "+00:00").timestamp()
start = ts(lines[0])
stages = {}
for l in lines:
    if "Application startup complete" in l: stages["startup_complete_s"] = round(ts(l) - start, 1)
    m = re.search(r"init engine .* took ([0-9.]+) seconds", l)
    if m: stages["init_engine_s"] = float(m.group(1))
    if "Qwen36Model.__init__: enter" in l: stages["_m0"] = ts(l)
    if "Qwen36Model.__init__: done" in l: stages["model_load_s"] = round(ts(l) - stages.pop("_m0"), 1)
    if "allocate_kv_caches: enter" in l: stages["_k0"] = ts(l)
    if "allocate_kv_caches: done" in l: stages["kv_alloc_s"] = round(ts(l) - stages.pop("_k0"), 1)
    m = re.search(r"DRAM after the drafter: ([0-9.]+) GB free", l)
    if m: stages["dram_free_after_drafter_gb"] = float(m.group(1))
    m = re.search(r"DRAM after the round and drafter captures: ([0-9.]+) GB free", l)
    if m: stages["dram_free_after_captures_gb"] = float(m.group(1))
comp = [ts(l) for l in lines if "riscv-tt-elf-g++ -O2" in l]
stages["kernel_compiler_invocations"] = len(comp)
if comp: stages["kernel_compile_window_s"] = round(max(comp) - min(comp), 1)
stages["kernel_cache_location"] = "inside container (~/.cache/tt-metal-cache), not on a mounted volume; launcher does docker rm -f before each start"
out["startup"] = stages

rounds, thr = [], []
for l in lines:
    m = re.search(r"shared rounds=([0-9]+) rows/round=([0-9.]+) accepted=([0-9]+) mean_round_ms=([0-9.]+)", l)
    if m: rounds.append((ts(l), int(m.group(1)), int(m.group(3))))
    m = re.search(r"Avg generation throughput: ([0-9.]+) tokens/s, Running: ([0-9]+) reqs, Waiting: ([0-9]+)", l)
    if m: thr.append((ts(l), float(m.group(1)), int(m.group(2)), int(m.group(3))))
by = collections.defaultdict(list)
for a, b in zip(rounds, rounds[1:]):
    dt = b[0] - a[0]; dr = b[1] - a[1]; da = b[2] - a[2]
    if dr <= 0 or dt <= 0: continue
    mid = {(x[2], x[3]) for x in thr if a[0] <= x[0] <= b[0]}
    if len(mid) != 1: continue
    (run, wait), = mid
    if wait: continue
    by[run].append((dr / dt, da / dr))
dec = {}
for run in sorted(by):
    if run == 0: continue
    rps = st.median(x[0] for x in by[run]); apr = st.median(x[1] for x in by[run])
    g = [x[1] for x in thr if x[2] == run and x[3] == 0 and x[1] > 0]
    dec[run] = {"windows": len(by[run]), "rounds_per_s": round(rps, 2), "round_ms": round(1000 / rps, 1),
                "draft_accepted_per_round": round(apr, 2), "tokens_per_round_incl_bonus": round(apr + run, 2),
                "derived_output_tok_s": round(rps * (apr + run), 1),
                "logged_generation_tok_s_median": round(st.median(g), 1) if g else None, "logged_windows": len(g)}
out["decode_by_concurrency"] = dec
print(json.dumps(out, indent=1))

