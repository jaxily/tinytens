#!/usr/bin/env python3
"""GPQA Diamond quality-gate and voting harness for OpenAI-compatible fast stack.

Modes:
  quality_gate : greedy (temp=0), max_tokens=8192, think_medium, on subset40.json,
                 compared question-by-question against full_think_medium baseline.
  arm_a        : 4 samples x 16384 tokens, temp=0.6, top_p=0.95, same prompt, majority vote.
  arm_b        : 4 samples x 16384 tokens, temp=0.6, top_p=0.95, cyclic A/B/C/D permutations
                 (shifts 0,1,2,3), mapped back to original letters, majority vote + position bias.
  arm_c        : 8 samples x 8192 tokens, temp=0.6, top_p=0.95, same prompt, majority vote.
"""
import argparse, collections, concurrent.futures, hashlib, json, math, os, re, signal, sys, time, urllib.request
from datetime import datetime

RUNTIME = os.path.expanduser("~/tinytens")
ITEMS_DIR = os.path.join(RUNTIME, "out/gpqa-eval/r5")
BASELINE_SCORES = os.path.join(RUNTIME, "out/gpqa-eval/qwen38/full_think_medium/gpqa_diamond_scores.jsonl")
SUBSET40_PATH = os.path.join(RUNTIME, "out/gpqa-eval/qwen38/arch_exp1/subset40.json")
DS16K_OUT = os.path.join(RUNTIME, "out/gpqa-eval/ds16k_1card/outputs.jsonl")

LETTERS = ["A", "B", "C", "D"]
PATTERNS = [
    r"\b(?i:answer)(?:\*\*|__)*\s*(?i:is\b|would\s+be\b|should\s+be\b|:|=)\s*"
    r"[:*_$\x60\s]*(?:\\\(\s*)?(?i:option\s+|choice\s+)?[([]?\s*[*_$\x60]*\s*([A-D])(?![A-Za-z0-9_])",
    r"\\(?:boxed|fbox)\s*\{\s*(?:\\(?:text|mathrm|mathbf)\s*\{\s*)?\(?\s*([A-D])\s*\)?\s*\}",
    r"\b(?i:correct)\s+(?i:option|choice)\s+(?i:is)\s+[*(\s]*([A-D])(?![A-Za-z0-9_])",
]

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)

def trips0():
    try:
        return int(open("/sys/class/tenstorrent/tenstorrent!0/tt_therm_trip_count").read())
    except OSError:
        return 0

def ds16k_done_count():
    if not os.path.exists(DS16K_OUT):
        return 0
    ids = set()
    with open(DS16K_OUT, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    ids.add(str(json.loads(line).get("id", "")))
                except Exception:
                    pass
    ids.discard("")
    return len(ids)

def extract_letter_think(output_text):
    """Exact same grader as score_qwen38_gpqa.py: only grade text after last </think>."""
    if "</think>" not in output_text:
        return None
    post = output_text.rsplit("</think>", 1)[1]
    found = []
    for p in PATTERNS:
        for m in re.finditer(p, post):
            found.append((m.start(1), m.group(1)))
    lines = [l for l in post.splitlines() if l.strip()]
    if lines:
        m = re.fullmatch(r"[\s*_#(\[]*([A-D])[\s*_\x60).$:\]]*", lines[-1].replace("\x60", ""))
        if m:
            found.append((post.rfind(lines[-1]) + len(lines[-1]), m.group(1)))
    return max(found)[1] if found else None

OPT_RE = re.compile(
    r"^(?P<head>.*?\n\n)A\. (?P<A>.*?)\nB\. (?P<B>.*?)\nC\. (?P<C>.*?)\nD\. (?P<D>.*?)(?P<tail>\n\nThink step by step.*)$",
    re.S,
)

def permute_prompt(prompt, shift):
    """Cyclically shift options by shift (0..3): new letter i gets old option (i + shift) % 4."""
    shift = shift % 4
    if shift == 0:
        return prompt, {l: l for l in LETTERS}
    m = OPT_RE.match(prompt)
    if not m:
        raise ValueError("Could not parse A/B/C/D options in prompt")
    opts = [m.group("A"), m.group("B"), m.group("C"), m.group("D")]
    new_opts = [opts[(i + shift) % 4] for i in range(4)]
    head = m.group("head")
    tail = m.group("tail")
    new_prompt = f"{head}A. {new_opts[0]}\nB. {new_opts[1]}\nC. {new_opts[2]}\nD. {new_opts[3]}{tail}"
    inv_map = {LETTERS[i]: LETTERS[(i + shift) % 4] for i in range(4)}
    return new_prompt, inv_map

def majority_vote(letters):
    valid = [x for x in letters if x in LETTERS]
    if not valid:
        return None
    counts = collections.Counter(valid)
    top_count = counts.most_common(1)[0][1]
    tied = [l for l, c in counts.items() if c == top_count]
    for x in valid:
        if x in tied:
            return x
    return tied[0]

def call_completion(base_url, model_id, prompt_str, max_tokens, temperature, top_p, seed=None, timeout=1800):
    payload = {
        "model": model_id,
        "prompt": prompt_str,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "skip_special_tokens": False,
    }
    if temperature > 0:
        payload["top_p"] = top_p
    if seed is not None:
        payload["seed"] = seed
    data = json.dumps(payload).encode()
    req = urllib.request.Request(base_url + "/v1/completions", data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    ch = body["choices"][0]
    usage = body.get("usage") or {}
    return {
        "text": ch.get("text", ""),
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(dt, 3),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quality_gate", "arm_a", "arm_b", "arm_c"], required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--subset", choices=["subset40", "all198"], default="subset40")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--yield-ds16k-at", type=int, default=190)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    raw = open(os.path.join(ITEMS_DIR, "items.jsonl"), "rb").read()
    manifest = json.load(open(os.path.join(ITEMS_DIR, "manifest.json")))
    if hashlib.sha256(raw).hexdigest() != manifest["items_sha256"]:
        raise SystemExit("Dataset hash mismatch")
    all_items = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    if a.subset == "subset40":
        sub = json.load(open(SUBSET40_PATH))
        by_id = {str(x["id"]): x for x in all_items}
        items = [by_id[i] for i in sub["ids"] if i in by_id]
    else:
        items = all_items
    if a.limit:
        items = items[:a.limit]

    with urllib.request.urlopen(a.base + "/v1/models", timeout=30) as r:
        model_id = json.loads(r.read().decode())["data"][0]["id"]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(RUNTIME, "weights/qwen38_27b_src"))

    def format_prompt(text):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="medium",
        )

    out_path = os.path.join(a.out_dir, "outputs.jsonl")
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[str(row["id"])] = row

    stop_flag = [False]
    def on_sig(s, f):
        stop_flag[0] = True
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    cfg = {
        "quality_gate": dict(k=1, max_tokens=8192, temp=0.0, top_p=1.0, permute=False),
        "arm_a":        dict(k=4, max_tokens=16384, temp=0.6, top_p=0.95, permute=False),
        "arm_b":        dict(k=4, max_tokens=16384, temp=0.6, top_p=0.95, permute=True),
        "arm_c":        dict(k=8, max_tokens=8192, temp=0.6, top_p=0.95, permute=False),
    }[a.mode]

    print(f"[{now()}] Starting {a.mode} on {len(items)} items (already done={len(done)}), model={model_id}, conc={a.concurrency}", flush=True)

    with open(out_path, "a", encoding="utf-8") as out_f:
        for idx, item in enumerate(items):
            qid = str(item["id"])
            if qid in done:
                continue
            if stop_flag[0] or os.path.exists(os.path.join(a.out_dir, "PAUSE")):
                print(f"[{now()}] Paused cleanly at {len(done)}/{len(items)}", flush=True)
                break
            if trips0() > 0:
                raise SystemExit("Thermal trip on Card 0!")
            ds_n = ds16k_done_count()
            if ds_n >= a.yield_ds16k_at:
                print(f"[{now()}] Yielding Card 0 for Run A handoff (ds16k_1card at {ds_n}/198)", flush=True)
                break

            q_t0 = time.perf_counter()
            jobs = []
            for s in range(cfg["k"]):
                if cfg["permute"]:
                    p_txt, inv_map = permute_prompt(item["prompt"], s)
                else:
                    p_txt, inv_map = item["prompt"], {l: l for l in LETTERS}
                formatted = format_prompt(p_txt)
                seed = None if cfg["temp"] == 0.0 else (20261231 + idx * 100 + s)
                jobs.append((s, formatted, inv_map, seed))

            def run_one(job):
                s, formatted, inv_map, seed = job
                res = call_completion(a.base, model_id, formatted, cfg["max_tokens"], cfg["temp"], cfg["top_p"], seed=seed)
                raw_letter = extract_letter_think(res["text"])
                mapped_letter = inv_map.get(raw_letter) if raw_letter else None
                truncated = (res["finish_reason"] == "length") or ("</think>" not in res["text"])
                return {
                    "stream": s,
                    "shift": s if cfg["permute"] else 0,
                    "raw_predicted": raw_letter,
                    "mapped_predicted": mapped_letter,
                    "truncated": truncated,
                    "finish_reason": res["finish_reason"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "elapsed_s": res["elapsed_s"],
                    "output": res["text"],
                }

            if a.concurrency > 1 and len(jobs) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(a.concurrency, len(jobs))) as ex:
                    streams = list(ex.map(run_one, jobs))
            else:
                streams = [run_one(j) for j in jobs]

            q_wall = round(time.perf_counter() - q_t0, 3)
            voted = majority_vote([s["mapped_predicted"] for s in streams])
            expected = item["reference"]["answer"]
            row = {
                "id": qid,
                "category": item["reference"]["category"],
                "expected": expected,
                "voted": voted,
                "correct": (voted == expected),
                "stream0_predicted": streams[0]["mapped_predicted"],
                "stream0_correct": (streams[0]["mapped_predicted"] == expected),
                "n_truncated": sum(1 for s in streams if s["truncated"]),
                "total_completion_tokens": sum(s["completion_tokens"] for s in streams),
                "wall_s": q_wall,
                "streams": streams,
                "completed_at": now(),
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            done[qid] = row

            n_done = len(done)
            n_corr = sum(1 for r in done.values() if r["correct"])
            n_s0 = sum(1 for r in done.values() if r["stream0_correct"])
            tok_s = row["total_completion_tokens"] / max(1e-3, q_wall)
            s0p = streams[0]["mapped_predicted"]
            ok_v = row["correct"]
            ntr = row["n_truncated"]
            k_v = cfg["k"]
            ttok = row["total_completion_tokens"]
            print(f"[{n_done}/{len(items)}] {qid} exp={expected} vote={voted} ok={ok_v} s0={s0p} trunc={ntr}/{k_v} toks={ttok} wall={q_wall:.1f}s ({tok_s:.1f} tok/s) | acc={n_corr}/{n_done} ({100*n_corr/n_done:.1f}%) s0={n_s0}/{n_done}", flush=True)

    rows = [done[str(x["id"])] for x in items if str(x["id"]) in done]
    n = len(rows)
    if not n:
        return
    correct = sum(1 for r in rows if r["correct"])
    s0_correct = sum(1 for r in rows if r["stream0_correct"])
    all_streams = [s for r in rows for s in r["streams"]]
    n_streams = len(all_streams)
    n_trunc = sum(1 for s in all_streams if s["truncated"])
    tot_toks = sum(r["total_completion_tokens"] for r in rows)
    tot_wall = sum(r["wall_s"] for r in rows)
    raw_dist = collections.Counter(s["raw_predicted"] or "unparsed" for s in all_streams)
    mapped_dist = collections.Counter(s["mapped_predicted"] or "unparsed" for s in all_streams)
    per_stream_acc = []
    for k in range(cfg["k"]):
        kc = sum(1 for r in rows if r["streams"][k]["mapped_predicted"] == r["expected"])
        per_stream_acc.append(round(kc / n, 4))

    summary = {
        "mode": a.mode,
        "subset": a.subset,
        "n": n,
        "planned": len(items),
        "complete": n == len(items),
        "correct": correct,
        "accuracy": round(correct / n, 4),
        "stream0_correct": s0_correct,
        "stream0_accuracy": round(s0_correct / n, 4),
        "mean_single_stream_accuracy": round(sum(per_stream_acc) / len(per_stream_acc), 4),
        "per_stream_accuracy": per_stream_acc,
        "stream_truncations": n_trunc,
        "total_streams": n_streams,
        "truncation_rate": round(n_trunc / max(1, n_streams), 4),
        "raw_letter_distribution": dict(raw_dist),
        "mapped_letter_distribution": dict(mapped_dist),
        "total_completion_tokens": tot_toks,
        "total_wall_s": round(tot_wall, 1),
        "effective_tok_s": round(tot_toks / max(1e-3, tot_wall), 2),
        "updated_at": now(),
    }

    if os.path.exists(BASELINE_SCORES):
        base = {}
        with open(BASELINE_SCORES, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    b = json.loads(line)
                    base[str(b["id"])] = b
        both = [r for r in rows if r["id"] in base]
        if both:
            b_corr = sum(1 for r in both if base[r["id"]]["correct"])
            b_trunc = sum(1 for r in both if base[r["id"]]["truncated"])
            agree_pred = sum(1 for r in both if r["voted"] == base[r["id"]]["predicted"])
            agree_corr = sum(1 for r in both if r["correct"] == base[r["id"]]["correct"])
            both_finished = [r for r in both if not r["streams"][0]["truncated"] and not base[r["id"]]["truncated"]]
            agree_fin = sum(1 for r in both_finished if r["voted"] == base[r["id"]]["predicted"])
            summary["vs_baseline"] = {
                "n": len(both),
                "baseline_correct": b_corr,
                "baseline_accuracy": round(b_corr / len(both), 4),
                "baseline_truncated": b_trunc,
                "fast_correct": correct,
                "fast_accuracy": round(correct / len(both), 4),
                "delta_pp": round(100 * (correct - b_corr) / len(both), 2),
                "prediction_agreement_n": agree_pred,
                "prediction_agreement_pct": round(100 * agree_pred / len(both), 2),
                "correctness_agreement_pct": round(100 * agree_corr / len(both), 2),
                "both_finished_n": len(both_finished),
                "both_finished_pred_agreement_pct": round(100 * agree_fin / max(1, len(both_finished)), 2),
            }

    atomic_json(os.path.join(a.out_dir, "summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
