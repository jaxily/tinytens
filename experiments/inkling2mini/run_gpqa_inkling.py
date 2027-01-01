#!/usr/bin/env python3
"""GPQA Diamond vote@k harness for Inkling 2 Mini via the OpenAI-compatible chat endpoint.

Reuses the dataset, hash check and answer-letter grader of
~/tinytens/out/gpqa-eval/qwen38/fast_stack/run_gpqa_openai.py, but sends chat messages so the
server applies Inkling's own chat template (reasoning_effort high = 0.9, the checkpoint default;
the bundle's server default is low). Default: all 198 questions, k=2 samples (vote@2),
seed base 20261230, temperature 1.0 / top_p 1.0 (checkpoint defaults), max_tokens 65536.
Resumable: completed question ids in outputs.jsonl are skipped.
"""
import argparse, collections, concurrent.futures, hashlib, json, os, re, signal, sys, time, urllib.request
from datetime import datetime

FS = os.path.expanduser("~/tinytens/out/gpqa-eval/qwen38/fast_stack")
sys.path.insert(0, FS)
import run_gpqa_openai as base  # dataset paths, grader, majority vote

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def trips(card):
    try:
        return int(open(f"/sys/class/tenstorrent/tenstorrent!{card}/tt_therm_trip_count").read())
    except OSError:
        return 0

BT = chr(96)
BARE = re.compile(r"[\\s*_#(\\[]*([A-D])[\\s*_" + chr(96) + r").\\]:]*")

def grade(content, reasoning):
    """Grade the final answer text. Prefer content; fall back to the reasoning text."""
    for txt in (content or "", reasoning or ""):
        if not txt.strip():
            continue
        probe = txt if "</think>" in txt else "</think>" + txt
        letter = base.extract_letter_think(probe)
        if letter:
            return letter
        lines = [l for l in txt.splitlines() if l.strip()]
        if lines:
            m = re.fullmatch(BARE, lines[-1])
            if m:
                return m.group(1)
    return None

def call_chat(base_url, model, prompt, max_tokens, temperature, top_p, seed, effort, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
               "temperature": temperature, "top_p": top_p, "seed": seed,
               "chat_template_kwargs": {"reasoning_effort": effort}}
    req = urllib.request.Request(base_url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    ch = body["choices"][0]
    msg = ch.get("message") or {}
    usage = body.get("usage") or {}
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
            "finish_reason": ch.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0), "elapsed_s": round(dt, 3)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8011")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed-base", type=int, default=20261230)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--card", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    raw = open(os.path.join(base.ITEMS_DIR, "items.jsonl"), "rb").read()
    manifest = json.load(open(os.path.join(base.ITEMS_DIR, "manifest.json")))
    if hashlib.sha256(raw).hexdigest() != manifest["items_sha256"]:
        raise SystemExit("Dataset hash mismatch")
    items = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    if a.limit:
        items = items[:a.limit]
    model = json.loads(urllib.request.urlopen(a.base + "/v1/models", timeout=30).read())["data"][0]["id"]

    out_path = os.path.join(a.out_dir, "outputs.jsonl")
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        row = json.loads(line)
                        done[str(row["id"])] = row
                    except Exception:
                        pass
    stop = [False]
    signal.signal(signal.SIGTERM, lambda s, f: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda s, f: stop.__setitem__(0, True))
    print(f"[{now()}] Inkling vote@{a.k} on {len(items)} items (done={len(done)}), model={model}, conc={a.concurrency}, "
          f"max_tokens={a.max_tokens}, temp={a.temperature}, effort={a.effort}, seed_base={a.seed_base}", flush=True)

    with open(out_path, "a", encoding="utf-8") as out_f:
        for idx, item in enumerate(items):
            qid = str(item["id"])
            if qid in done:
                continue
            if stop[0] or os.path.exists(os.path.join(a.out_dir, "PAUSE")):
                print(f"[{now()}] Paused cleanly at {len(done)}/{len(items)}", flush=True)
                break
            if trips(a.card) > 0:
                raise SystemExit(f"Thermal trip on Card {a.card}!")
            q_t0 = time.perf_counter()
            jobs = [(s, a.seed_base + idx * 100 + s) for s in range(a.k)]

            def run_one(job):
                s, seed = job
                r = call_chat(a.base, model, item["prompt"], a.max_tokens, a.temperature, a.top_p, seed, a.effort, a.timeout)
                letter = grade(r["content"], r["reasoning"])
                return {"stream": s, "seed": seed, "predicted": letter, "truncated": r["finish_reason"] == "length",
                        "finish_reason": r["finish_reason"], "prompt_tokens": r["prompt_tokens"],
                        "completion_tokens": r["completion_tokens"], "elapsed_s": r["elapsed_s"],
                        "content": r["content"], "reasoning": r["reasoning"]}

            if a.concurrency > 1 and len(jobs) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(a.concurrency, len(jobs))) as ex:
                    streams = list(ex.map(run_one, jobs))
            else:
                streams = [run_one(j) for j in jobs]
            voted = base.majority_vote([s["predicted"] for s in streams])
            ref = item["reference"]["answer"]
            row = {"id": qid, "category": item["reference"].get("category"), "reference": ref, "voted": voted,
                   "correct": voted == ref, "s0_correct": streams[0]["predicted"] == ref,
                   "any_truncated": any(s["truncated"] for s in streams), "streams": streams,
                   "question_wall_s": round(time.perf_counter() - q_t0, 3), "at": now()}
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            done[qid] = row
            n = len(done)
            vc = sum(1 for r in done.values() if r["correct"])
            sc = sum(1 for r in done.values() if r["s0_correct"])
            print(f"[{now()}] {n}/{len(items)} vote@{a.k} {vc}/{n} s0 {sc}/{n} q_wall={row['question_wall_s']}s "
                  f"toks={[s['completion_tokens'] for s in streams]} trunc={row['any_truncated']}", flush=True)
            write_summary(a, done, len(items))
    write_summary(a, done, len(items))

def write_summary(a, done, total):
    rows = list(done.values())
    n = len(rows)
    if not n:
        return
    vc = sum(1 for r in rows if r["correct"])
    sc = sum(1 for r in rows if r["s0_correct"])
    streams = [s for r in rows for s in r["streams"]]
    summary = {"model": "Inkling-2-Mini (jannisai/inkling-2-mini-p150, Card 1)", "k": a.k, "n_done": n, "n_total": total,
               "vote_correct": vc, "vote_accuracy": round(vc / n, 4), "sample0_correct": sc, "sample0_accuracy": round(sc / n, 4),
               "truncated_streams": sum(1 for s in streams if s["truncated"]), "streams": len(streams),
               "ungraded_streams": sum(1 for s in streams if not s["predicted"]),
               "mean_completion_tokens": round(sum(s["completion_tokens"] for s in streams) / max(1, len(streams)), 1),
               "max_tokens": a.max_tokens, "temperature": a.temperature, "reasoning_effort": a.effort, "seed_base": a.seed_base,
               "qwen_vote4_reference": "153/198 = 77.3%", "qwen_single_reference": "147/198 = 74.2%",
               "updated_at": now()}
    base.atomic_json(os.path.join(a.out_dir, "summary.json"), summary)

if __name__ == "__main__":
    main()
