#!/usr/bin/env python3
"""Inkling 2 Mini speed benchmark against the OpenAI-compatible server on Card 1.
Measures single-user decode tok/s (streamed, decode = tokens after the first / time after first token)
and 4-concurrent aggregate output tok/s. Writes only timings to bench.json."""
import argparse, json, statistics, threading, time, urllib.request
from datetime import datetime

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8011")
ap.add_argument("--out", required=True)
ap.add_argument("--tokens", type=int, default=512)
ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()

model = json.loads(urllib.request.urlopen(a.base + "/v1/models", timeout=30).read())["data"][0]["id"]
PROMPTS = [
    "Explain in detail how a refrigerator keeps food cold.",
    "Write a Python function that returns the n-th Fibonacci number, and explain how it works.",
    "Describe the causes and consequences of the French Revolution.",
]

def stream_one(prompt, max_tokens, seed=None):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
               "temperature": 1.0, "top_p": 1.0, "stream": True, "stream_options": {"include_usage": True},
               "ignore_eos": True, "chat_template_kwargs": {"reasoning_effort": "high"}}
    if seed is not None:
        payload["seed"] = seed
    req = urllib.request.Request(a.base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); tfirst = None; n = 0; usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("reasoning") or d.get("reasoning_content")):
                    n += 1
                    if tfirst is None:
                        tfirst = time.perf_counter()
    t1 = time.perf_counter()
    ct = (usage or {}).get("completion_tokens") or n
    return {"completion_tokens": ct, "chunks": n, "ttft_s": round((tfirst or t1) - t0, 3),
            "total_s": round(t1 - t0, 3),
            "decode_tok_s": round((ct - 1) / max(1e-6, t1 - (tfirst or t0)), 2),
            "e2e_tok_s": round(ct / max(1e-6, t1 - t0), 2)}

res = {"model": model, "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
       "max_tokens": a.tokens, "sampling": "temperature 1.0, reasoning_effort high, ignore_eos"}
stream_one(PROMPTS[0], 64)  # warmup
single = []
for i in range(a.runs):
    for p in PROMPTS:
        single.append(stream_one(p, a.tokens))
res["single_user"] = {"runs": single,
                      "decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in single),
                      "decode_tok_s_mean": round(statistics.mean(r["decode_tok_s"] for r in single), 2),
                      "ttft_s_median": statistics.median(r["ttft_s"] for r in single)}
conc = []
for i in range(max(1, a.runs - 1)):
    out = [None] * 4
    def work(k):
        out[k] = stream_one(PROMPTS[k % len(PROMPTS)] + f" (run {i})", a.tokens)
    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    t0 = time.perf_counter()
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.perf_counter() - t0
    tot = sum(o["completion_tokens"] for o in out)
    conc.append({"wall_s": round(wall, 3), "completion_tokens": tot, "aggregate_tok_s": round(tot / wall, 2),
                 "per_stream_decode_tok_s": [o["decode_tok_s"] for o in out]})
res["concurrent4"] = {"runs": conc, "aggregate_tok_s_median": statistics.median(c["aggregate_tok_s"] for c in conc)}
res["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
json.dump(res, open(a.out, "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k not in ("single_user",)} | {"single_decode_median": res["single_user"]["decode_tok_s_median"]}, indent=1))
