#!/usr/bin/env python3
"""Xylolabs tensix-runner voting arms on Card 0 (subset40).

tensix-runner has no device sampling for Qwen3.5, and its traced decode returns only the argmax id.
This runner does eager decode (embed -> layers -> final norm), computes full logits on the device
with the model's own head (models.qwen3.head_logits), reads them back, and samples on the host with
temperature 0.6 / top-p 0.95 (same recipe as run_gpqa_openai.py arms).

  arm_a: 4 x 16K, temp 0.6, top_p 0.95, majority vote
  arm_b: 4 x 16K, cyclic A/B/C/D option permutations, mapped back, majority vote

Guards: TT_VISIBLE_DEVICES=0 only, 10 GiB host-RAM guard thread, yield Card 0 when ds16k_1card
reaches --yield-ds16k-at (default 190) so Run A can take both cards. Resumable per stream.
"""
import argparse, collections, hashlib, json, os, re, signal, sys, time
from datetime import datetime

sys.path.insert(0, "/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack")
import ram_guard

RUNTIME = os.path.expanduser("~/tinytens")
ITEMS_DIR = os.path.join(RUNTIME, "out/gpqa-eval/r5")
SUBSET40_PATH = os.path.join(RUNTIME, "out/gpqa-eval/qwen38/arch_exp1/subset40.json")
DS16K_OUT = os.path.join(RUNTIME, "out/gpqa-eval/ds16k_1card/outputs.jsonl")
LETTERS = ["A", "B", "C", "D"]
PATTERNS = [
    r"\b(?i:answer)(?:\*\*|__)*\s*(?i:is\b|would\s+be\b|should\s+be\b|:|=)\s*"
    r"[:*_$\x60\s]*(?:\\\(\s*)?(?i:option\s+|choice\s+)?[([]?\s*[*_$\x60]*\s*([A-D])(?![A-Za-z0-9_])",
    r"\\(?:boxed|fbox)\s*\{\s*(?:\\(?:text|mathrm|mathbf)\s*\{\s*)?\(?\s*([A-D])\s*\)?\s*\}",
    r"\b(?i:correct)\s+(?i:option|choice)\s+(?i:is)\s+[*(\s]*([A-D])(?![A-Za-z0-9_])",
]
OPT_RE = re.compile(
    r"^(?P<head>.*?\n\n)A\. (?P<A>.*?)\nB\. (?P<B>.*?)\nC\. (?P<C>.*?)\nD\. (?P<D>.*?)(?P<tail>\n\nThink step by step.*)$",
    re.S,
)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ds16k_done_count():
    ids = set()
    if os.path.exists(DS16K_OUT):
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


def permute_prompt(prompt, shift):
    shift = shift % 4
    if shift == 0:
        return prompt, {l: l for l in LETTERS}
    m = OPT_RE.match(prompt)
    if not m:
        raise ValueError("Could not parse A/B/C/D options in prompt")
    opts = [m.group("A"), m.group("B"), m.group("C"), m.group("D")]
    new_opts = [opts[(i + shift) % 4] for i in range(4)]
    new_prompt = f"{m.group('head')}A. {new_opts[0]}\nB. {new_opts[1]}\nC. {new_opts[2]}\nD. {new_opts[3]}{m.group('tail')}"
    inv_map = {LETTERS[i]: LETTERS[(i + shift) % 4] for i in range(4)}
    return new_prompt, inv_map


def majority_vote(letters):
    valid = [x for x in letters if x in LETTERS]
    if not valid:
        return None
    counts = collections.Counter(valid)
    top = counts.most_common(1)[0][1]
    tied = [l for l, c in counts.items() if c == top]
    for x in valid:
        if x in tied:
            return x
    return tied[0]


class Sampler:
    def __init__(self, model, ex):
        import torch
        import ttnn
        from tensix_runner.models import qwen3
        self.torch, self.ttnn, self.qwen3 = torch, ttnn, qwen3
        self.model, self.ex = model, ex
        self.cpu_head = None
        self.mode = None

    def _logits_from_rows(self, x, row, n_rows):
        torch, ttnn, m = self.torch, self.ttnn, self.model
        h = m._norm_final(x) if n_rows is None else m._norm_final(row)
        try:
            if self.mode != "cpu" and getattr(m, "head", None) is not None:
                logits = self.qwen3.head_logits(m, h)
                lt = ttnn.to_torch(logits).float().reshape(-1, logits.shape[-1])[-1]
                ttnn.deallocate(logits)
                self.mode = "device_head"
                return lt
        except Exception as e:  # fall back to the CPU head once
            print(f"[{now()}] device head_logits failed ({e!r}); using CPU lm_head", flush=True)
        self.mode = "cpu"
        if self.cpu_head is None:
            ram_guard.check_ram_or_abort(label="before_cpu_lm_head")
            self.cpu_head = self.ex.get(self.ex.head_name).float()
        hc = ttnn.to_torch(h).float().reshape(-1, h.shape[-1])[-1]
        return hc @ self.cpu_head.T

    def prefill_logits(self, tokens):
        ttnn, m = self.ttnn, self.model
        _, x = m.prefill_hidden(tokens)
        last = len(tokens) - 1
        row = ttnn.slice(x, [0, 0, last, 0], [1, 1, last + 1, x.shape[-1]])
        try:
            return self._logits_from_rows(x, row, 1)
        finally:
            ttnn.deallocate(row)
            ttnn.deallocate(x)

    def decode_logits(self, token, pos):
        ttnn, m = self.ttnn, self.model
        m.release_trace()
        x = m._decode_layers(m.embed(m.ids([token]), rows=1), *m.position(pos))
        try:
            return self._logits_from_rows(x, None, None)
        finally:
            ttnn.deallocate(x)

    def sample(self, logits, temperature, top_p, gen):
        torch = self.torch
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        keep = cum - sp < top_p  # smallest set whose cumulative mass reaches top_p
        sp = torch.where(keep, sp, torch.zeros_like(sp))
        j = torch.multinomial(sp / sp.sum(), 1, generator=gen).item()
        return int(si[j].item())


def generate_sampled(smp, ids, max_new, stop_ids, temperature, top_p, seed, abort_fn):
    torch = smp.torch
    gen = torch.Generator().manual_seed(int(seed))
    t0 = time.perf_counter()
    logits = smp.prefill_logits(ids)
    out = [smp.sample(logits, temperature, top_p, gen)]
    t1 = time.perf_counter()
    pos = len(ids)
    aborted = False
    while len(out) < max_new and out[-1] not in stop_ids:
        if len(out) % 256 == 0 and abort_fn():
            aborted = True
            break
        logits = smp.decode_logits(out[-1], pos)
        out.append(smp.sample(logits, temperature, top_p, gen))
        pos += 1
    return out, t1 - t0, time.perf_counter() - t1, aborted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["arm_a", "arm_b", "smoke"], required=True)
    ap.add_argument("--export", default="/mnt/backup/tensix/exports/Qwen3.8-27B-Tenstorrent-Tensix/bfp4-packed")
    ap.add_argument("--kernels", default="/mnt/backup/tensix/tensix-kernels")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-seq", type=int, default=20480)
    ap.add_argument("--yield-ds16k-at", type=int, default=190)
    ap.add_argument("--smoke-tokens", type=int, default=64)
    a = ap.parse_args()

    if os.environ.get("TT_VISIBLE_DEVICES") != "0":
        raise SystemExit("Must run with TT_VISIBLE_DEVICES=0")
    ram_guard.check_ram_or_abort(label="startup")
    guard_stop = ram_guard.start_guard_thread(label=f"xylolabs_{a.mode}")
    os.makedirs(a.out_dir, exist_ok=True)

    raw = open(os.path.join(ITEMS_DIR, "items.jsonl"), "rb").read()
    manifest = json.load(open(os.path.join(ITEMS_DIR, "manifest.json")))
    if hashlib.sha256(raw).hexdigest() != manifest["items_sha256"]:
        raise SystemExit("Dataset hash mismatch")
    all_items = {str(x["id"]): x for x in (json.loads(l) for l in raw.decode().splitlines() if l.strip())}
    sub = json.load(open(SUBSET40_PATH))
    items = [all_items[i] for i in sub["ids"] if i in all_items]

    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(os.path.join(RUNTIME, "weights/qwen38_27b_src"))

    def format_prompt(text):
        return hf_tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, reasoning_effort="medium"
        )

    stop_ids = {248046, 248044}
    os.environ["TENSIX_KERNELS"] = a.kernels
    from tensix_runner.export import Export
    from tensix_runner.device import open_device, info
    from tensix_runner.models import load, trace_region_mb
    from tensix_runner import kernels
    import ttnn

    kernels.enable(a.kernels)
    t0 = time.perf_counter()
    ex = Export(a.export)
    dev = open_device(0, trace_region_size=trace_region_mb(ex, None, chips=1, text=True) << 20)
    print(f"[{now()}] device: {info(dev)} | avail_ram={ram_guard.mem_available_mib()} MiB", flush=True)
    model = load(ex, dev, max_seq=a.max_seq, trace=True)
    print(f"[{now()}] loaded in {time.perf_counter() - t0:.1f}s | {kernels.summary()} | head={'khead' if getattr(model, 'khead', None) is not None else 'head'}", flush=True)
    smp = Sampler(model, ex)

    stop_flag = [False]
    signal.signal(signal.SIGTERM, lambda s, f: stop_flag.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda s, f: stop_flag.__setitem__(0, True))

    def should_yield():
        return stop_flag[0] or os.path.exists(os.path.join(a.out_dir, "PAUSE")) or ds16k_done_count() >= a.yield_ds16k_at

    try:
        if a.mode == "smoke":
            it = items[2]
            ids = list(hf_tok(format_prompt(it["prompt"]), add_special_tokens=False)["input_ids"])
            # greedy via sampling path (temperature 0) should match generate() greedy
            from tensix_runner import generate as g
            ref, _, _ = g.generate(model, ids, a.smoke_tokens, stop=())
            out, tpf, tdec, _ = generate_sampled(smp, ids, a.smoke_tokens, set(), 0.0, 1.0, 1, lambda: False)
            match = sum(1 for x, y in zip(ref, out) if x == y)
            first_div = next((i for i, (x, y) in enumerate(zip(ref, out)) if x != y), None)
            s_out, _, s_dec, _ = generate_sampled(smp, ids, a.smoke_tokens, stop_ids, 0.6, 0.95, 7, lambda: False)
            res = {
                "logits_mode": smp.mode,
                "greedy_match": f"{match}/{len(ref)}",
                "first_divergence": first_div,
                "greedy_decode_tok_s": round((len(out) - 1) / max(tdec, 1e-6), 2),
                "sampled_decode_tok_s": round((len(s_out) - 1) / max(s_dec, 1e-6), 2),
                "sampled_text_head": hf_tok.decode(s_out[:40]),
                "ref_head": ref[:12],
                "out_head": out[:12],
            }
            print("=== SMOKE ===", json.dumps(res, indent=2), flush=True)
            json.dump(res, open(os.path.join(a.out_dir, "smoke.json"), "w"), indent=2)
            return

        k, max_tokens, temp, top_p, permute = 4, 16384, 0.6, 0.95, a.mode == "arm_b"
        streams_path = os.path.join(a.out_dir, "streams.jsonl")
        out_path = os.path.join(a.out_dir, "outputs.jsonl")
        sdone = {}
        if os.path.exists(streams_path):
            for line in open(streams_path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    sdone[(str(r["id"]), int(r["stream"]))] = r
        done = {}
        if os.path.exists(out_path):
            for line in open(out_path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    done[str(r["id"])] = r
        print(f"[{now()}] {a.mode}: {len(items)} items, streams done={len(sdone)}, questions done={len(done)}", flush=True)

        with open(streams_path, "a", encoding="utf-8") as sf, open(out_path, "a", encoding="utf-8") as of:
            for idx, it in enumerate(items):
                qid = str(it["id"])
                if qid in done:
                    continue
                for s in range(k):
                    if (qid, s) in sdone:
                        continue
                    if should_yield():
                        print(f"[{now()}] Yield/pause before {qid} stream {s} (ds16k_1card {ds16k_done_count()}/198)", flush=True)
                        return
                    ram_guard.check_ram_or_abort(label=f"before_{qid}_{s}")
                    if permute:
                        p_txt, inv_map = permute_prompt(it["prompt"], s)
                    else:
                        p_txt, inv_map = it["prompt"], {l: l for l in LETTERS}
                    ids = list(hf_tok(format_prompt(p_txt), add_special_tokens=False)["input_ids"])
                    limit = min(max_tokens, a.max_seq - len(ids) - 1)
                    seed = 20261231 + idx * 100 + s
                    w0 = time.perf_counter()
                    out, tpf, tdec, aborted = generate_sampled(smp, ids, limit, stop_ids, temp, top_p, seed, should_yield)
                    if aborted:
                        print(f"[{now()}] Yield/pause mid-stream {qid} stream {s}; stream discarded for resume", flush=True)
                        return
                    stopped = bool(out and out[-1] in stop_ids)
                    gen_ids = out[:-1] if stopped else out
                    text = hf_tok.decode(gen_ids, skip_special_tokens=False)
                    raw_letter = extract_letter_think(text)
                    rec = {
                        "id": qid, "stream": s, "shift": s if permute else 0, "seed": seed,
                        "raw_predicted": raw_letter,
                        "mapped_predicted": inv_map.get(raw_letter) if raw_letter else None,
                        "truncated": (not stopped) or ("</think>" not in text),
                        "finish_reason": "eos" if stopped else "length",
                        "prompt_tokens": len(ids), "completion_tokens": len(out),
                        "prefill_s": round(tpf, 3), "decode_s": round(tdec, 3),
                        "decode_tok_s": round(max(len(out) - 1, 0) / max(tdec, 1e-6), 2),
                        "wall_s": round(time.perf_counter() - w0, 3),
                        "logits_mode": smp.mode, "output": text, "completed_at": now(),
                    }
                    sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sf.flush()
                    sdone[(qid, s)] = rec
                    print(f"[{now()}] {qid} stream {s} raw={raw_letter} mapped={rec['mapped_predicted']} trunc={rec['truncated']} toks={len(out)} dec={rec['decode_tok_s']} tok/s ({smp.mode}) ram={ram_guard.mem_available_mib()}MiB", flush=True)
                streams = [sdone[(qid, s)] for s in range(k)]
                voted = majority_vote([x["mapped_predicted"] for x in streams])
                expected = it["reference"]["answer"]
                row = {
                    "id": qid, "category": it["reference"]["category"], "expected": expected,
                    "voted": voted, "correct": voted == expected,
                    "stream0_predicted": streams[0]["mapped_predicted"],
                    "stream0_correct": streams[0]["mapped_predicted"] == expected,
                    "n_truncated": sum(1 for x in streams if x["truncated"]),
                    "total_completion_tokens": sum(x["completion_tokens"] for x in streams),
                    "wall_s": round(sum(x["wall_s"] for x in streams), 3),
                    "streams": [{kk: v for kk, v in x.items() if kk != "output"} for x in streams],
                    "completed_at": now(),
                }
                of.write(json.dumps(row, ensure_ascii=False) + "\n")
                of.flush()
                done[qid] = row
                nc = sum(1 for r in done.values() if r["correct"])
                print(f"[{len(done)}/{len(items)}] {qid} exp={expected} vote={voted} ok={row['correct']} | acc={nc}/{len(done)}", flush=True)

        rows = [done[str(x["id"])] for x in items if str(x["id"]) in done]
        if rows:
            n = len(rows)
            allst = [x for r in rows for x in r["streams"]]
            summary = {
                "stack": "xylolabs_tensix_runner_bfp4_packed", "mode": a.mode, "n": n, "planned": len(items),
                "complete": n == len(items),
                "correct": sum(r["correct"] for r in rows),
                "accuracy": round(sum(r["correct"] for r in rows) / n, 4),
                "stream0_correct": sum(r["stream0_correct"] for r in rows),
                "stream_truncations": sum(1 for x in allst if x["truncated"]), "total_streams": len(allst),
                "mean_decode_tok_s": round(sum(x["completion_tokens"] for x in allst) / max(1e-6, sum(x["decode_s"] for x in allst)), 2),
                "raw_letter_distribution": dict(collections.Counter(x["raw_predicted"] or "unparsed" for x in allst)),
                "updated_at": now(),
            }
            summary["speedup_vs_9_25"] = round(summary["mean_decode_tok_s"] / 9.25, 2)
            json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)
            print("=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    finally:
        guard_stop.set()
        try:
            ttnn.close_device(dev)
        finally:
            ex.close()


if __name__ == "__main__":
    main()
