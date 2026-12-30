import os, sys, json, time, argparse, hashlib, resource

if os.environ.get("TT_VISIBLE_DEVICES") != "0":
    raise SystemExit("This bakeoff must run with TT_VISIBLE_DEVICES=0")

def available_kib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])

def trips():
    with open("/sys/class/tenstorrent/tenstorrent!0/tt_therm_trip_count") as f:
        return int(f.read())

if available_kib() < 6 * 1024 * 1024:
    raise SystemExit("Available RAM below 6 GiB")

ap = argparse.ArgumentParser()
ap.add_argument("--packed", required=True)
ap.add_argument("--recipe", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"))
ap.add_argument("--tokens", type=int, default=1024)
ap.add_argument("--max-len", type=int, default=1536)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(2)

sys.path.insert(0, "/home/jake/tinytens/probes")
import decode_llama_card as L

torch.set_num_threads(2)
L.thermal = lambda: {"tenstorrent!0": trips()}

def check_thermal():
    t = L.thermal()
    if any(t.values()):
        raise SystemExit(f"thermal trip: {t}")
    return t
L.check_thermal = check_thermal
original_check = check_thermal

# decode_llama_card imported these functions directly; rebind callers as needed.
import decode_8b_card as D8
D8.thermal = L.thermal
D8.check_thermal = check_thermal

options = argparse.Namespace(
    snap=a.packed, config="", recipe=a.recipe, weights="", packed=a.packed,
    synthetic=False, layout="", uniform="bfp4", max_len=a.max_len, cpb=4, sbk=64,
    ring=False, chunk=4, head_fmt="bfp8", head_chunk=32768, kv_bfp8=False,
    sdpa_fp32=False, trace_mb=256, no_verify=False, tokens=a.tokens)

torch.set_grad_enabled(False)
torch.manual_seed(0)
cfg = L.Config(os.path.join(a.packed, "config.json"))
tok = L.load_tokenizer(a.packed)
doc = json.load(open(a.prompts))
items = []
for task in doc["tasks"]:
    formatted = tok.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}],
        tokenize=False, add_generation_prompt=True, date_string="29 Dec 2026")
    ids = tok(formatted, add_special_tokens=False)["input_ids"]
    assert len(ids) + a.tokens <= a.max_len, (task["id"], len(ids))
    items.append((task, formatted, list(ids)))

if a.dry_run:
    for task, formatted, ids in items:
        print(task["id"], len(ids), repr(formatted))
    raise SystemExit(0)

res = {
    "recipe": a.recipe, "weights": a.packed, "device": "0",
    "hardware": "Tenstorrent Blackhole P150a, card 0 (PCIe Gen5 x16)",
    "decoding": "greedy", "max_new_tokens": a.tokens, "max_context": a.max_len,
    "chat_template": "model tokenizer chat template, date_string=29 Dec 2026, no custom system prompt",
    "prompt_provenance": doc["prompt_provenance"],
    "prompts_sha256": hashlib.sha256(open(a.prompts, "rb").read()).hexdigest(),
    "runner_sha256": hashlib.sha256(open(L.__file__, "rb").read()).hexdigest(),
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "available_ram_before_kib": available_kib(),
    "thermal_before": check_thermal(),
    "resource_limits": {"nice": os.getpriority(os.PRIO_PROCESS, 0),
                        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                        "torch_threads": torch.get_num_threads()},
    "tasks": {}, "status": "running"
}

def save():
    res["peak_host_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    os.replace(tmp, a.out)

def devices():
    found = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink("/proc/self/fd/" + fd)
        except OSError:
            continue
        if target in ("/dev/tenstorrent/0", "/dev/tenstorrent/1"):
            found.add(target)
    return sorted(found)

src = L.PackedSource(cfg, options)
res["packed"] = {k: src.meta.get(k) for k in ("repo", "rev", "recipe", "layers", "target_bpw", "head_fmt")}
start = time.perf_counter()
dev = L.ttnn.open_mesh_device(L.ttnn.MeshShape(1, 1), trace_region_size=options.trace_mb << 20)
try:
    opened = devices()
    res["open_devices"] = opened
    if "/dev/tenstorrent/1" in opened:
        raise SystemExit("Unexpected access to card 1")
    D = L.LlamaDecoder(dev, cfg, src, options)
    torch.set_num_threads(2)
    D.forward(items[0][2][0])
    res["load_and_warmup_seconds"] = time.perf_counter() - start
    res.update(dram_bytes=D.dram_bytes, kv_bytes=D.kv_bytes, dram_total=L.S.dram_total(dev), checks=D.checks)
    res["open_devices"] = devices()
    save()

    for task, formatted, ids in items:
        check_thermal()
        D.pos = 0
        seq, decode_times = [], []
        t0 = time.perf_counter()
        for t in ids[:-1]:
            D.forward(t, want_logits=False)
        lg = D.forward(ids[-1])
        stop = "length"
        ttft = None
        for i in range(a.tokens):
            if not torch.isfinite(lg).all():
                raise SystemExit("non-finite logits")
            nxt = int(lg.argmax())
            now = time.perf_counter()
            if i == 0:
                ttft = now - t0
            seq.append(nxt)
            if nxt in L.STOP:
                stop = "eos"
                break
            if i % 32 == 31:
                check_thermal()
            if i + 1 < a.tokens:
                t1 = time.perf_counter()
                lg = D.forward(nxt)
                decode_times.append(time.perf_counter() - t1)
        elapsed = time.perf_counter() - t0
        cut = seq[:-1] if stop == "eos" else seq
        text = tok.decode(cut, clean_up_tokenization_spaces=False)
        result = {
            "title": task["title"], "prompt": task["prompt"], "formatted_prompt": formatted,
            "input_tokens": len(ids), "output_tokens": len(cut),
            "generated_tokens_including_stop": len(seq),
            "finish_reason": stop, "output": text, "output_ids": seq,
            "ttft_seconds": ttft, "time_to_answer_seconds": elapsed,
            "decode_tokens_per_second": (len(decode_times) / sum(decode_times)) if decode_times else None,
            "end_to_end_tokens_per_second": len(cut) / elapsed,
            "decode_median_ms": float(L.np.median(decode_times) * 1000) if decode_times else None,
            "decode_seconds": sum(decode_times), "decode_steps": len(decode_times),
        }
        res["tasks"][task["id"]] = result
        save()
        print(json.dumps({"task": task["id"], "finish": stop, "input": len(ids), "output": len(cut),
                          "ttft": ttft, "seconds": elapsed, "tok_s": result["decode_tokens_per_second"]}), flush=True)
        check_thermal()
    res["status"] = "completed"
finally:
    if res["status"] != "completed":
        res["status"] = "interrupted_or_failed"
    res["thermal_after"] = L.thermal()
    res["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    L.ttnn.close_mesh_device(dev)
    save()
