#!/usr/bin/env python3
"""Resumable greedy GPQA Diamond runner for TinyTens on Card 1."""
import os, sys, json, time, argparse, hashlib, resource, signal, math
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["gpqa_diamond"]
PRIOR = {"gpqa_diamond": 60.0, "humaneval": 28.0, "ifeval": 42.0, "gsm8k": 25.0, "mmlu_pro": 48.0, "math": 52.0}

def atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)

def read_jsonl(path, repair=False):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "rb") as f:
        data = f.read()
    offset = 0
    for line in data.splitlines(keepends=True):
        try:
            if line.strip():
                rows.append(json.loads(line))
        except json.JSONDecodeError:
            if repair and offset + len(line) == len(data):
                with open(path, "r+b") as f:
                    f.truncate(offset)
                break
            raise
        offset += len(line)
    return rows

def available_kib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])

def trips():
    with open("/sys/class/tenstorrent/tenstorrent!1/tt_therm_trip_count") as f:
        return int(f.read())

def key(x):
    return x["benchmark"], str(x["id"])

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packed", default="weights/llama70b_real")
    ap.add_argument("--recipe", default="r5_cal")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runtime", default=os.path.expanduser("~/tinytens"))
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--deadline", default="2099-01-01T00:00:00-08:00")
    ap.add_argument("--plan-file", default="", help="reuse an existing active-subset plan")
    ap.add_argument("--no-shrink", action="store_true", default=True)
    ap.add_argument("--no-deepseek-pause", action="store_true", default=True)
    ap.add_argument("--stop-after-benchmark", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if os.environ.get("TT_VISIBLE_DEVICES") != "1":
        raise SystemExit("Run only with TT_VISIBLE_DEVICES=1")
    if available_kib() < 6 * 1024 * 1024:
        raise SystemExit("Available RAM below 6 GiB")
    os.makedirs(a.out_dir, exist_ok=True)

    import fcntl
    lock = open(os.path.join(a.out_dir, ".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    manifest_path = os.path.join(HERE, "manifest.json")
    manifest = json.load(open(manifest_path))
    raw = open(os.path.join(HERE, "items.jsonl"), "rb").read()
    if hashlib.sha256(raw).hexdigest() != manifest["items_sha256"]:
        raise SystemExit("Dataset hash does not match manifest")
    items = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]

    out_path = os.path.join(a.out_dir, "outputs.jsonl")
    rows = read_jsonl(out_path, repair=True)
    if os.path.exists(out_path) and os.path.getsize(out_path):
        with open(out_path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
    done = {key(r): r for r in rows}
    run_path = os.path.join(a.out_dir, "run.json")
    plan_path = os.path.join(a.out_dir, "plan.json")
    if os.path.exists(plan_path):
        plan = json.load(open(plan_path))
    elif a.plan_file:
        plan = json.load(open(a.plan_file))
    else:
        plan = {"seed": manifest["seed"], "items_sha256": manifest["items_sha256"],
                "active": {b: list(manifest["benchmarks"][b]["ids"]) for b in ORDER},
                "changes": []}
    if plan["items_sha256"] != manifest["items_sha256"]:
        raise SystemExit("Plan does not match dataset")

    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    sys.path.insert(0, os.path.join(a.runtime, "probes"))
    import decode_llama_card as L
    import decode_8b_card as D8
    import numpy as np
    torch.set_num_threads(2)

    def thermal():
        return {"tenstorrent!1": trips()}
    def check_thermal():
        t = thermal()
        if any(t.values()):
            raise SystemExit(f"thermal trip: {t}")
        return t
    L.thermal = D8.thermal = thermal
    L.check_thermal = D8.check_thermal = check_thermal

    tok = L.load_tokenizer(a.packed)
    deepseek = "<｜User｜>" in (getattr(tok, "chat_template", None) or "")

    def encode(item):
        kw = {} if deepseek else {"date_string": "29 Dec 2026"}
        s = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}],
                                   tokenize=False, add_generation_prompt=True, **kw)
        return list(tok(s, add_special_tokens=False)["input_ids"])

    encoded = {key(x): encode(x) for x in items}
    overflow = [x for x in items if len(encoded[key(x)]) + a.tokens > a.max_len]
    for b in ORDER:
        lens = sorted(len(encoded[key(x)]) for x in items if x["benchmark"] == b)
        print(json.dumps({"benchmark": b, "n": len(lens), "median_input": lens[len(lens)//2],
                          "max_input": max(lens)}), flush=True)
    print(json.dumps({"context_overflow": [key(x) for x in overflow]}), flush=True)
    if a.dry_run:
        for b in ORDER:
            x = next(x for x in items if x["benchmark"] == b)
            print(tok.decode(encoded[key(x)]), flush=True)
        return

    identity = {"recipe": a.recipe, "packed": a.packed, "tokens": a.tokens,
                "max_len": a.max_len, "items_sha256": manifest["items_sha256"],
                "decoding": "greedy"}
    if os.path.exists(run_path):
        run = json.load(open(run_path))
        if run["identity"] != identity:
            raise SystemExit("Existing output directory belongs to a different run configuration")
    else:
        run = {"identity": identity, "sessions": [], "deepseek_notified": False}

    deadline = datetime.fromisoformat(a.deadline).timestamp()

    def active_items():
        active = {b: set(map(str, plan["active"][b])) for b in ORDER}
        return [x for x in items if str(x["id"]) in active[x["benchmark"]]]

    pending = [x for x in active_items() if key(x) not in done]
    if not pending:
        print("All planned items already answered.", flush=True)
        return

    session = {"started_at": now(), "device": "1", "thermal_before": check_thermal(),
               "available_ram_before_kib": available_kib(),
               "nice": os.getpriority(os.PRIO_PROCESS, 0),
               "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
               "runner_sha256": hashlib.sha256(open(L.__file__, "rb").read()).hexdigest()}
    run["sessions"].append(session)

    def status(state, **extra):
        run.update(status=state, updated_at=now(), **extra)
        session["peak_host_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        atomic(run_path, run)

    stop_requested = {"value": False}
    def request_stop(signum, frame):
        stop_requested["value"] = True
    signal.signal(signal.SIGUSR1, request_stop)

    def deepseek_ready():
        try:
            p = os.path.join(a.runtime, "weights/ds70_real/packed.json")
            if not os.path.exists(p):
                return False
            if json.load(open(p)).get("layers") != 80:
                return False
            return any(l.startswith("END_TRACK2 rc=0") for l in
                       open(os.path.join(a.runtime, "out/both_70b.status")))
        except (OSError, ValueError):
            return False

    def estimate(b):
        vals = [r["time_to_answer_seconds"] for r in done.values() if r["benchmark"] == b]
        # Blend with a prior so a few early items do not dominate.
        return (sum(vals) + 5 * PRIOR[b]) / (len(vals) + 5)

    def rebalance(current):
        if a.no_shrink:
            return
        costs={b:estimate(b) for b in ORDER}
        full={b:[x for x in items if x["benchmark"]==b] for b in ORDER}
        active={b:set(map(str,plan["active"][b])) for b in ORDER}
        available=deadline-time.time()-180

        # Base costs on the current active subsets.
        def cost():
            return sum(costs[b] for b in ORDER for x in full[b]
                       if str(x["id"]) in active[b] and key(x) not in done)

        projected=cost()
        # Gather a few measurements before making the first reduction.
        if not plan["changes"] and len(done)<15:
            return

        if projected > available:
            later=[b for b in ORDER if ORDER.index(b)>ORDER.index(current)]
            def remaining(b):
                return [x for x in full[b] if str(x["id"]) in active[b] and key(x) not in done]
            # Reduce later benchmarks first, preserving the current benchmark.
            later_cost=sum(len(remaining(b))*costs[b] for b in later)
            if later_cost:
                projected_after=projected
                excess=projected-available
                for b in later:
                    rem=remaining(b)
                    share=excess/later_cost
                    minimum=min(len(rem),20)
                    remove=min(max(0,len(rem)-minimum),int(math.ceil(len(rem)*share)))
                    for x in (rem[-remove:] if remove else []):
                        active[b].remove(str(x["id"]))
            if cost()>available:
                rem=remaining(current)
                excess=cost()-available
                remove=min(len(rem),int(math.ceil(excess/costs[current])))
                # Always allow the current item unless the deadline has passed.
                remove=min(remove,max(0,len(rem)-1))
                for x in (rem[-remove:] if remove else []):
                    active[current].remove(str(x["id"]))
        elif plan["changes"]:
            # Restore original items when measured throughput leaves spare time.
            spare=available-projected-900
            later=[b for b in ORDER if ORDER.index(b)>=ORDER.index(current)]
            added=True
            while spare>0 and added:
                added=False
                for b in later:
                    candidate=next((x for x in full[b] if str(x["id"]) not in active[b]),None)
                    if candidate is not None and costs[b]<=spare:
                        active[b].add(str(candidate["id"]))
                        spare-=costs[b]
                        added=True

        change={"at":now(),"current":current,"projected_seconds":round(projected),
                "available_seconds":round(available),"counts":{}}
        for b in ORDER:
            new=[x["id"] for x in full[b] if str(x["id"]) in active[b]]
            old=plan["active"][b]
            if len(new)!=len(old):
                change["counts"][b]=[len(old),len(new)]
                plan["active"][b]=new
        if change["counts"]:
            plan["changes"].append(change)
            atomic(plan_path,plan)
            print(json.dumps({"plan_change":change}),flush=True)

    options = argparse.Namespace(
        snap=a.packed, config="", recipe=a.recipe, weights="", packed=a.packed,
        synthetic=False, layout="", uniform="bfp4", max_len=a.max_len, cpb=4, sbk=64,
        ring=False, chunk=4, head_fmt="bfp8", head_chunk=32768, kv_bfp8=False,
        sdpa_fp32=False, trace_mb=256, no_verify=False, tokens=a.tokens)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    cfg = L.Config(os.path.join(a.packed, "config.json"))
    src = L.PackedSource(cfg, options)

    def devices():
        found = set()
        for fd in os.listdir("/proc/self/fd"):
            try:
                t = os.readlink("/proc/self/fd/" + fd)
            except OSError:
                continue
            if t in ("/dev/tenstorrent/0", "/dev/tenstorrent/1"):
                found.add(t)
        return sorted(found)

    atomic(plan_path, plan)
    status("loading")
    start = time.perf_counter()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if target == "/dev/tenstorrent/1":
                raise SystemExit(f"Card 1 is busy (pid {pid})")
    dev = L.ttnn.open_mesh_device(L.ttnn.MeshShape(1, 1), trace_region_size=options.trace_mb << 20)
    final = "failed"
    try:
        if "/dev/tenstorrent/0" in devices():
            raise SystemExit("Unexpected access to card 0")
        D = L.LlamaDecoder(dev, cfg, src, options)
        torch.set_num_threads(2)
        D.forward(encoded[key(pending[0])][0])
        session.update(load_and_warmup_seconds=time.perf_counter()-start,
                       dram_bytes=D.dram_bytes, kv_bytes=D.kv_bytes, checks=D.checks,
                       open_devices=devices())
        status("running")
        stop_ids = set(L.STOP)
        if tok.eos_token_id is not None:
            stop_ids.add(int(tok.eos_token_id))

        previous = None
        count = 0
        with open(out_path, "a") as out:
            for item in items:
                b = item["benchmark"]
                k = key(item)
                if k in done or str(item["id"]) not in set(map(str, plan["active"][b])):
                    continue
                if previous is not None and b != previous:
                    print(json.dumps({"benchmark_completed": previous}), flush=True)
                    if a.stop_after_benchmark:
                        final = "benchmark_boundary"
                        break
                if time.time() >= deadline:
                    final = "deadline"
                    break
                if stop_requested["value"] or (os.path.exists(os.path.join(a.out_dir, "PAUSE")) or os.path.exists(os.path.join(os.path.dirname(HERE), "PAUSE"))):
                    final = "paused"
                    break
                if not a.no_deepseek_pause and not run.get("deepseek_notified") and deepseek_ready():
                    run["deepseek_notified"] = True
                    run["deepseek_detected_at"] = now()
                    final = "deepseek_ready"
                    break
                if b != previous or count % 30 == 0:
                    rebalance(b)
                    if str(item["id"]) not in set(map(str, plan["active"][b])):
                        continue
                previous = b
                check_thermal()
                ids = encoded[k]
                if len(ids) + 1 > a.max_len:
                    raise SystemExit(f"Prompt does not fit context: {k}")
                limit = min(a.tokens, a.max_len-len(ids))
                D.pos = 0
                t0 = time.perf_counter()
                for t in ids[:-1]:
                    D.forward(t, want_logits=False)
                lg = D.forward(ids[-1])
                seq, steps = [], []
                finish = "length"
                for i in range(limit):
                    if not torch.isfinite(lg).all():
                        raise SystemExit("non-finite logits")
                    nxt = int(lg.argmax())
                    if i == 0:
                        ttft = time.perf_counter()-t0
                    seq.append(nxt)
                    if nxt in stop_ids:
                        finish = "eos"
                        break
                    if i % 32 == 31:
                        check_thermal()
                    if i+1 < limit:
                        t1 = time.perf_counter()
                        lg = D.forward(nxt)
                        steps.append(time.perf_counter()-t1)
                elapsed = time.perf_counter()-t0
                cut = seq[:-1] if finish == "eos" else seq
                result = dict(benchmark=b, id=item["id"],
                              output=tok.decode(cut, clean_up_tokenization_spaces=False),
                              input_tokens=len(ids), output_tokens=len(cut),
                              finish_reason=finish, token_limit=limit, ttft_seconds=ttft,
                              time_to_answer_seconds=elapsed,
                              decode_steps=len(steps), decode_seconds=sum(steps),
                              decode_tokens_per_second=(len(steps)/sum(steps)) if steps else None,
                              completed_at=now())
                out.write(json.dumps(result, ensure_ascii=False)+"\n")
                out.flush()
                os.fsync(out.fileno())
                done[k] = result
                count += 1
                if count % 5 == 0:
                    status("running", current_benchmark=b)
                print(json.dumps({"benchmark": b, "id": item["id"], "output_tokens": len(cut),
                                  "finish": finish, "seconds": round(elapsed, 2)}), flush=True)
            else:
                final = "completed"
        if final == "completed":
            check_thermal()
    finally:
        session.update(ended_at=now(), thermal_after=thermal())
        status(final)
        L.ttnn.close_mesh_device(dev)

if __name__ == "__main__":
    if os.environ.get("GPQA_SUPERVISOR_PID"):
        import ctypes
        parent = int(os.environ["GPQA_SUPERVISOR_PID"])
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent:
            raise SystemExit("Supervisor exited")
    main()
