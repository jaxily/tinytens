#!/usr/bin/env python3
"""Resumable greedy GPQA Diamond runner for the resident traced Qwen3.8-27B decoder on Card 0.

Reuses the frozen 198-question items (seed-20261230 option shuffle) from the Card 1 harness.
Question text and free-form responses stay in this local directory and are never published.
"""
import os, sys, json, time, argparse, hashlib, resource, signal, fcntl
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.expanduser("~/tinytens")
MODES = {
    # name: chat-template kwargs
    "think_xhigh": {},
    "think_medium": {"reasoning_effort": "medium"},
    "think_low": {"reasoning_effort": "low"},
    "nothink": {"enable_thinking": False},
}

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
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])

def trips():
    return int(open("/sys/class/tenstorrent/tenstorrent!0/tt_therm_trip_count").read())

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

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

def card0_holders():
    found = []
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") == "/dev/tenstorrent/0":
                    found.append(int(pid))
                    break
            except OSError:
                pass
    return found

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--tokens", type=int, required=True, help="max new tokens per question")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--items-dir", default=os.path.join(RUNTIME, "out/gpqa-eval/r5"))
    ap.add_argument("--ids", default="", help="comma-separated item ids (pilot subset); default all")
    ap.add_argument("--limit-n", type=int, default=0, help="pilot: first N items")
    a = ap.parse_args()

    if os.environ.get("TT_VISIBLE_DEVICES") != "0":
        raise SystemExit("Run only with TT_VISIBLE_DEVICES=0")
    if available_kib() < 6 * 1024 * 1024:
        raise SystemExit("Available RAM below 6 GiB")
    os.makedirs(a.out_dir, exist_ok=True)
    os.chmod(a.out_dir, 0o700)
    lock = open(os.path.join(a.out_dir, ".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    manifest = json.load(open(os.path.join(a.items_dir, "manifest.json")))
    raw = open(os.path.join(a.items_dir, "items.jsonl"), "rb").read()
    if hashlib.sha256(raw).hexdigest() != manifest["items_sha256"]:
        raise SystemExit("Dataset hash does not match manifest")
    items = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    if a.ids:
        want = a.ids.split(",")
        items = [x for x in items if str(x["id"]) in want]
    elif a.limit_n:
        items = items[: a.limit_n]

    import torch
    torch.set_num_threads(2)
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.join(RUNTIME, "models/qwen38"))
    import ttnn
    from decode_qwen38_card import Qwen38CardDecoder

    tok = AutoTokenizer.from_pretrained(os.path.join(RUNTIME, "weights/qwen38_27b_src"))
    kw = MODES[a.mode]

    def encode(item):
        s = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}],
                                    tokenize=False, add_generation_prompt=True, **kw)
        return list(tok(s, add_special_tokens=False)["input_ids"])

    encoded = {str(x["id"]): encode(x) for x in items}
    lens = sorted(len(v) for v in encoded.values())
    print(json.dumps({"mode": a.mode, "n": len(items), "median_input": lens[len(lens)//2], "max_input": max(lens)}), flush=True)

    stop_ids = {248046, 248044}  # <|im_end|>, <|endoftext|>
    think_end = 248069

    out_path = os.path.join(a.out_dir, "outputs.jsonl")
    rows = read_jsonl(out_path, repair=True)
    if os.path.exists(out_path) and os.path.getsize(out_path):
        with open(out_path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
    done = {str(r["id"]) for r in rows}

    identity = {"model": "qwen38_27b_55bpw_card", "decoder": "decode_qwen38_card FPU DeltaNet + flash-decode attention",
                "mode": a.mode, "template_kwargs": kw, "tokens": a.tokens, "max_len": a.max_len,
                "items_sha256": manifest["items_sha256"], "decoding": "greedy", "device": "0",
                "subset": [str(x["id"]) for x in items] if (a.ids or a.limit_n) else "all198"}
    run_path = os.path.join(a.out_dir, "run.json")
    if os.path.exists(run_path):
        run = json.load(open(run_path))
        if run["identity"] != identity:
            raise SystemExit("Existing output directory belongs to a different run configuration")
    else:
        run = {"identity": identity, "sessions": []}

    pending = [x for x in items if str(x["id"]) not in done]
    if not pending:
        print("All planned items already answered.", flush=True)
        run["status"] = "completed"
        atomic(run_path, run)
        return

    session = {"started_at": now(), "thermal_before": trips(), "available_ram_before_kib": available_kib()}
    run["sessions"].append(session)

    def status(state, **extra):
        run.update(status=state, updated_at=now(), **extra)
        session["peak_host_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        atomic(run_path, run)

    stop_requested = {"value": False}
    def request_stop(signum, frame):
        stop_requested["value"] = True
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    h = card0_holders()
    if h:
        raise SystemExit(f"Card 0 is busy (pids {h})")
    status("loading")
    t_load = time.perf_counter()
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=128 << 20)
    final = "failed"
    try:
        if "/dev/tenstorrent/1" in devices():
            raise SystemExit("Unexpected access to card 1")
        D = Qwen38CardDecoder(dev, os.path.join(RUNTIME, "weights/qwen38_27b_src"),
                              os.path.join(RUNTIME, "weights/qwen38_27b_55bpw_card"),
                              n_layers=64, max_len=a.max_len, load_head=True, use_trace=True)
        session.update(load_seconds=round(time.perf_counter() - t_load, 2),
                       dram_bytes=D.total_dram_bytes, open_devices=devices())
        status("running")
        count = 0
        final = "completed"
        with open(out_path, "a") as out:
            for item in items:
                k = str(item["id"])
                if k in done:
                    continue
                if stop_requested["value"] or os.path.exists(os.path.join(a.out_dir, "PAUSE")) \
                        or os.path.exists(os.path.join(HERE, "PAUSE")):
                    final = "paused"
                    break
                if trips():
                    raise SystemExit("thermal trip")
                ids = encoded[k]
                if len(ids) + 1 > a.max_len:
                    raise SystemExit(f"Prompt does not fit context: {k}")
                limit = min(a.tokens, a.max_len - len(ids))
                D.reset()
                t0 = time.perf_counter()
                for t in ids[:-1]:
                    D.step_argmax(t, use_trace=True)
                nxt = D.step_argmax(ids[-1], use_trace=True)
                ttft = time.perf_counter() - t0
                seq, steps = [], []
                finish = "length"
                think_closed_at = None
                for i in range(limit):
                    seq.append(nxt)
                    if nxt == think_end and think_closed_at is None:
                        think_closed_at = len(seq)
                    if nxt in stop_ids:
                        finish = "eos"
                        break
                    if i % 64 == 63 and trips():
                        raise SystemExit("thermal trip")
                    if i + 1 < limit:
                        t1 = time.perf_counter()
                        nxt = D.step_argmax(nxt, use_trace=True)
                        steps.append(time.perf_counter() - t1)
                elapsed = time.perf_counter() - t0
                cut = seq[:-1] if finish == "eos" else seq
                result = dict(benchmark="gpqa_diamond", id=item["id"],
                              output=tok.decode(cut, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                              input_tokens=len(ids), output_tokens=len(cut),
                              finish_reason=finish, token_limit=limit, ttft_seconds=ttft,
                              time_to_answer_seconds=elapsed,
                              decode_steps=len(steps), decode_seconds=sum(steps),
                              decode_tokens_per_second=(len(steps) / sum(steps)) if steps else None,
                              think_closed_at=think_closed_at,
                              completed_at=now())
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
                done.add(k)
                count += 1
                status("running", answered=len(done))
                print(json.dumps({"id": item["id"], "input_tokens": len(ids), "output_tokens": len(cut),
                                  "finish": finish, "think_closed_at": think_closed_at,
                                  "seconds": round(elapsed, 1),
                                  "decode_tok_s": round(result["decode_tokens_per_second"] or 0, 3)}), flush=True)
        if final == "completed" and trips():
            raise SystemExit("thermal trip")
    finally:
        session.update(ended_at=now(), thermal_after=trips())
        status(final)
        ttnn.close_mesh_device(dev)

if __name__ == "__main__":
    if os.environ.get("GPQA_SUPERVISOR_PID"):
        import ctypes
        parent = int(os.environ["GPQA_SUPERVISOR_PID"])
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent:
            raise SystemExit("Supervisor exited")
    main()

