#!/usr/bin/env python3
"""Resumable GPQA Diamond runner for DeepSeek-R1-Distill-Llama-70B (1-card or 2-card, BFP8 KV, top-p sampling)."""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import resource
import signal
import sys
import time
from datetime import datetime

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DS_DIR = os.path.join(HERE, "ds")


def atomic(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def read_jsonl(path: str, repair: bool = False) -> list[dict]:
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


def available_kib() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return 0


def trips(dev_idx: int) -> int:
    with open(f"/sys/class/tenstorrent/tenstorrent!{dev_idx}/tt_therm_trip_count") as f:
        return int(f.read())


def key(x: dict) -> tuple[str, str]:
    return x["benchmark"], str(x["id"])


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sample_top_p(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator) -> int:
    if temperature <= 0.0:
        return int(logits.argmax())
    scaled = logits.float() / temperature
    probs = torch.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = (cdf - sorted_probs) > top_p
        sorted_probs[mask] = 0.0
        s = sorted_probs.sum()
        if s <= 0 or not torch.isfinite(s):
            return int(logits.argmax())
        sorted_probs /= s
        pick = int(torch.multinomial(sorted_probs, 1, generator=gen))
        return int(sorted_idx[pick])
    return int(torch.multinomial(probs, 1, generator=gen))


def item_seed(base_seed: int, item_id: str) -> int:
    h = hashlib.sha256(f"{base_seed}:{item_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFFFFFFFFFF


def card_holders(dev_idx: int) -> list[int]:
    target = f"/dev/tenstorrent/{dev_idx}"
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    found.append(int(pid))
                    break
            except OSError:
                pass
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--recipe", default="r5_cal")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runtime", default=os.path.expanduser("~/tinytens"))
    ap.add_argument("--items-dir", default=DEFAULT_DS_DIR)
    ap.add_argument("--mode", choices=["1card", "2card"], required=True)
    ap.add_argument("--split", type=int, default=40)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--max-len", type=int, default=19200)
    ap.add_argument("--kv-bfp8", action="store_true", default=True)
    ap.add_argument("--no-kv-bfp8", dest="kv_bfp8", action="store_false")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--max-items", type=int, default=0, help="If >0, stop after this many items (for smoke test)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not a.dry_run:
        if a.mode == "1card" and os.environ.get("TT_VISIBLE_DEVICES") != "1":
            raise SystemExit("1card mode requires TT_VISIBLE_DEVICES=1")
        if available_kib() < 6 * 1024 * 1024:
            raise SystemExit("Available RAM below 6 GiB")

    os.makedirs(a.out_dir, exist_ok=True)
    lock = open(os.path.join(a.out_dir, ".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    manifest_path = os.path.join(a.items_dir, "manifest.json")
    items_path = os.path.join(a.items_dir, "items.jsonl")
    manifest = json.load(open(manifest_path))
    raw = open(items_path, "rb").read()
    items_sha = hashlib.sha256(raw).hexdigest()
    if items_sha != manifest["items_sha256"]:
        raise SystemExit("Dataset hash does not match manifest")
    items = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]

    sys.path.insert(0, os.path.join(a.runtime, "probes"))
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)

    from decode_llama_card import STOP, load_tokenizer

    tok = load_tokenizer(a.packed if os.path.exists(os.path.join(a.packed, "tokenizer.json")) else os.path.join(a.runtime, "weights/ds70_real"))
    deepseek = "<｜User｜>" in (getattr(tok, "chat_template", None) or "")
    if not deepseek:
        raise SystemExit("Expected DeepSeek chat template in tokenizer")

    def encode(item: dict) -> list[int]:
        s = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}],
                                    tokenize=False, add_generation_prompt=True)
        return list(tok(s, add_special_tokens=False)["input_ids"])

    encoded = {key(x): encode(x) for x in items}
    lens = sorted(len(v) for v in encoded.values())
    overflow = [key(x) for x in items if len(encoded[key(x)]) + a.tokens > a.max_len]
    print(json.dumps({
        "mode": a.mode, "packed": a.packed, "recipe": a.recipe,
        "tokens": a.tokens, "max_len": a.max_len, "kv_bfp8": a.kv_bfp8,
        "temperature": a.temperature, "top_p": a.top_p, "seed": a.seed,
        "n_items": len(items), "median_input": lens[len(lens) // 2], "max_input": max(lens),
        "context_overflow": overflow,
    }), flush=True)
    if overflow:
        raise SystemExit(f"Context overflow for {len(overflow)} items; raise --max-len")
    if a.dry_run:
        # Verify sampling function deterministically on synthetic logits
        g1 = torch.Generator().manual_seed(item_seed(a.seed, str(items[0]["id"])))
        g2 = torch.Generator().manual_seed(item_seed(a.seed, str(items[0]["id"])))
        z = torch.randn(1000, generator=torch.Generator().manual_seed(42))
        s1 = sample_top_p(z, a.temperature, a.top_p, g1)
        s2 = sample_top_p(z, a.temperature, a.top_p, g2)
        assert s1 == s2, (s1, s2)
        print(json.dumps({"dry_run": "ok", "sample_repro": s1, "first_prompt_tokens": len(encoded[key(items[0])])}), flush=True)
        return

    out_path = os.path.join(a.out_dir, "outputs.jsonl")
    rows = read_jsonl(out_path, repair=True)
    if os.path.exists(out_path) and os.path.getsize(out_path):
        with open(out_path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
    done = {key(r): r for r in rows}

    identity = {
        "mode": a.mode,
        "split": a.split if a.mode == "2card" else None,
        "recipe": a.recipe,
        "packed": a.packed,
        "tokens": a.tokens,
        "max_len": a.max_len,
        "kv_bfp8": a.kv_bfp8,
        "items_sha256": items_sha,
        "decoding": {"temperature": a.temperature, "top_p": a.top_p, "seed": a.seed},
    }
    run_path = os.path.join(a.out_dir, "run.json")
    if os.path.exists(run_path):
        run = json.load(open(run_path))
        if run["identity"] != identity:
            raise SystemExit("Existing output directory belongs to a different run configuration")
    else:
        run = {"identity": identity, "sessions": []}

    target_items = items[:a.max_items] if a.max_items > 0 else items
    pending = [x for x in target_items if key(x) not in done]
    if not pending:
        print("All target items already answered.", flush=True)
        return

    used_devs = [1] if a.mode == "1card" else [0, 1]
    for d in used_devs:
        h = card_holders(d)
        if h:
            raise SystemExit(f"Card {d} is busy (pids {h})")

    def thermal() -> dict[str, int]:
        return {f"tenstorrent!{d}": trips(d) for d in used_devs}

    def check_thermal() -> dict[str, int]:
        t = thermal()
        if any(t.values()):
            raise SystemExit(f"thermal trip: {t}")
        return t

    session = {
        "started_at": now(),
        "devices": used_devs,
        "thermal_before": check_thermal(),
        "available_ram_before_kib": available_kib(),
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
    }
    run["sessions"].append(session)

    def status(state: str, **extra) -> None:
        run.update(status=state, updated_at=now(), **extra)
        session["peak_host_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        atomic(run_path, run)

    stop_requested = {"value": False}
    def request_stop(signum, frame):
        stop_requested["value"] = True
    signal.signal(signal.SIGUSR1, request_stop)

    status("loading")
    t_load = time.perf_counter()
    dev = None
    D = None
    final = "failed"
    try:
        if a.mode == "1card":
            import decode_llama_card as L
            import decode_8b_card as D8
            L.thermal = D8.thermal = thermal
            L.check_thermal = D8.check_thermal = check_thermal
            options = argparse.Namespace(
                snap=a.packed, config="", recipe=a.recipe, weights="", packed=a.packed,
                synthetic=False, layout="", uniform="bfp4", max_len=a.max_len, cpb=4, sbk=64,
                ring=False, chunk=4, head_fmt="bfp8", head_chunk=32768, kv_bfp8=a.kv_bfp8,
                sdpa_fp32=False, trace_mb=256, no_verify=False, tokens=a.tokens,
            )
            cfg = L.Config(os.path.join(a.packed, "config.json"))
            src = L.PackedSource(cfg, options)
            dev = L.ttnn.open_mesh_device(L.ttnn.MeshShape(1, 1), trace_region_size=options.trace_mb << 20)
            # Verify card 0 was not opened
            for fd in os.listdir("/proc/self/fd"):
                try:
                    if os.readlink(f"/proc/self/fd/{fd}") == "/dev/tenstorrent/0":
                        raise SystemExit("Unexpected access to card 0")
                except OSError:
                    pass
            D = L.LlamaDecoder(dev, cfg, src, options)
            torch.set_num_threads(2)
            D.forward(encoded[key(pending[0])][0])
            session.update(
                load_and_warmup_seconds=round(time.perf_counter() - t_load, 2),
                dram_bytes=D.dram_bytes, kv_bytes=D.kv_bytes, checks=D.checks,
                open_devices=["/dev/tenstorrent/1"],
            )
        else:
            from decode_llama_2card import PipelineLlamaDecoder
            D = PipelineLlamaDecoder(
                packed=a.packed, recipe=a.recipe, max_len=a.max_len, tokens=a.tokens,
                kv_bfp8=a.kv_bfp8, split=a.split, head_fmt="bfp8", trace_mb=256, no_verify=False,
            )
            D.reset()
            D.forward(encoded[key(pending[0])][0])
            session.update(
                load_and_warmup_seconds=round(time.perf_counter() - t_load, 2),
                dram_bytes=D.dram_bytes, kv_bytes=D.kv_bytes, checks=D.checks,
                open_devices=D.open_devices,
            )

        status("running")
        stop_ids = set(STOP)
        if tok.eos_token_id is not None:
            stop_ids.add(int(tok.eos_token_id))

        count = 0
        with open(out_path, "a", encoding="utf-8") as out:
            for item in target_items:
                k = key(item)
                if k in done:
                    continue
                if stop_requested["value"] or os.path.exists(os.path.join(a.out_dir, "PAUSE")) or os.path.exists(os.path.join(HERE, "PAUSE")):
                    final = "paused"
                    break
                check_thermal()
                ids = encoded[k]
                limit = min(a.tokens, a.max_len - len(ids))
                gen = torch.Generator().manual_seed(item_seed(a.seed, str(item["id"])))
                t0 = time.perf_counter()
                if a.mode == "1card":
                    D.pos = 0
                    for t in ids[:-1]:
                        D.forward(t, want_logits=False)
                    lg = D.forward(ids[-1])
                else:
                    D.reset()
                    lg = D.prefill(ids)
                ttft = time.perf_counter() - t0
                seq, steps = [], []
                finish = "length"
                for i in range(limit):
                    if not torch.isfinite(lg).all():
                        raise SystemExit(f"non-finite logits on {k} step {i}")
                    nxt = sample_top_p(lg, a.temperature, a.top_p, gen)
                    seq.append(nxt)
                    if nxt in stop_ids:
                        finish = "eos"
                        break
                    if (i + 1) % 256 == 0:
                        check_thermal()
                    if i + 1 < limit:
                        t1 = time.perf_counter()
                        lg = D.forward(nxt)
                        steps.append(time.perf_counter() - t1)
                elapsed = time.perf_counter() - t0
                cut = seq[:-1] if finish == "eos" else seq
                result = dict(
                    benchmark=item["benchmark"], id=item["id"],
                    output=tok.decode(cut, clean_up_tokenization_spaces=False),
                    input_tokens=len(ids), output_tokens=len(cut),
                    finish_reason=finish, token_limit=limit,
                    seed=item_seed(a.seed, str(item["id"])),
                    ttft_seconds=ttft, time_to_answer_seconds=elapsed,
                    decode_steps=len(steps), decode_seconds=sum(steps),
                    decode_tokens_per_second=(len(steps) / sum(steps)) if steps else None,
                    completed_at=now(),
                )
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
                done[k] = result
                count += 1
                if count % 5 == 0:
                    status("running", done=len(done))
                print(json.dumps({
                    "benchmark": item["benchmark"], "id": item["id"],
                    "done": len(done), "output_tokens": len(cut),
                    "finish": finish, "seconds": round(elapsed, 2),
                    "tok_s": round(result["decode_tokens_per_second"], 2) if result["decode_tokens_per_second"] else None,
                }), flush=True)
            else:
                final = "completed"
        if final == "completed":
            check_thermal()
    finally:
        session.update(ended_at=now(), thermal_after=thermal())
        status(final, done=len(done))
        if D is not None:
            try:
                D.close()
            except Exception:
                pass
        if dev is not None:
            import decode_llama_card as L
            L.ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    if os.environ.get("GPQA_SUPERVISOR_PID"):
        parent = int(os.environ["GPQA_SUPERVISOR_PID"])
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent:
            raise SystemExit("Supervisor exited")
    main()
