#!/usr/bin/env python3
"""Detached queue launcher and safety watchdog for DeepSeek-R1-Distill-Llama-70B 16K GPQA reruns.

Order:
  1. Wait for current Card 1 DeepSeek run (ds/ds) to reach 198/198, its processes to exit,
     Card 1 to be free, and its score summary to be written (or 120s grace).
  2. Run B (1-card, Card 1 only): weights/ds70_real (~3.3 bpw), BFP8 KV, 16,384 new tokens,
     max_len 19,200, temp 0.6, top_p 0.95, seed 20261230 -> out/gpqa-eval/ds16k_1card.
     Starts with a 2-question smoke test; aborts Run B if smoke fails.
  3. Wait for BOTH cards free (Qwen on Card 0 complete & exited + Card 0 free + Card 1 free)
     AND 6-bpw weights ready (/mnt/backup/weights/ds70_6bpw/packed.json layers==80 & tables.pt).
  4. Run A (2-card pipeline, Card 0 layers 0..39 + Card 1 layers 40..79 + lm_head):
     /mnt/backup/weights/ds70_6bpw (6.0 bpw), BFP8 KV, 16,384 new tokens, max_len 19,200,
     temp 0.6, top_p 0.95, seed 20261230 -> out/gpqa-eval/ds16k_2card.
     Starts with a 2-question smoke test; aborts Run A if smoke fails.
"""
from __future__ import annotations

import ctypes
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = "/home/jake/tt-metal/python_env/bin/python"
RUNTIME = "/home/jake/tinytens"
RUNNER = os.path.join(ROOT, "run_ds16k.py")
SCORER = os.path.join(ROOT, "r5", "score_gpqa.py")
ITEMS_DIR = os.path.join(ROOT, "ds")
ITEMS_PATH = os.path.join(ITEMS_DIR, "items.jsonl")
LIMIT_SO = "/home/jake/tinytens/out/iq-eval/limit_compile.so"

RUN_B_DIR = os.path.join(ROOT, "ds16k_1card")
RUN_A_DIR = os.path.join(ROOT, "ds16k_2card")
PACKED_B = os.path.join(RUNTIME, "weights/ds70_real")
PACKED_A = "/mnt/backup/weights/ds70_6bpw"

MAX_RESTARTS = 5
FATAL = (
    "non-finite logits", "TT_FATAL", "TT_THROW", "device hung", "Device timeout",
    "bad matmul output", "thermal trip", "Unexpected access to card",
    "Device error", "device error", "TT_ASSERT", "device fault", "Device fault",
    "Watchdog timeout", "watchdog timeout", "arc_msg", "AXI error",
    "Out of Memory", "Context overflow",
)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(now(), msg, flush=True)


def load_json(p: str) -> dict:
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_json(p: str, d: dict) -> None:
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    os.replace(tmp, p)


def mem_mib() -> int:
    with open("/proc/meminfo") as f:
        for l in f:
            if l.startswith("MemAvailable:"):
                return int(l.split()[1]) // 1024
    return 0


def trip(dev_idx: int) -> int:
    with open(f"/sys/class/tenstorrent/tenstorrent!{dev_idx}/tt_therm_trip_count") as f:
        return int(f.read())


def card_holders(dev_idx: int) -> list[int]:
    target = f"/dev/tenstorrent/{dev_idx}"
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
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


def proc_matches(patterns: tuple[str, ...]) -> list[int]:
    out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    pids = []
    me = os.getpid()
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid = int(parts[0])
        if pid == me:
            continue
        cmd = parts[1]
        if any(pat in cmd for pat in patterns):
            pids.append(pid)
    return pids


def count_unique_ids(jsonl_path: str) -> int:
    if not os.path.exists(jsonl_path):
        return 0
    ids = set()
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                ids.add(str(r.get("id", "")))
            except json.JSONDecodeError:
                pass
    ids.discard("")
    return len(ids)


def ds_current_done() -> tuple[bool, str]:
    n = count_unique_ids(os.path.join(ROOT, "ds", "ds", "outputs.jsonl"))
    if n < 198:
        return False, f"current ds at {n}/198"
    procs = proc_matches(("watchdog_gpqa.py", "supervise_iq.py", "out/gpqa-eval/ds/run_iq.py"))
    if procs:
        return False, f"current ds procs still alive: {procs}"
    h1 = card_holders(1)
    if h1:
        return False, f"card 1 still held by {h1}"
    return True, "ready"


def qwen_done() -> tuple[bool, str]:
    n = count_unique_ids(os.path.join(ROOT, "qwen38", "full_think_medium", "outputs.jsonl"))
    if n < 198:
        return False, f"qwen at {n}/198"
    procs = proc_matches(("watchdog_qwen38.py", "run_qwen38_gpqa.py"))
    if procs:
        return False, f"qwen procs still alive: {procs}"
    h0 = card_holders(0)
    if h0:
        return False, f"card 0 still held by {h0}"
    return True, "ready"


def pack_6bpw_ready() -> tuple[bool, str]:
    meta_p = os.path.join(PACKED_A, "packed.json")
    tab_p = os.path.join(PACKED_A, "tables.pt")
    if not os.path.exists(meta_p):
        st = load_json(os.path.join(PACKED_A, "packed.json"))
        # Count completed layer files
        n_layers = sum(1 for i in range(80) if os.path.exists(os.path.join(PACKED_A, f"{i}.pt")))
        return False, f"6bpw packing at {n_layers}/80 layers"
    meta = load_json(meta_p)
    if meta.get("layers") != 80 or not os.path.exists(tab_p):
        return False, f"6bpw incomplete (layers={meta.get('layers')}, tables={os.path.exists(tab_p)})"
    return True, "ready"


def make_env(mode: str, tag: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
    env.update(
        TT_METAL_HOME="/home/jake/tt-metal",
        PYTHONPATH="/home/jake/tt-metal",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        NUMEXPR_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        TT_METAL_JOBS="2",
        CMAKE_BUILD_PARALLEL_LEVEL="2",
        MAKEFLAGS="-j2",
        TT_METAL_LOGS_PATH=f"/tmp/ttlogs-{tag}",
        TT_METAL_LOGGER_LEVEL="FATAL",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        GPQA_SUPERVISOR_PID=str(os.getpid()),
    )
    if mode == "1card":
        env["TT_VISIBLE_DEVICES"] = "1"
    else:
        env.pop("TT_VISIBLE_DEVICES", None)
    if os.path.exists(LIMIT_SO):
        env["LD_PRELOAD"] = LIMIT_SO
    return env


def run_supervised(name: str, mode: str, cmd: list[str], log_path: str, used_devs: list[int],
                   stopping: list[bool]) -> tuple[int, str | None]:
    env = make_env(mode, name)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_start = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    full_cmd = ["nice", "-n", str(max(0, 10 - os.getpriority(os.PRIO_PROCESS, 0)))] + cmd
    with open(log_path, "a") as lf:
        p = subprocess.Popen(full_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    reason = None
    while p.poll() is None:
        time.sleep(2)
        for d in used_devs:
            if trip(d):
                reason = f"card {d} thermal trip"
                break
        if reason is None and mem_mib() < 5120:
            reason = f"low host RAM ({mem_mib()} MiB)"
        if reason is None and mode == "1card":
            # Ensure child tree never opens card 0
            h0 = card_holders(0)
            if p.pid in h0:
                reason = "unexpected card 0 access"
        if reason is not None:
            log(f"[{name}] SAFETY STOP: {reason}")
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            except ProcessLookupError:
                pass
            return -1, reason
    rc = p.returncode
    # Scan newly written log bytes for fatal errors
    try:
        with open(log_path, "rb") as lf:
            lf.seek(log_start)
            tail = lf.read().decode("utf-8", errors="replace")
        for pat in FATAL:
            if pat in tail:
                return rc, f"fatal log pattern: {pat}"
    except OSError:
        pass
    return rc, None


def run_arm(name: str, mode: str, packed: str, recipe: str, out_dir: str,
            state_fn, stopping: list[bool]) -> bool:
    used_devs = [1] if mode == "1card" else [0, 1]
    os.makedirs(out_dir, exist_ok=True)
    smoke_dir = os.path.join(out_dir, "smoke")
    smoke_ok = os.path.join(out_dir, ".smoke_passed")

    if count_unique_ids(os.path.join(out_dir, "outputs.jsonl")) >= 198:
        log(f"[{name}] already complete (198/198)")
        return True

    # Step 1: 2-question smoke test (256 tokens each) before full run
    if not os.path.exists(smoke_ok):
        log(f"[{name}] starting 2-question smoke test")
        state_fn("smoke_test", arm=name)
        smoke_cmd = [
            PY, "-u", RUNNER,
            "--mode", mode, "--packed", packed, "--recipe", recipe,
            "--out-dir", smoke_dir, "--tokens", "256", "--max-len", "19200",
            "--kv-bfp8", "--temperature", "0.6", "--top-p", "0.95",
            "--seed", "20261230", "--max-items", "2",
        ]
        if mode == "2card":
            smoke_cmd += ["--split", "40"]
        rc, fatal = run_supervised(f"{name}-smoke", mode, smoke_cmd,
                                   os.path.join(out_dir, "smoke.log"), used_devs, stopping)
        smoke_n = count_unique_ids(os.path.join(smoke_dir, "outputs.jsonl"))
        if rc != 0 or fatal or smoke_n < 2:
            msg = f"[{name}] smoke test FAILED (rc={rc}, fatal={fatal}, items={smoke_n}/2); aborting {name}"
            log(msg)
            state_fn("smoke_failed", arm=name, reason=msg)
            return False
        open(smoke_ok, "w").write(now() + "\n")
        log(f"[{name}] smoke test PASSED (2/2 items)")

    # Step 2: Full 198-question run with up to MAX_RESTARTS ordinary crash restarts
    restarts = 0
    while not stopping[0]:
        if os.path.exists(os.path.join(out_dir, "PAUSE")) or os.path.exists(os.path.join(ROOT, "PAUSE")):
            log(f"[{name}] PAUSE file present; pausing")
            state_fn("paused", arm=name)
            return False
        done_n = count_unique_ids(os.path.join(out_dir, "outputs.jsonl"))
        if done_n >= 198:
            log(f"[{name}] reached 198/198; scoring")
            subprocess.run([PY, SCORER, out_dir, "--model", "ds70_r1", "--items", ITEMS_PATH], check=False)
            state_fn("arm_completed", arm=name)
            return True
        if mem_mib() < 6144:
            log(f"[{name}] available RAM < 6 GiB ({mem_mib()} MiB); waiting 60s")
            time.sleep(60)
            continue
        state_fn("running", arm=name, done=done_n, restarts=restarts)
        cmd = [
            PY, "-u", RUNNER,
            "--mode", mode, "--packed", packed, "--recipe", recipe,
            "--out-dir", out_dir, "--tokens", "16384", "--max-len", "19200",
            "--kv-bfp8", "--temperature", "0.6", "--top-p", "0.95",
            "--seed", "20261230",
        ]
        if mode == "2card":
            cmd += ["--split", "40"]
        log(f"[{name}] launching full runner (done={done_n}/198, restart={restarts})")
        rc, fatal = run_supervised(name, mode, cmd, os.path.join(out_dir, "run.log"), used_devs, stopping)
        done_n = count_unique_ids(os.path.join(out_dir, "outputs.jsonl"))
        if done_n >= 198:
            log(f"[{name}] completed 198/198; scoring")
            subprocess.run([PY, SCORER, out_dir, "--model", "ds70_r1", "--items", ITEMS_PATH], check=False)
            state_fn("arm_completed", arm=name)
            return True
        if fatal:
            msg = f"[{name}] safety stop latched: {fatal}"
            log(msg)
            state_fn("stopped", arm=name, reason=msg, done=done_n)
            return False
        if stopping[0] or os.path.exists(os.path.join(out_dir, "PAUSE")) or os.path.exists(os.path.join(ROOT, "PAUSE")):
            log(f"[{name}] paused cleanly at {done_n}/198")
            state_fn("paused", arm=name, done=done_n)
            return False
        restarts += 1
        if restarts > MAX_RESTARTS:
            msg = f"[{name}] exceeded MAX_RESTARTS ({MAX_RESTARTS}) at {done_n}/198 (last rc={rc})"
            log(msg)
            state_fn("stopped", arm=name, reason=msg, done=done_n)
            return False
        log(f"[{name}] runner exited rc={rc} at {done_n}/198; restarting ({restarts}/{MAX_RESTARTS}) in 30s")
        time.sleep(30)
    return False


def main() -> None:
    lock = open(os.path.join(ROOT, ".queue_ds16k.lock"), "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another ds16k queue launcher is already running")

    state_path = os.path.join(ROOT, "queue_ds16k.json")
    stopping = [False]

    def state(status: str, arm: str | None = None, **kw) -> None:
        save_json(state_path, dict(status=status, arm=arm, pid=os.getpid(), updated_at=now(), **kw))

    def on_sig(signum, frame):
        stopping[0] = True
        log(f"received signal {signum}; dropping PAUSE files so active question finishes cleanly")
        for d in (RUN_B_DIR, RUN_A_DIR):
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "PAUSE"), "a").close()

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    log("ds16k queue launcher started")

    # Stage 1: Wait for current DeepSeek run on Card 1 to finish & publish
    grace_start = None
    while not stopping[0]:
        ok, why = ds_current_done()
        if ok:
            summary_p = os.path.join(ROOT, "ds", "ds", "gpqa_diamond_summary.json")
            if os.path.exists(summary_p):
                log("current DeepSeek run complete and scored; proceeding to Run B")
                break
            if grace_start is None:
                grace_start = time.time()
                log("current DeepSeek run finished; waiting up to 120s for score publication")
            if time.time() - grace_start >= 120:
                log("120s grace elapsed after current DeepSeek exit; proceeding to Run B")
                break
            state("waiting_for_publish", arm="ds16k_1card", detail="waiting for ds/ds summary")
        else:
            grace_start = None
            state("waiting_for_card1", arm="ds16k_1card", detail=why)
        time.sleep(30)

    if stopping[0]:
        state("paused", detail="stopped while waiting for Card 1")
        return

    # Stage 2: Run B (1-card, Card 1, ~3.3 bpw, BFP8 KV, 16K)
    ok_b = run_arm("ds16k_1card", "1card", PACKED_B, "r5_cal", RUN_B_DIR, state, stopping)
    if stopping[0]:
        return
    if not ok_b:
        log("Run B did not complete; will still check whether Run A can proceed once both cards are free")

    # Stage 3: Wait for BOTH cards free AND 6-bpw weights ready
    while not stopping[0]:
        q_ok, q_why = qwen_done()
        p_ok, p_why = pack_6bpw_ready()
        h1 = card_holders(1)
        if q_ok and p_ok and not h1:
            log("Both cards free and 6-bpw weights ready; proceeding to Run A")
            break
        detail = f"qwen={q_why}; pack={p_why}; card1_holders={h1}"
        state("waiting_for_both_cards", arm="ds16k_2card", detail=detail)
        time.sleep(30)

    if stopping[0]:
        state("paused", detail="stopped while waiting for both cards")
        return

    # Stage 4: Run A (2-card, 6.0 bpw, BFP8 KV, 16K)
    ok_a = run_arm("ds16k_2card", "2card", PACKED_A, "r5_cal_hi", RUN_A_DIR, state, stopping)
    state("completed" if (ok_b and ok_a) else "finished_partial",
          run_b_ok=ok_b, run_a_ok=ok_a)
    log(f"ds16k queue finished: run_b_ok={ok_b}, run_a_ok={ok_a}")


if __name__ == "__main__":
    main()
