#!/usr/bin/env python3
"""Detached, resumable watchdog for the Qwen3.8-27B GPQA Diamond run on Card 0.

Restarts the runner after ordinary crashes (up to MAX_RESTARTS). Stops for good on
accelerator faults, thermal trips or warnings, host memory limits, or unexpected Card 1
access. Never touches Card 1. A safety stop stays latched in watchdog.json.
"""
import os, sys, json, time, subprocess, fcntl, signal, ctypes, argparse
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.expanduser("~/tinytens")
PY = "/home/jake/tt-metal/python_env/bin/python"
MAX_RESTARTS = 5
TEMP_WARN_MC = 85000
FATAL = ("non-finite logits", "TT_FATAL", "TT_THROW", "device hung", "Device timeout",
         "bad matmul output", "thermal trip", "Unexpected access to card 1",
         "Device error", "device error", "TT_ASSERT", "device fault", "Device fault",
         "Watchdog timeout", "watchdog timeout", "arc_msg", "AXI error", "Out of Memory",
         "failed to initialize FW", "GUARD_KILL", "Prompt does not fit context",
         "different run configuration", "Dataset hash does not match")

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def log(s):
    print(now(), s, flush=True)

def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}

def save(p, d):
    with open(p + ".tmp", "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    os.replace(p + ".tmp", p)

def mem():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) // 1024

def trip():
    return int(open("/sys/class/tenstorrent/tenstorrent!0/tt_therm_trip_count").read())

def temp_mc():
    base = "/sys/class/tenstorrent/tenstorrent!0/device/hwmon"
    for h in os.listdir(base):
        p = os.path.join(base, h, "temp1_input")
        if os.path.exists(p):
            return int(open(p).read())
    return 0

def holders(dev):
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            fds = os.listdir("/proc/%s/fd" % pid)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink("/proc/%s/fd/%s" % (pid, fd)) == dev:
                    found.append(int(pid))
                    break
            except OSError:
                pass
    return found

def answered(out):
    ids = set()
    p = os.path.join(out, "outputs.jsonl")
    if os.path.exists(p):
        for line in open(p):
            try:
                if line.strip():
                    ids.add(str(json.loads(line)["id"]))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
    return ids

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    state_path = os.path.join(HERE, "watchdog.json")
    logpath = os.path.join(HERE, "run.log")
    mon_path = os.path.join(HERE, "monitor.json")

    lock = open(os.path.join(HERE, ".watchdog.lock"), "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another Qwen GPQA watchdog is running")
    previous = load(state_path)
    if previous.get("status") == "stopped":
        raise SystemExit("Previous safety stop is latched: " + str(previous.get("reason")))
    restarts = previous.get("restarts", 0)
    child = [None]
    stopping = [False]

    def state(status, **kw):
        save(state_path, dict(status=status, updated_at=now(), pid=os.getpid(),
                              runner_pid=child[0].pid if child[0] is not None else None,
                              restarts=restarts, mode=a.mode, tokens=a.tokens, max_len=a.max_len,
                              out_dir=out, answered=len(answered(out)), **kw))

    def terminate(signum, frame):
        stopping[0] = True
        log("received signal %d; requesting pause at the next question boundary" % signum)
        open(os.path.join(out, "PAUSE"), "a").close()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def paused():
        return stopping[0] or os.path.exists(os.path.join(HERE, "PAUSE")) or os.path.exists(os.path.join(out, "PAUSE"))

    parent = os.getpid()
    def die_with_parent():
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent:
            os._exit(1)

    env = os.environ.copy()
    env.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
    env.update(TT_VISIBLE_DEVICES="0", TT_METAL_HOME="/home/jake/tt-metal", PYTHONPATH="/home/jake/tt-metal",
               TT_METAL_JOBS="2", CMAKE_BUILD_PARALLEL_LEVEL="2", MAKEFLAGS="-j2",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TT_METAL_LOGS_PATH="/tmp/ttlogs-gpqa-qwen38", GPQA_SUPERVISOR_PID=str(parent))
    lim = os.path.join(RUNTIME, "out/iq-eval/limit_compile.so")
    if os.path.exists(lim):
        env["LD_PRELOAD"] = lim

    while len(answered(out)) < 198:
        if trip():
            state("stopped", reason="card 0 thermal trip"); log("card 0 thermal trip"); return
        if temp_mc() >= TEMP_WARN_MC:
            state("stopped", reason="card 0 ASIC temperature >= 85 C"); log("card 0 temperature warning"); return
        if paused():
            state("paused"); log("paused"); return
        h = holders("/dev/tenstorrent/0")
        for _ in range(30):
            if not h:
                break
            time.sleep(1)
            h = holders("/dev/tenstorrent/0")
        if h:
            state("blocked", reason="Card 0 is busy", processes=h); log("Card 0 is busy: %s" % h); return
        if mem() < 6144:
            state("waiting_for_memory"); log("available RAM below 6 GiB; waiting"); time.sleep(60); continue

        cmd = ["nice", "-n", "19", PY, "-u", os.path.join(HERE, "run_qwen38_gpqa.py"),
               "--mode", a.mode, "--tokens", str(a.tokens), "--max-len", str(a.max_len), "--out-dir", out]
        open(logpath, "a").close()
        offset = os.path.getsize(logpath)
        log("starting: " + " ".join(cmd))
        with open(logpath, "a") as lf:
            child[0] = subprocess.Popen(cmd, cwd=RUNTIME, env=env, stdin=subprocess.DEVNULL,
                                        stdout=lf, stderr=subprocess.STDOUT, preexec_fn=die_with_parent)
        state("running")
        p = child[0]
        stats = dict(peak_rss_mib=0, min_available_ram_mib=mem(), max_asic_temp_mc=0,
                     observed_devices=[], stop_reason=None, thermal_before=trip())
        devs, last_check, start = set(), 0, time.time()

        def stop(reason):
            stats["stop_reason"] = reason
            try:
                p.terminate()  # runner finishes the current question, then exits
                p.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
            except ProcessLookupError:
                pass

        while p.poll() is None:
            time.sleep(2)
            rss = 0
            for pid in [p.pid] + [int(x) for x in os.listdir("/proc") if x.isdigit()
                                  and _ppid(int(x)) == p.pid]:
                try:
                    for l in open("/proc/%d/status" % pid):
                        if l.startswith("VmRSS:"):
                            rss += int(l.split()[1])
                except OSError:
                    pass
                try:
                    for fd in os.listdir("/proc/%d/fd" % pid):
                        try:
                            t = os.readlink("/proc/%d/fd/%s" % (pid, fd))
                        except OSError:
                            continue
                        if t in ("/dev/tenstorrent/0", "/dev/tenstorrent/1"):
                            devs.add(t)
                except OSError:
                    pass
            rss /= 1024
            avail = mem()
            tmc = temp_mc()
            stats["peak_rss_mib"] = round(max(stats["peak_rss_mib"], rss), 1)
            stats["min_available_ram_mib"] = min(stats["min_available_ram_mib"], avail)
            stats["max_asic_temp_mc"] = max(stats["max_asic_temp_mc"], tmc)
            reason = None
            if trip():
                reason = "card 0 thermal trip"
            elif tmc >= TEMP_WARN_MC:
                reason = "card 0 thermal warning: ASIC temperature >= 85 C"
            elif "/dev/tenstorrent/1" in devs:
                reason = "unexpected card 1 access"
            elif rss > 6000:
                reason = "host RSS exceeded 6000 MiB"
            elif avail < 4096:
                reason = "system available RAM below 4 GiB"
            if time.time() - last_check > 5:
                last_check = time.time()
                with open(logpath, "rb") as lf:
                    lf.seek(max(offset, os.path.getsize(logpath) - 200000))
                    text = lf.read().decode(errors="replace")
                for m in FATAL:
                    if m in text and not reason:
                        reason = "runner error: " + m
            stats["observed_devices"] = sorted(devs)
            save(mon_path, stats)
            if reason:
                log("stopping: " + reason)
                stop(reason)
                break
        rc = p.wait()
        child[0] = None
        stats["exit_code"] = rc
        stats["thermal_after"] = trip()
        stats["wall_seconds"] = round(time.time() - start, 1)
        save(mon_path, stats)
        with open(logpath, "rb") as lf:
            lf.seek(offset)
            text = lf.read().decode(errors="replace")
        faults = [m for m in FATAL if m in text]
        run = load(os.path.join(out, "run.json"))
        status = run.get("status")
        n = len(answered(out))
        log("runner exited rc=%s status=%s answered=%d faults=%s monitor=%s" % (rc, status, n, faults, stats["stop_reason"]))
        score(out)
        if stats["stop_reason"] or faults or trip():
            state("stopped", reason=stats["stop_reason"] or ("card 0 thermal trip" if trip() else "runner fault: " + ", ".join(faults)))
            return
        if n >= 198:
            break
        if paused() or status == "paused":
            state("paused"); return
        if restarts >= MAX_RESTARTS:
            state("failed", reason="restart limit reached"); log("restart limit reached"); return
        restarts += 1
        state("restarting", reason="runner exited rc=%s status=%s" % (rc, status))
        time.sleep(30)

    score(out)
    s = load(os.path.join(out, "gpqa_diamond_summary.json"))
    log("completed: " + json.dumps({k: s.get(k) for k in ["n", "correct", "accuracy", "truncated", "unparsed"]}))
    state("completed")

def _ppid(pid):
    try:
        for l in open("/proc/%d/status" % pid):
            if l.startswith("PPid:"):
                return int(l.split()[1])
    except OSError:
        pass
    return -1

def score(out):
    subprocess.run(["nice", "-n", "10", PY, os.path.join(HERE, "score_qwen38_gpqa.py"), out],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

if __name__ == "__main__":
    main()
