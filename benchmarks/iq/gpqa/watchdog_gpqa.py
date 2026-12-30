#!/usr/bin/env python3
"""Detached, resumable GPQA Diamond pipeline: r5 then DeepSeek, Card 1 only."""
import os, sys, json, time, subprocess, fcntl, signal, ctypes
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = "/home/jake/tt-metal/python_env/bin/python"
RUNTIME = "/home/jake/tinytens"
ARMS = [("r5", "r5_cal"), ("ds", "ds70_r1")]
MAX_RESTARTS = 5
FATAL = ("non-finite logits", "TT_FATAL", "TT_THROW", "device hung", "Device timeout",
         "bad matmul output", "thermal trip", "Unexpected access to card 0",
         "Device error", "device error", "TT_ASSERT", "device fault", "Device fault",
         "Watchdog timeout", "watchdog timeout", "arc_msg", "AXI error",
         "Out of Memory")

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
    with open("/proc/meminfo") as f:
        for l in f:
            if l.startswith("MemAvailable:"):
                return int(l.split()[1]) // 1024

def trip():
    with open("/sys/class/tenstorrent/tenstorrent!1/tt_therm_trip_count") as f:
        return int(f.read())

def holders():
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
                if os.readlink(f"/proc/{pid}/fd/{fd}") == "/dev/tenstorrent/1":
                    found.append(int(pid))
                    break
            except OSError:
                pass
    return found

def completed(base, arm):
    p = os.path.join(base, arm, "outputs.jsonl")
    ids = set()
    if os.path.exists(p):
        for line in open(p):
            try:
                if line.strip():
                    r = json.loads(line)
                    if r["benchmark"] == "gpqa_diamond":
                        ids.add(str(r["id"]))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
    expected = {str(x) for x in load(os.path.join(base, "manifest.json"))["benchmarks"]["gpqa_diamond"]["ids"]}
    return ids == expected and len(ids) == 198

def main():
    lock = open(os.path.join(ROOT, ".watchdog.lock"), "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another GPQA watchdog is running")

    state_path = os.path.join(ROOT, "watchdog.json")
    previous = load(state_path)
    # A safety stop remains latched across accidental relaunches.
    if previous.get("status") == "stopped":
        raise SystemExit("Previous safety stop is latched: " + str(previous.get("reason")))
    restarts = previous.get("restarts", {})
    child = [None]
    stopping = [False]

    def state(status, arm=None, **kw):
        save(state_path, dict(status=status, arm=arm, updated_at=now(), pid=os.getpid(),
                              supervisor_pid=child[0].pid if child[0] is not None else None,
                              restarts=restarts, **kw))

    def terminate(signum, frame):
        stopping[0] = True
        log(f"received signal {signum}; requesting pause at the next item boundary")
        for arm, _ in ARMS:
            d = os.path.join(ROOT, arm, arm)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "PAUSE"), "a").close()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def paused(base, arm):
        return stopping[0] or os.path.exists(os.path.join(ROOT, "PAUSE")) or os.path.exists(os.path.join(base, arm, "PAUSE"))

    parent = os.getpid()
    def die_with_parent():
        libc = ctypes.CDLL(None)
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
        if os.getppid() != parent:
            os._exit(1)

    env = os.environ.copy()
    env.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
    env["TT_VISIBLE_DEVICES"] = "1"

    for arm, model in ARMS:
        base = os.path.join(ROOT, arm)
        out = os.path.join(base, arm)
        os.makedirs(out, exist_ok=True)

        while not completed(base, arm):
            if trip():
                state("stopped", arm, reason="card 1 thermal trip")
                log("card 1 thermal trip")
                return
            if paused(base, arm):
                state("paused", arm)
                log("paused")
                return
            h = holders()
            if h:
                # An orphaned runner may still be exiting after its parent died.
                for _ in range(30):
                    time.sleep(1)
                    h = holders()
                    if not h:
                        break
            if h:
                state("blocked", arm, reason="Card 1 is busy", processes=h)
                log(f"Card 1 is busy: {h}")
                return
            if mem() < 6144:
                state("waiting_for_memory", arm)
                log("available RAM below 6 GiB; waiting")
                time.sleep(60)
                continue

            mon = os.path.join(base, arm + "-monitor.json")
            attempt = len(load(os.path.join(out, "run.json")).get("sessions", []))
            if os.path.exists(mon):
                archive = os.path.join(base, f"{arm}-monitor-{int(time.time())}.json")
                os.replace(mon, archive)
            logpath = os.path.join(base, arm + ".log")
            open(logpath, "a").close()
            offset = os.path.getsize(logpath)
            cmd = [PY, "-u", os.path.join(base, "supervise_iq.py"), arm,
                   "--deadline", "2099-01-01T00:00:00-08:00",
                   "--no-shrink", "--no-deepseek-pause"]
            log("starting: " + " ".join(cmd))
            with open(os.path.join(base, "supervisor.log"), "a") as sf:
                child[0] = subprocess.Popen(cmd, cwd=RUNTIME, env=env, stdin=subprocess.DEVNULL,
                                            stdout=sf, stderr=subprocess.STDOUT,
                                            preexec_fn=die_with_parent)
                state("running", arm)
                rc = child[0].wait()
            child[0] = None
            m = load(mon)
            run = load(os.path.join(out, "run.json"))
            status = run.get("status")
            with open(logpath, "rb") as f:
                f.seek(offset)
                text = f.read().decode(errors="replace")
            faults = [x for x in FATAL if x in text]
            if "/dev/tenstorrent/0" in m.get("observed_devices", []):
                faults.append("unexpected card 0 access")
            log(f"{arm} exited rc={rc}, status={status}, monitor={m.get('stop_reason')}, faults={faults}")

            score_rc = subprocess.run(
                ["nice", "-n", "10", PY, os.path.join(ROOT, "r5", "score_gpqa.py"), out, "--model", model],
                stdout=subprocess.DEVNULL).returncode

            if trip() or m.get("stop_reason") or faults:
                reason = m.get("stop_reason") or ("card 1 thermal trip" if trip() else "runner fault: " + ", ".join(faults))
                state("stopped", arm, reason=reason)
                return
            if completed(base, arm):
                if score_rc:
                    state("failed", arm, reason="scoring failed")
                    return
                break
            if paused(base, arm) or status == "paused":
                state("paused", arm)
                return
            if restarts.get(arm, 0) >= MAX_RESTARTS:
                state("failed", arm, reason="restart limit reached")
                log("restart limit reached")
                return
            restarts[arm] = restarts.get(arm, 0) + 1
            state("restarting", arm, reason=f"runner exited rc={rc}, status={status}")
            time.sleep(30)

        rc = subprocess.run(
            ["nice", "-n", "10", PY, os.path.join(ROOT, "r5", "score_gpqa.py"), out, "--model", model],
            stdout=subprocess.DEVNULL).returncode
        if rc:
            state("failed", arm, reason="scoring failed")
            return
        summary = load(os.path.join(out, "gpqa_diamond_summary.json"))
        log(f"{arm} completed: " + json.dumps({k: summary.get(k) for k in
            ["n", "correct", "accuracy", "wilson95", "truncated", "unparsed"]}))
        time.sleep(3)

    state("completed")
    log("all GPQA Diamond runs completed")

if __name__ == "__main__":
    main()
