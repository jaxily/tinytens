#!/usr/bin/env python3
"""Detached overnight supervisor for DeepSeek on Card 0.

Restarts the resumable IQ runner after ordinary crashes. Never restarts after
thermal trips, accelerator faults, memory limits or unexpected device access.
"""
import os, sys, json, time, subprocess, fcntl, signal
from datetime import datetime

BASE = "/home/jake/tinytens/out/ds70/iq"
OUT = os.path.join(BASE, "ds")
PY = "/home/jake/tt-metal/python_env/bin/python"
DEADLINE = datetime.fromisoformat("2026-12-30T06:45:00-08:00").timestamp()

def log(s):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), s, flush=True)

def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}

def mem():
    with open("/proc/meminfo") as f:
        for l in f:
            if l.startswith("MemAvailable:"):
                return int(l.split()[1]) // 1024

def trip():
    with open("/sys/class/tenstorrent/tenstorrent!0/tt_therm_trip_count") as f:
        return int(f.read())

def holders():
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    if os.readlink(f"/proc/{pid}/fd/{fd}") == "/dev/tenstorrent/0":
                        found.append(int(pid))
                        break
                except OSError:
                    pass
        except OSError:
            pass
    return found

def active_pipeline():
    found = []
    mine = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == mine:
            continue
        try:
            argv = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace").split("\0")
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            continue
        scripts = [os.path.join(cwd, a) for a in argv[1:4] if a.endswith(".py")]
        if any(os.path.normpath(s) in (
                BASE + "/run_iq.py", BASE + "/supervise_iq.py",
                "/home/jake/tinytens/out/ds70/pilot/run_pilot.py",
                "/home/jake/tinytens/out/ds70/pilot/supervise.py") for s in scripts):
            found.append(int(pid))
    return found

def state(status, **kw):
    d = dict(status=status, updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
             pid=os.getpid(), restarts=restarts, **kw)
    p = os.path.join(BASE, "watchdog.json")
    with open(p + ".tmp", "w") as f:
        json.dump(d, f, indent=2)
    os.replace(p + ".tmp", p)

restarts = 0

def main():
    global restarts
    lock = open(os.path.join(BASE, ".watchdog.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another DeepSeek watchdog is running")

    child = None
    def terminate(signum, frame):
        log(f"received signal {signum}; requesting stop")
        open(os.path.join(OUT, "PAUSE"), "a").close()
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    os.makedirs(OUT, exist_ok=True)
    bake = load("/home/jake/tinytens/out/ds70/pilot/ds.json")
    if bake.get("status") != "completed" or len(bake.get("tasks", {})) != 5:
        state("blocked", reason="five-task bakeoff is not complete")
        raise SystemExit("Five-task bakeoff is not complete")
    log("bakeoff already completed (5/5); proceeding to IQ")

    while True:
        if time.time() >= DEADLINE:
            state("deadline"); log("deadline reached"); return
        if os.path.exists(os.path.join(OUT, "PAUSE")):
            state("paused"); log("paused"); return
        if trip():
            state("stopped", reason="card 0 thermal trip"); log("thermal trip"); return
        existing = active_pipeline()
        h = holders()
        if existing or h:
            state("blocked", reason="Card 0 or DeepSeek pipeline already busy", processes=sorted(set(existing + h)))
            log(f"not launching: existing={existing}, card 0 holders={h}")
            return
        if mem() < 6144:
            log("available RAM below 6 GiB; waiting")
            state("waiting_for_memory")
            time.sleep(60)
            continue

        mon = os.path.join(BASE, "ds-monitor.json")
        if os.path.exists(mon):
            os.replace(mon, os.path.join(BASE, "ds-monitor-previous.json"))
        cmd = [PY, os.path.join(BASE, "supervise_iq.py"), "ds",
               "--plan-file", os.path.join(BASE, "initial_plan.json"),
               "--deadline", "2026-12-30T06:45:00-08:00",
               "--no-deepseek-pause"]
        env = os.environ.copy()
        env.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
        env["TT_VISIBLE_DEVICES"] = "0"
        log("starting: " + " ".join(cmd))
        child = subprocess.Popen(cmd, cwd="/home/jake/tinytens", env=env, stdin=subprocess.DEVNULL)
        state("running", supervisor_pid=child.pid)
        rc = child.wait()
        m = load(mon)
        run = load(os.path.join(OUT, "run.json"))
        status = run.get("status")
        log(f"runner exited rc={rc}, status={status}, monitor={m.get('stop_reason')}")

        if status in ("completed", "deadline", "paused"):
            state(status); return
        if trip() or m.get("stop_reason"):
            state("stopped", reason=m.get("stop_reason") or "card 0 thermal trip"); return
        if os.path.exists(os.path.join(OUT, "PAUSE")):
            state("paused"); return
        if time.time() >= DEADLINE:
            state("deadline"); return
        if restarts >= 5:
            state("failed", reason="restart limit reached"); log("restart limit reached"); return
        restarts += 1
        state("restarting", reason=f"runner exited rc={rc}, status={status}")
        time.sleep(30)

if __name__ == "__main__":
    main()
