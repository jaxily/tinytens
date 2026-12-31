#!/usr/bin/env python3
"""Host RAM guard: abort/pause Card 0 workloads if MemAvailable < 10 GiB (protects Card 1 Run B 6 GiB floor)."""
import os, signal, subprocess, sys, threading, time

MIN_AVAIL_MIB = 10 * 1024  # 10 GiB

def mem_available_mib() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0

def check_ram_or_abort(min_mib: int = MIN_AVAIL_MIB, label: str = "card0") -> int:
    avail = mem_available_mib()
    if avail < min_mib:
        raise SystemExit(f"[RAM_GUARD:{label}] ABORT: MemAvailable={avail} MiB < {min_mib} MiB")
    return avail

def start_guard_thread(min_mib: int = MIN_AVAIL_MIB, interval: float = 0.5, label: str = "card0"):
    stop_evt = threading.Event()
    def _loop():
        while not stop_evt.is_set():
            avail = mem_available_mib()
            if avail < min_mib:
                sys.stderr.write(f"\n[RAM_GUARD:{label}] EMERGENCY ABORT: MemAvailable={avail} MiB < {min_mib} MiB\n")
                sys.stderr.flush()
                os.kill(os.getpid(), signal.SIGKILL)
            stop_evt.wait(interval)
    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return stop_evt

if __name__ == "__main__":
    # Wrapper mode: python3 ram_guard.py [--min-gib 10] -- cmd args...
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-gib", type=float, default=10.0)
    ap.add_argument("--docker-name", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    min_mib = int(a.min_gib * 1024)
    check_ram_or_abort(min_mib, "pre-launch")
    p = subprocess.Popen(cmd, start_new_session=True)
    try:
        while p.poll() is None:
            avail = mem_available_mib()
            if avail < min_mib:
                sys.stderr.write(f"[RAM_GUARD] MemAvailable={avail} MiB < {min_mib} MiB; killing Card 0 job (pid={p.pid})\n")
                sys.stderr.flush()
                if a.docker_name:
                    subprocess.run(["docker", "kill", a.docker_name], check=False)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                sys.exit(137)
            time.sleep(0.5)
        sys.exit(p.returncode)
    except KeyboardInterrupt:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        sys.exit(130)
