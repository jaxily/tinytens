import os, shutil, json
root="/home/jake/tinytens/out/gpqa-eval"
src="/home/jake/tinytens/out/iq-eval"

def replace(s,a,b):
    if a not in s:
        raise SystemExit("missing text: "+repr(a))
    return s.replace(a,b)

run0=open(src+"/run_iq.py").read()
sup0=open(src+"/supervise_iq.py").read()

for arm in ("r5","ds"):
  base=os.path.join(root,arm)
  os.makedirs(os.path.join(base,arm),exist_ok=True)
  os.chmod(base,0o700)
  if arm=="ds":
    for f in ("items.jsonl","manifest.json"):
      shutil.copy2(os.path.join(root,"r5",f),os.path.join(base,f))
  s=run0
  s=replace(s,'"""Resumable greedy standard-benchmark runner for TinyTens on Card 1."""',
            '"""Resumable greedy GPQA Diamond runner for TinyTens on Card 1."""')
  s=replace(s,'ORDER = ["humaneval", "ifeval", "gsm8k", "mmlu_pro", "math"]','ORDER = ["gpqa_diamond"]')
  s=replace(s,'PRIOR = {','PRIOR = {"gpqa_diamond": 60.0, ')
  s=replace(s,'default="2026-12-30T06:55:00-08:00"','default="2099-01-01T00:00:00-08:00"')
  s=replace(s,'ap.add_argument("--no-shrink", action="store_true")','ap.add_argument("--no-shrink", action="store_true", default=True)')
  s=replace(s,'ap.add_argument("--no-deepseek-pause", action="store_true")','ap.add_argument("--no-deepseek-pause", action="store_true", default=True)')
  s=replace(s,'    out_path = os.path.join(a.out_dir, "outputs.jsonl")\n    rows = read_jsonl(out_path, repair=True)',
'''    out_path = os.path.join(a.out_dir, "outputs.jsonl")
    rows = read_jsonl(out_path, repair=True)
    if os.path.exists(out_path) and os.path.getsize(out_path):
        with open(out_path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\\n":
                f.seek(0, os.SEEK_END)
                f.write(b"\\n")''')
  # Open only Card 1, and refuse to start if it is already occupied.
  s=replace(s,'    dev = L.ttnn.open_mesh_device(',
'''    for pid in os.listdir("/proc"):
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
    dev = L.ttnn.open_mesh_device(''')
  # Tie runner lifetime to its supervisor so an interrupted supervisor cannot
  # leave an orphan holding Card 1.
  s=replace(s,'if __name__ == "__main__":\n    main()',
'''if __name__ == "__main__":
    if os.environ.get("GPQA_SUPERVISOR_PID"):
        import ctypes
        parent = int(os.environ["GPQA_SUPERVISOR_PID"])
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent:
            raise SystemExit("Supervisor exited")
    main()''')
  # Allow the outer watchdog to pause between items.
  s=replace(s,'os.path.exists(os.path.join(a.out_dir, "PAUSE"))',
            '(os.path.exists(os.path.join(a.out_dir, "PAUSE")) or os.path.exists(os.path.join(os.path.dirname(HERE), "PAUSE")))')
  open(os.path.join(base,"run_iq.py"),"w").write(s)

  t=sup0
  t=replace(t,'base = "/home/jake/tinytens/out/iq-eval"','base = os.path.dirname(os.path.abspath(__file__))')
  t=replace(t,'LD_PRELOAD=base + "/limit_compile.so"',
            'LD_PRELOAD="/home/jake/tinytens/out/iq-eval/limit_compile.so",\n GP_PLACEHOLDER="x",\n GPQA_SUPERVISOR_PID=str(os.getpid())')
  t=replace(t,' GP_PLACEHOLDER="x",\n','')
  t=replace(t,'TT_METAL_LOGS_PATH="/tmp/ttlogs-iq-" + arm','TT_METAL_LOGS_PATH="/tmp/ttlogs-gpqa-" + arm')
  if arm=="ds":
    t=replace(t,'"--tokens", "1024", "--max-len", "2048"','"--tokens", "4096", "--max-len", "4864"')
    t=replace(t,'elif time.time() - start > 14 * 3600: reason = "30 minute timeout"',
              'elif time.time() - start > 36 * 3600: reason = "36 hour timeout"')
  else:
    t=replace(t,'reason = "30 minute timeout"','reason = "14 hour timeout"')
  t=replace(t,'"bad matmul output"):',
            '"bad matmul output", "thermal trip", "Unexpected access to card 0", "Device error", "device error", "TT_ASSERT", "device fault", "Device fault", "Watchdog timeout", "AXI error", "Out of Memory"):')
  # Include descendants if a compiler creates its own process group.
  t=replace(t,'tree = {pid: v for pid, v in procs.items() if v[1] == p.pid or pid == p.pid}',
'''ids = {p.pid}
  changed = True
  while changed:
   changed = False
   for pid, v in procs.items():
    if pid not in ids and (v[1] == p.pid or v[0] in ids):
     ids.add(pid)
     changed = True
  tree = {pid: v for pid, v in procs.items() if pid in ids}''')
  t=replace(t,'try:\n  for fd in os.listdir(f"/proc/{p.pid}/fd"):\n   try: t = os.readlink(f"/proc/{p.pid}/fd/{fd}")\n   except OSError: continue\n   if t in ("/dev/tenstorrent/0", "/dev/tenstorrent/1"): devs.add(t)\n except (FileNotFoundError, PermissionError, ProcessLookupError):\n  pass',
'''for monitored_pid in tree:
  try:
   for fd in os.listdir(f"/proc/{monitored_pid}/fd"):
    try: target = os.readlink(f"/proc/{monitored_pid}/fd/{fd}")
    except OSError: continue
    if target in ("/dev/tenstorrent/0", "/dev/tenstorrent/1"): devs.add(target)
  except (FileNotFoundError, PermissionError, ProcessLookupError):
   pass''')
  t=replace(t,'stats["exit_code"] = p.wait()\nstats["thermal_after"] = trip()',
'''stats["exit_code"] = p.wait()
stats["thermal_after"] = trip()
if stats["thermal_after"] and not stats["stop_reason"]:
 stats["stop_reason"] = "card 1 thermal trip"''')
  # Forward termination to the runner's process group.
  t=replace(t,'log = open(logpath, "a")',
'''def forward_termination(signum, frame):
 try:
  os.killpg(p.pid, signal.SIGTERM)
 except (NameError, ProcessLookupError):
  pass
 raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, forward_termination)

log = open(logpath, "a")''')
  open(os.path.join(base,"supervise_iq.py"),"w").write(t)
print("prepared")
