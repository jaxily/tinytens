import os, sys, subprocess, time, json, signal, resource

arm = sys.argv[1]
base = os.path.dirname(os.path.abspath(__file__))
os.chdir("/home/jake/tinytens")
weights, recipe = {
 "r5": ("weights/llama70b_real", "r5_cal"),
 "r6": ("weights/llama70b_35bpw", "r6_70b"),
 "ds": ("weights/ds70_real", "r5_cal")
}[arm]

def mem():
 for l in open("/proc/meminfo"):
  if l.startswith("MemAvailable:"): return int(l.split()[1]) // 1024

def trip():
 return int(open("/sys/class/tenstorrent/tenstorrent!1/tt_therm_trip_count").read())

subprocess.run(["free", "-m"])
if mem() < 6144: raise SystemExit("ABORT: available RAM < 6 GiB")
if trip(): raise SystemExit("ABORT: thermal trip")
meta = json.load(open(weights + "/packed.json"))
if meta["layers"] != 80: raise SystemExit("ABORT: incomplete model")

env = os.environ.copy()
env.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
env.update(TT_VISIBLE_DEVICES="1", TT_METAL_HOME="/home/jake/tt-metal",
 PYTHONPATH="/home/jake/tt-metal", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
 OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
 TT_METAL_JOBS="2", CMAKE_BUILD_PARALLEL_LEVEL="2", MAKEFLAGS="-j2",
 TT_METAL_LOGS_PATH="/tmp/ttlogs-gpqa-" + arm,
 TT_METAL_LOGGER_LEVEL="FATAL",
 HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
 LD_PRELOAD="/home/jake/tinytens/out/iq-eval/limit_compile.so",
 GPQA_SUPERVISOR_PID=str(os.getpid()))

result_dir = base + "/" + arm
os.makedirs(result_dir, exist_ok=True)
cmd = ["nice", "-n", str(max(0, 10 - os.getpriority(os.PRIO_PROCESS, 0))), "/home/jake/tt-metal/python_env/bin/python", "-u",
 base + "/run_iq.py", "--packed", weights, "--recipe", recipe,
 "--tokens", "1024", "--max-len", "4096", "--out-dir", result_dir] + sys.argv[2:]
logpath = base + "/" + arm + ".log"
def forward_termination(signum, frame):
 try:
  os.killpg(p.pid, signal.SIGTERM)
 except (NameError, ProcessLookupError):
  pass
 raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, forward_termination)

log = open(logpath, "a")
log_start = os.path.getsize(logpath)
p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
open(base + "/" + arm + ".pid", "w").write(str(p.pid))
stats = dict(peak_process_tree_rss_mib=0, min_available_ram_mib=mem(),
 max_compiler_processes=0, observed_devices=[], stop_reason=None,
 thermal_before=trip())
start = time.time()
last_check = 0
devs = set()

def stop(reason):
 stats["stop_reason"] = reason
 try:
  os.killpg(p.pid, signal.SIGTERM)
  p.wait(timeout=10)
 except subprocess.TimeoutExpired:
  os.killpg(p.pid, signal.SIGKILL)
  p.wait()
 except ProcessLookupError:
  pass

while p.poll() is None:
 time.sleep(1)
 procs = {}
 out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,pgid=,rss=,comm="], text=True)
 for l in out.splitlines():
  f = l.split(None, 4)
  if len(f) == 5:
   procs[int(f[0])] = (int(f[1]), int(f[2]), int(f[3]), f[4])
 tree = {pid: v for pid, v in procs.items() if v[1] == p.pid or pid == p.pid}
 rss = sum(v[2] for v in tree.values()) / 1024
 compilers = sum(1 for v in tree.values()
   if "g++" in v[3] or "gcc" in v[3] or "clang" in v[3])
 stats["peak_process_tree_rss_mib"] = round(max(stats["peak_process_tree_rss_mib"], rss), 1)
 stats["max_compiler_processes"] = max(stats["max_compiler_processes"], compilers)
 avail = mem()
 stats["min_available_ram_mib"] = min(stats["min_available_ram_mib"], avail)
 for monitored_pid in tree:
  try:
   for fd in os.listdir(f"/proc/{monitored_pid}/fd"):
    try: target = os.readlink(f"/proc/{monitored_pid}/fd/{fd}")
    except OSError: continue
    if target in ("/dev/tenstorrent/0", "/dev/tenstorrent/1"): devs.add(target)
  except (FileNotFoundError, PermissionError, ProcessLookupError):
   pass
 reason = None
 if trip(): reason = "card 1 thermal trip"
 elif "/dev/tenstorrent/0" in devs: reason = "unexpected card 0 access"
 elif int(open("/sys/class/tenstorrent/tenstorrent!1/device/hwmon/hwmon6/temp1_input").read()) >= 90000: reason = "card 1 thermal trip: ASIC temperature >= 90 C"
 elif rss > 6000: reason = "host RSS exceeded 6000 MiB"
 elif avail < 1024: reason = "system available RAM critically low"
 elif time.time() - start > 14 * 3600: reason = "14 hour timeout"
 if time.time() - last_check > 3:
  last_check = time.time()
  with open(logpath, "rb") as lf:
   lf.seek(max(log_start, os.path.getsize(logpath)-200000))
   text = lf.read().decode(errors="replace")
  for marker in ("non-finite logits", "TT_FATAL", "TT_THROW", "device hung", "Device timeout", "bad matmul output", "thermal trip", "Unexpected access to card 0", "Device error", "device error", "TT_ASSERT", "device fault", "Device fault", "Watchdog timeout", "AXI error", "Out of Memory"):
   if marker in text: reason = "runner error: " + marker
 stats["observed_devices"] = sorted(devs)
 with open(base + "/" + arm + "-monitor.json", "w") as f: json.dump(stats, f, indent=2)
 if reason:
  stop(reason)
  break

stats["exit_code"] = p.wait()
stats["thermal_after"] = trip()
if stats["thermal_after"] and not stats["stop_reason"]:
 stats["stop_reason"] = "card 1 thermal trip"
stats["wall_seconds"] = time.time() - start
with open(base + "/" + arm + "-monitor.json", "w") as f: json.dump(stats, f, indent=2)
