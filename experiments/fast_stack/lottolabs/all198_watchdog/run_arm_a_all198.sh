#!/bin/bash
# Resumable full GPQA Diamond run: arm A, 4 x 16K, majority vote. Rerun this script to resume.
set -u
FS=/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack
LS=$FS/lottolabs_stream
O=$LS/arm_a_all198
PY=/home/jake/tt-metal/python_env/bin/python
DS=/home/jake/tinytens/out/gpqa-eval/ds16k_1card/outputs.jsonl
mkdir -p "$O"
exec 9>"$O/run.lock"
flock -n 9 || { echo "arm_a_all198 is already running" >&2; exit 3; }
log() { echo "[$(date -Is)] $*" >> "$O/run.log"; }

n=$(python3 -c "import json;print(len({json.loads(l)['id'] for l in open('$DS') if l.strip()}))" 2>/dev/null || echo 0)
if [ "$n" -ge 190 ]; then log "ds16k at $n >= 190; not starting (Card 0 belongs to DeepSeek Run A)"; exit 3; fi
docker ps --format '{{.Names}}' | grep -qx qwen27b-native-api || { log "Lottolabs server not running; not starting"; exit 2; }

if ! pgrep -f "^bash $LS/yield_watch.sh" >/dev/null; then
  setsid nohup bash "$LS/yield_watch.sh" >> "$LS/yield_watch.out" 2>&1 < /dev/null 9>&- &
  log "started yield watcher pid $!"
fi

# Recover from a crash that left a partial final line; completed questions are kept.
python3 - "$O/outputs.jsonl" <<'PY'
import os, sys, json
p = sys.argv[1]
if os.path.exists(p):
    data = open(p, "rb").read()
    if data:
        lines = data.splitlines(keepends=True)
        try:
            json.loads(lines[-1])
            good = True
        except Exception:
            good = False
        if not good:
            for l in lines[:-1]:
                json.loads(l)
            with open(p + ".partial", "ab") as f:
                f.write(lines[-1])
            with open(p, "r+b") as f:
                f.truncate(len(data) - len(lines[-1]))
        elif not data.endswith(b"\n"):
            with open(p, "ab") as f:
                f.write(b"\n")
PY
[ $? -eq 0 ] || { log "failed to check outputs.jsonl"; exit 4; }

( while true; do python3 "$O/record_scores.py" "$O" || true; sleep 30; done ) 9>&- &
REC=$!
trap 'kill $REC 2>/dev/null || true; python3 "$O/record_scores.py" "$O" || true' EXIT

log "starting arm_a all198 (ds16k=$n)"
python3 "$FS/ram_guard.py" --min-gib 10 --docker-name qwen27b-native-api -- \
  "$PY" -u "$FS/run_gpqa_openai.py" --mode arm_a --subset all198 --concurrency 4 --yield-ds16k-at 190 \
  --out-dir "$O" >> "$O/run.log" 2>&1
rc=$?
log "arm_a all198 exited rc=$rc"
exit $rc

