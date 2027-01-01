#!/bin/bash
# Resumable GPQA Diamond vote@2 run for Inkling 2 Mini on Card 1 (port 8011). Rerun to resume.
set -u
INK=/mnt/backup/inkling
O=$INK/gpqa_vote2
PY=/home/jake/tt-metal/python_env/bin/python
mkdir -p "$O"
exec 9>"$O/run.lock"
flock -n 9 || { echo "gpqa vote2 already running" >&2; exit 3; }
log() { echo "[$(date -Is)] $*" >> "$O/run.log"; }
curl -s -m 5 localhost:8011/v1/models 2>/dev/null | grep -q inkling || { log "Inkling server not running on 8011; not starting"; exit 2; }

# Recover from a crash that left a partial final line.
python3 - "$O/outputs.jsonl" <<'PYEOF'
import os, sys, json
p = sys.argv[1]
if os.path.exists(p):
    data = open(p, "rb").read()
    if data:
        lines = data.splitlines(keepends=True)
        try:
            json.loads(lines[-1]); good = True
        except Exception:
            good = False
        if not good:
            with open(p + ".partial", "ab") as f:
                f.write(lines[-1])
            with open(p, "r+b") as f:
                f.truncate(len(data) - len(lines[-1]))
        elif not data.endswith(b"\n"):
            with open(p, "ab") as f:
                f.write(b"\n")
PYEOF
[ $? -eq 0 ] || { log "failed to check outputs.jsonl"; exit 4; }

log "starting Inkling GPQA vote@2 all198"
python3 ~/tinytens/out/gpqa-eval/qwen38/fast_stack/ram_guard.py --min-gib 10 --docker-name inkling2mini-card1 -- \
  "$PY" -u "$INK/run_gpqa_inkling.py" --base http://127.0.0.1:8011 --out-dir "$O" --k 2 --concurrency 2 \
  --max-tokens 65536 --seed-base 20261230 --effort high --card 1 >> "$O/run.log" 2>&1
rc=$?
log "Inkling GPQA vote@2 exited rc=$rc"
exit $rc
