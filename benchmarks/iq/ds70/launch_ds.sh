#!/usr/bin/env bash
set -euo pipefail
BASE=/home/jake/tinytens/out/ds70/iq
cd /home/jake/tinytens
if flock -n "$BASE/.watchdog.lock" true; then
  exec 9>>"$BASE/.watchdog.lock"
  flock -n 9 || { echo "DeepSeek watchdog already running"; exit 1; }
  exec 9>&-
else
  echo "DeepSeek watchdog already running"; exit 1
fi
setsid nohup /home/jake/tt-metal/python_env/bin/python -u "$BASE/watchdog_ds.py" \
  </dev/null >>"$BASE/watchdog.log" 2>&1 &
echo $! >"$BASE/watchdog.pid"
echo "started watchdog $(cat "$BASE/watchdog.pid")"
