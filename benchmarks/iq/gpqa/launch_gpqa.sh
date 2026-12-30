#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/jake/tinytens/out/gpqa-eval
umask 077
if ! flock -n "$ROOT/.watchdog.lock" true; then
  echo "GPQA watchdog already running" >&2
  exit 1
fi
cd /home/jake/tinytens
TT_VISIBLE_DEVICES=1 setsid nohup /home/jake/tt-metal/python_env/bin/python -u "$ROOT/watchdog_gpqa.py" \
  </dev/null >>"$ROOT/watchdog.log" 2>&1 &
echo $! >"$ROOT/watchdog.pid"
echo "started GPQA watchdog $(cat "$ROOT/watchdog.pid")"
