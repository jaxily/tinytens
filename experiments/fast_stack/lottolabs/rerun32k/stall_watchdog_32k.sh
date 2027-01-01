#!/bin/bash
# Stall watchdog for the 32K rerun (adapted from lottolabs_stream/watchdog/stall_watchdog.sh).
# Triggers: generation_tokens_total unchanged for STALL_S (600 s) while requests run, or the driver
# exited non-zero without DONE. Action: stop qwen27b-native-api, reset Card 0 ONLY if wedged,
# relaunch with the improvements-verifying launcher, resume run_rerun32k.sh. Max 3 restarts.
# Never touches Card 1.
set -u
FS=/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack
O=$FS/lottolabs_stream/rerun32k
LAUNCH=/mnt/backup/lottolabs/start_lottolabs_stream_card0.sh
# The v1 path forwards to v2 static; recovery below stops both launcher processes.
NAME=qwen27b-native-api
STALL_S=600
MAX_RESTARTS=3
POLL_S=30
exec 8>"$O/watchdog.lock"
flock -n 8 || { echo "watchdog already running" >&2; exit 3; }
LOG=$O/watchdog.log
CNT=$O/restarts
[ -f "$CNT" ] || echo 0 > "$CNT"
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
done_n() { python3 -c "import json;print(len({(json.loads(l)['id'],json.loads(l)['stream']) for l in open('$O/rerun_samples.jsonl') if l.strip()}))" 2>/dev/null || echo 0; }
total_n() { python3 -c "import json;print(json.load(open('$O/targets.json'))['capped_samples'])" 2>/dev/null || echo 66; }
eval_running() { pgrep -f "[p]ython.*rerun_32k_capped\.py" >/dev/null; }
container_up() { docker ps --format '{{.Names}}' | grep -qx $NAME; }
metrics() { curl -s -m 10 localhost:8000/metrics 2>/dev/null; }
card0_wedged() {
  container_up && return 0
  if fuser /dev/tenstorrent/0 2>/dev/null | grep -q '[0-9]'; then return 0; fi
  timeout 30 /home/jake/.local/bin/tt-smi -s >/dev/null 2>&1 || return 0
  return 1
}
start_server() {
  docker rm -f $NAME >/dev/null 2>&1 || true
  setsid nohup bash /mnt/backup/lottolabs/start_lottolabs_stream_card0_v2.sh --profile static > "$O/relaunch_$1.log" 2>&1 < /dev/null 8>&- &
  local t=0
  while [ $t -lt 1500 ]; do
    if curl -s -m 5 localhost:8000/v1/models 2>/dev/null | grep -q Qwen; then
      for i in $(seq 1 40); do grep -qE "ALL ACTIVE|FAIL" "$O/relaunch_$1.log" && break; sleep 3; done
      if grep -q "ALL ACTIVE" "$O/relaunch_$1.log"; then log "  server ready; improvements ALL ACTIVE"; else log "  WARNING: improvements not confirmed: $(grep IMPROVEMENTS "$O/relaunch_$1.log" | tail -2 | tr '\n' ' ')"; fi
      return 0
    fi
    if ! container_up && [ $t -gt 90 ]; then break; fi
    sleep 10; t=$((t+10))
  done
  log "  server did not become ready"; return 1
}
recover() {
  local reason="$1"
  local n; n=$(cat "$CNT")
  if [ "$n" -ge "$MAX_RESTARTS" ]; then log "RESTART CAP reached ($n/$MAX_RESTARTS); reason: $reason; done=$(done_n)/$(total_n)"; exit 4; fi
  n=$((n+1)); echo "$n" > "$CNT"
  log "RESTART $n/$MAX_RESTARTS begin. reason: $reason. done=$(done_n)/$(total_n)"
  if eval_running; then
    pkill -TERM -f "[p]ython.*rerun_32k_capped\.py" || true
    for i in $(seq 1 20); do eval_running || break; sleep 1; done
    eval_running && pkill -KILL -f "[p]ython.*rerun_32k_capped\.py" || true
    sleep 2
  fi
  docker stop -t 30 $NAME >/dev/null 2>&1 || true
  sleep 2
  pkill -TERM -f "^(/bin/)?bash /mnt/backup/lottolabs/start_lottolabs_stream_card0(_v2)?\.sh( |$)" >/dev/null 2>&1 || true
  sleep 2
  if card0_wedged; then
    log "  Card 0 looks wedged; resetting /dev/tenstorrent/0 only"
    timeout 120 /home/jake/.local/bin/tt-smi -r /dev/tenstorrent/0 >> "$LOG" 2>&1 || log "  tt-smi reset returned non-zero"
    sleep 5
  else
    log "  Card 0 released cleanly; no reset"
  fi
  start_server "$n" || return 1
  setsid nohup bash "$O/run_rerun32k.sh" > "$O/driver.out" 2>&1 < /dev/null 8>&- &
  sleep 20
  if eval_running; then log "  RESTART $n: rerun resumed at $(done_n)/$(total_n)"; else log "  RESTART $n: rerun not running after resume; see $O/run.log"; fi
  last_tok=""; last_change=$(date +%s)
}
log "watchdog started pid $$ (stall $STALL_S s, max $MAX_RESTARTS)"
last_tok=""; last_change=$(date +%s)
while true; do
  sleep "$POLL_S"
  if [ -f "$O/DONE" ]; then log "rerun complete ($(done_n)/$(total_n)); watchdog exiting"; exit 0; fi
  if [ -f "$O/PAUSE" ]; then continue; fi
  if eval_running; then
    m=$(metrics)
    run=$(echo "$m" | awk '/^vllm:num_requests_running/{print int($2)}')
    tok=$(echo "$m" | awk '/^vllm:generation_tokens_total/{printf "%d", $2}')
    now=$(date +%s)
    [ -z "$tok" ] && continue
    if [ "$tok" != "$last_tok" ]; then last_tok="$tok"; last_change=$now; continue; fi
    if [ "${run:-0}" -gt 0 ] && [ $((now - last_change)) -ge "$STALL_S" ]; then
      recover "generation_tokens_total frozen at $tok for $((now - last_change))s with $run requests running"
    fi
    continue
  fi
  last_tok=""; last_change=$(date +%s)
  last_exit=$(grep -E "rerun32k exited rc=" "$O/run.log" 2>/dev/null | tail -1 | sed 's/.*rc=//')
  if [ -n "$last_exit" ] && [ "$last_exit" != "0" ]; then
    sleep 15; eval_running && continue
    recover "driver not running, last exit rc=$last_exit"
  elif [ -z "$last_exit" ] && ! container_up; then
    recover "server and driver both down before any exit was logged"
  fi
done
