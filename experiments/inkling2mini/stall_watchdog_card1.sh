#!/bin/bash
# Stall watchdog for the Inkling 2 Mini GPQA vote@2 run on Card 1 (port 8011).
# Triggers:
#   1. vLLM generation_tokens_total unchanged for STALL_S (default 600 s) while requests are running.
#   2. The eval (run_gpqa_vote2.sh) is not running and its last exit was non-zero.
# Action: stop the eval client, stop inkling2mini-card1, reset Card 1 ONLY if it looks wedged and
# ~/tinytens/out/card1_free.flag exists, relaunch with the improvements-verifying launcher, resume.
# Max MAX_RESTARTS (3). Never touches Card 0 (/dev/tenstorrent/0).
set -u
INK=/mnt/backup/inkling
O=$INK/gpqa_vote2
W=$INK/watchdog
FLAG=/home/jake/tinytens/out/card1_free.flag
LAUNCH=$INK/start_inkling_card1.sh
NAME=inkling2mini-card1
PORT=8011
STALL_S=${STALL_S:-600}
MAX_RESTARTS=${MAX_RESTARTS:-3}
POLL_S=${POLL_S:-30}
mkdir -p "$W"
exec 8>"$W/watchdog.lock"
flock -n 8 || { echo "watchdog already running" >&2; exit 3; }
LOG=$W/watchdog.log
CNT=$W/restarts
[ -f "$CNT" ] || echo 0 > "$CNT"
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
EVAL_PAT="[r]un_gpqa_inkling\.py --base http://127.0.0.1:8011"

done_n() { python3 -c "import json;print(len({json.loads(l)['id'] for l in open('$O/outputs.jsonl') if l.strip()}))" 2>/dev/null || echo 0; }
eval_running() { pgrep -f "$EVAL_PAT" >/dev/null; }
container_up() { docker ps --format '{{.Names}}' | grep -qx $NAME; }
metrics() { curl -s -m 10 localhost:$PORT/metrics 2>/dev/null; }
trips1() { cat /sys/class/tenstorrent/tenstorrent!1/tt_therm_trip_count 2>/dev/null || echo 0; }

card1_wedged() {
  container_up && return 0
  if fuser /dev/tenstorrent/1 2>/dev/null | grep -q '[0-9]'; then return 0; fi
  return 1
}

recover() {
  local reason="$1"
  local n; n=$(cat "$CNT")
  if [ "$n" -ge "$MAX_RESTARTS" ]; then
    log "RESTART CAP reached ($n/$MAX_RESTARTS); not restarting. reason: $reason. done=$(done_n)/198"; exit 4
  fi
  if [ ! -f "$FLAG" ]; then log "card1_free.flag missing; not touching Card 1; exiting"; exit 5; fi
  if [ "$(trips1)" != "0" ]; then log "thermal trip on Card 1; not restarting; exiting"; docker stop $NAME >/dev/null 2>&1; exit 6; fi
  n=$((n+1)); echo "$n" > "$CNT"
  log "RESTART $n/$MAX_RESTARTS begin. reason: $reason. done=$(done_n)/198"

  if eval_running; then
    pkill -TERM -f "$EVAL_PAT" || true
    for i in $(seq 1 20); do eval_running || break; sleep 1; done
    eval_running && pkill -KILL -f "$EVAL_PAT" || true
    sleep 2
    log "  stopped stalled eval client"
  fi
  docker stop -t 30 $NAME >/dev/null 2>&1 || true
  sleep 2
  pkill -TERM -f "^bash $LAUNCH" >/dev/null 2>&1 || true
  sleep 2
  if card1_wedged; then
    log "  Card 1 looks wedged; resetting /dev/tenstorrent/1 only"
    timeout 120 /home/jake/.local/bin/tt-smi -r /dev/tenstorrent/1 >> "$LOG" 2>&1 || log "  tt-smi reset returned non-zero"
    sleep 5
  else
    log "  Card 1 released cleanly; no reset"
  fi
  docker rm -f $NAME >/dev/null 2>&1 || true

  setsid nohup bash "$LAUNCH" >> "$W/relaunch_$n.log" 2>&1 < /dev/null 8>&- &
  log "  relaunch started"
  local t=0 ready=0
  while [ $t -lt 3600 ]; do
    if curl -s -m 5 localhost:$PORT/v1/models 2>/dev/null | grep -q inkling; then ready=1; break; fi
    if ! container_up && [ $t -gt 120 ]; then break; fi
    sleep 10; t=$((t+10))
  done
  if [ $ready -ne 1 ]; then log "  RESTART $n: server did not become ready; will retry on next check"; return 1; fi
  if tail -3 $INK/cqsleep/verify.log | grep -q "ALL ACTIVE"; then log "  server ready; improvements ALL ACTIVE"; else log "  WARNING: improvements not confirmed: $(tail -2 $INK/cqsleep/verify.log | tr '\n' ' ')"; fi
  setsid nohup bash "$INK/run_gpqa_vote2.sh" >> "$O/driver.out" 2>&1 < /dev/null 8>&- &
  sleep 20
  if eval_running; then log "  RESTART $n: eval resumed at $(done_n)/198"; else log "  RESTART $n: eval not running after resume attempt; see $O/run.log"; fi
  last_tok=""; last_change=$(date +%s)
  return 0
}

log "watchdog started pid $$ (stall ${STALL_S}s, max $MAX_RESTARTS restarts, restarts so far $(cat "$CNT"))"
last_tok=""; last_change=$(date +%s)
seen_eval=0
eval_running && seen_eval=1
while true; do
  sleep "$POLL_S"
  dn=$(done_n)
  if [ "$dn" -ge 198 ]; then log "run complete ($dn/198); watchdog exiting"; exit 0; fi
  if [ "$(trips1)" != "0" ]; then log "thermal trip on Card 1; stopping $NAME; watchdog exiting"; docker stop $NAME >/dev/null 2>&1; exit 6; fi

  if eval_running; then
    seen_eval=1
    m=$(metrics)
    run=$(echo "$m" | awk '/^vllm:num_requests_running/{print int($2)}')
    tok=$(echo "$m" | awk '/^vllm:generation_tokens_total/{printf "%d", $2}')
    now=$(date +%s)
    if [ -z "$tok" ]; then continue; fi
    if [ "$tok" != "$last_tok" ]; then last_tok="$tok"; last_change=$now; continue; fi
    if [ "${run:-0}" -gt 0 ] && [ $((now - last_change)) -ge "$STALL_S" ]; then
      recover "generation_tokens_total frozen at $tok for $((now - last_change))s with $run requests running"
    fi
    continue
  fi

  last_tok=""; last_change=$(date +%s)
  if [ -f "$O/PAUSE" ]; then continue; fi
  last_exit=$(grep -E "Inkling GPQA vote@2 exited rc=" "$O/run.log" 2>/dev/null | tail -1 | sed 's/.*rc=//')
  if [ "$seen_eval" -eq 1 ] || [ -n "$last_exit" ]; then
    if [ "${last_exit:-0}" != "0" ]; then
      sleep 15
      eval_running && continue
      recover "eval not running, last exit rc=$last_exit"
    elif [ "$seen_eval" -eq 1 ]; then
      log "eval finished rc=0 at $(done_n)/198; watchdog exiting"; exit 0
    fi
  fi
done
