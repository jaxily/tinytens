#!/bin/bash
# Stall watchdog for the Lottolabs arm_a all198 GPQA run on Card 0.
# Triggers:
#   1. vLLM generation_tokens_total unchanged for STALL_S (default 600 s) while requests are running.
#   2. The eval (run_arm_a_all198.sh) is not running and its last exit was non-zero.
# Action: stop qwen27b-native-api, reset Card 0 ONLY if it looks wedged, relaunch with the
# improvements-verifying launcher, resume with run_arm_a_all198.sh. Max MAX_RESTARTS (3).
# Never touches Card 1 (/dev/tenstorrent/1) or DeepSeek (queue_ds16k.py). Stops for good once
# DeepSeek reaches 190 (Card 0 is then handed to DeepSeek) or the run is complete.
set -u
FS=/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack
LS=$FS/lottolabs_stream
O=$LS/arm_a_all198
W=$LS/watchdog
DS=/home/jake/tinytens/out/gpqa-eval/ds16k_1card/outputs.jsonl
LAUNCH=/mnt/backup/lottolabs/start_lottolabs_stream_card0.sh
NAME=qwen27b-native-api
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

ds_n() { python3 -c "import json;print(len({json.loads(l)['id'] for l in open('$DS') if l.strip()}))" 2>/dev/null || echo 0; }
done_n() { python3 -c "import json;print(len({json.loads(l)['id'] for l in open('$O/outputs.jsonl') if l.strip()}))" 2>/dev/null || echo 0; }
eval_running() { pgrep -f "[p]ython.*run_gpqa_openai\.py --mode arm_a --subset all198" >/dev/null; }
container_up() { docker ps --format '{{.Names}}' | grep -qx $NAME; }
metrics() { curl -s -m 10 localhost:8000/metrics 2>/dev/null; }

card0_wedged() {
  # Wedged if the container is still running after stop, Card 0 is still held by a Lottolabs
  # process, or tt-smi cannot read Card 0.
  container_up && return 0
  if fuser /dev/tenstorrent/0 2>/dev/null | grep -q '[0-9]'; then return 0; fi
  timeout 30 /home/jake/.local/bin/tt-smi -s >/dev/null 2>&1 || return 0
  return 1
}

recover() {
  local reason="$1"
  local n; n=$(cat "$CNT")
  if [ "$n" -ge "$MAX_RESTARTS" ]; then
    log "RESTART CAP reached ($n/$MAX_RESTARTS); not restarting. reason: $reason. done=$(done_n)/198"
    exit 4
  fi
  local d; d=$(ds_n)
  if [ "$d" -ge 190 ]; then log "ds16k at $d >= 190; Card 0 belongs to DeepSeek; watchdog exiting"; exit 0; fi
  n=$((n+1)); echo "$n" > "$CNT"
  log "RESTART $n/$MAX_RESTARTS begin. reason: $reason. done=$(done_n)/198 ds16k=$d"

  # Stop the eval client if it is still alive (e.g. waiting on a hung request).
  if eval_running; then
    pkill -TERM -f "[p]ython.*run_gpqa_openai\.py --mode arm_a --subset all198" || true
    for i in $(seq 1 20); do eval_running || break; sleep 1; done
    eval_running && pkill -KILL -f "[p]ython.*run_gpqa_openai\.py --mode arm_a --subset all198" || true
    sleep 2
    log "  stopped stalled eval client"
  fi
  # Stop the old launcher (its RAM-guard loop) for Card 0's container, if still around.
  docker stop -t 30 $NAME >/dev/null 2>&1 || true
  sleep 2
  pkill -TERM -f "^bash $LAUNCH" >/dev/null 2>&1 || true
  sleep 2
  if card0_wedged; then
    log "  Card 0 looks wedged; resetting /dev/tenstorrent/0 only"
    timeout 120 /home/jake/.local/bin/tt-smi -r /dev/tenstorrent/0 >> "$LOG" 2>&1 || log "  tt-smi reset returned non-zero"
    sleep 5
  else
    log "  Card 0 released cleanly; no reset"
  fi
  docker rm -f $NAME >/dev/null 2>&1 || true

  local vlines; vlines=$(wc -l < /mnt/backup/lottolabs/cqsleep/verify.log 2>/dev/null || echo 0)
  local RL=$W/relaunch_$n.log
  setsid nohup bash "$LAUNCH" > "$RL" 2>&1 < /dev/null 8>&- &
  log "  relaunch started (log $RL)"
  local t=0 ready=0
  while [ $t -lt 1200 ]; do
    if curl -s -m 5 localhost:8000/v1/models 2>/dev/null | grep -q Qwen; then ready=1; break; fi
    if ! container_up && [ $t -gt 60 ]; then break; fi
    sleep 10; t=$((t+10))
  done
  if [ $ready -ne 1 ]; then log "  RESTART $n: server did not become ready; will retry on next check"; return 1; fi
  # Wait for the launcher's improvement verification (it kills the container if anything is missing).
  for i in $(seq 1 30); do
    tail -n +$((vlines+1)) /mnt/backup/lottolabs/cqsleep/verify.log 2>/dev/null | grep -qE "ALL ACTIVE|FAIL" && break
    sleep 2
  done
  if tail -n +$((vlines+1)) /mnt/backup/lottolabs/cqsleep/verify.log | grep -q "ALL ACTIVE"; then
    log "  server ready; improvements ALL ACTIVE"
  else
    log "  WARNING: improvements verification not confirmed: $(tail -n +$((vlines+1)) /mnt/backup/lottolabs/cqsleep/verify.log | tail -2 | tr '\n' ' ')"
  fi
  setsid nohup bash "$LS/run_arm_a_all198.sh" > "$O/driver.out" 2>&1 < /dev/null 8>&- &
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
  d=$(ds_n)
  if [ "$d" -ge 190 ]; then log "ds16k at $d >= 190; watchdog exiting (Card 0 handed to DeepSeek)"; exit 0; fi
  dn=$(done_n)
  if [ "$dn" -ge 198 ]; then log "run complete ($dn/198); watchdog exiting"; exit 0; fi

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

  # Eval not running.
  last_tok=""; last_change=$(date +%s)
  if [ -f "$O/PAUSE" ]; then continue; fi
  last_exit=$(grep -E "arm_a all198 exited rc=" "$O/run.log" | tail -1 | sed 's/.*rc=//')
  if [ "$seen_eval" -eq 1 ] || [ -n "$last_exit" ]; then
    if [ "${last_exit:-0}" != "0" ]; then
      # Give the normal flow a moment in case it is between steps.
      sleep 15
      eval_running && continue
      recover "eval not running, last exit rc=$last_exit"
    elif [ "$seen_eval" -eq 1 ]; then
      log "eval finished rc=0 at $(done_n)/198; watchdog exiting"; exit 0
    fi
  fi
done
