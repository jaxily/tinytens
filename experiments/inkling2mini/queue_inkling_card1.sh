#!/bin/bash
# TinyTens: detached queue for Inkling 2 Mini on Card 1 ONLY.
# Waits for ~/tinytens/out/card1_free.flag (written when DeepSeek releases Card 1), then:
#   1. launches the server with start_inkling_card1.sh (Card 1 pinned, port 8011, CQ sleep verified)
#   2. smoke test (one short chat request; checks content comes back)
#   3. speed: single-user decode tok/s and 4-concurrent aggregate (bench_inkling.py)
#   4. GPQA Diamond all 198, vote@2, seed base 20261230, max_tokens 65536, reasoning_effort high
#   5. starts the stall watchdog for the GPQA run
# Never touches Card 0. Stops on thermal trips. Does not reset Card 1 unless the watchdog finds it wedged
# after the flag exists.
set -u
INK=/mnt/backup/inkling
Q=$INK/queue
FLAG=/home/jake/tinytens/out/card1_free.flag
PORT=8011
PY=/home/jake/tt-metal/python_env/bin/python
NAME=inkling2mini-card1
mkdir -p $Q $INK/gpqa_vote2
exec 7>"$Q/queue.lock"
flock -n 7 || { echo "queue already running" >&2; exit 3; }
log() { echo "[$(date -Is)] $*" >> "$Q/queue.log"; }
echo $$ > "$Q/queue.pid"

trips1() { cat /sys/class/tenstorrent/tenstorrent!1/tt_therm_trip_count 2>/dev/null || echo 0; }
server_up() { curl -s -m 5 localhost:$PORT/v1/models 2>/dev/null | grep -q inkling; }

launch_server() {
  if server_up; then log "server already up on $PORT"; return 0; fi
  docker rm -f $NAME >/dev/null 2>&1 || true
  setsid nohup bash $INK/start_inkling_card1.sh >> "$Q/launcher.out" 2>&1 < /dev/null 7>&- &
  echo $! > "$Q/launcher.pid"
  log "launcher started pid $(cat $Q/launcher.pid)"
  local t=0
  while [ $t -lt 3600 ]; do
    if server_up; then
      for i in $(seq 1 30); do grep -q -E "ALL ACTIVE|FAIL" $INK/cqsleep/verify.log 2>/dev/null && break; sleep 2; done
      if tail -5 $INK/cqsleep/verify.log | grep -q "ALL ACTIVE"; then log "server ready; $(tail -1 $INK/cqsleep/verify.log)"; return 0; fi
      log "server ready but improvements not verified: $(tail -3 $INK/cqsleep/verify.log | tr '\n' ' ')"; return 1
    fi
    if ! kill -0 "$(cat $Q/launcher.pid)" 2>/dev/null && ! docker ps --format '{{.Names}}' | grep -qx $NAME; then
      log "launcher exited before ready: $(tail -3 $Q/launcher.out | tr '\n' ' ')"; return 1
    fi
    if [ "$(trips1)" != "0" ]; then log "thermal trip on Card 1; stopping"; docker stop $NAME >/dev/null 2>&1; return 2; fi
    sleep 10; t=$((t+10))
  done
  log "server not ready after 3600 s"; return 1
}

log "queue armed; waiting for $FLAG"
while [ ! -f "$FLAG" ]; do sleep 30; done
log "flag present: $(tr '\n' ' ' < $FLAG | cut -c1-200)"
# make sure nothing else still holds Card 1
for i in $(seq 1 60); do
  if fuser /dev/tenstorrent/1 2>/dev/null | grep -q '[0-9]'; then sleep 30; else break; fi
done
if fuser /dev/tenstorrent/1 2>/dev/null | grep -q '[0-9]'; then log "Card 1 still held by another process after 30 min; not starting"; exit 5; fi
if [ "$(trips1)" != "0" ]; then log "thermal trip count on Card 1 is non-zero; not starting"; exit 6; fi

launch_server || { log "launch failed"; exit 10; }

# smoke test
SMOKE=$(curl -s -m 600 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"max_tokens":512,"temperature":0}')
echo "$SMOKE" > "$Q/smoke.json"
if echo "$SMOKE" | python3 -c "import json,sys; b=json.load(sys.stdin); m=b['choices'][0]['message']; sys.exit(0 if (m.get('content') or '').strip() else 1)"; then
  log "smoke OK (content returned)"
else
  log "smoke FAILED: $(echo "$SMOKE" | head -c 300)"; exit 11
fi

log "benchmark start"
$PY -u $INK/bench_inkling.py --base http://127.0.0.1:$PORT --out $Q/bench.json >> "$Q/bench.log" 2>&1
log "benchmark exit rc=$? : $(python3 -c "import json; b=json.load(open('$Q/bench.json')); print('single median', b['single_user']['decode_tok_s_median'], 'conc4 median', b['concurrent4']['aggregate_tok_s_median'])" 2>/dev/null)"

# Create the directory before the shell redirection below opens the watchdog log.
mkdir -p "$INK/watchdog"
setsid nohup bash $INK/stall_watchdog_card1.sh >> "$INK/watchdog/watchdog.out" 2>&1 < /dev/null 7>&- &
log "stall watchdog started pid $!"

bash $INK/run_gpqa_vote2.sh
log "GPQA driver exit rc=$?"
log "summary: $(python3 -c "import json; s=json.load(open('$INK/gpqa_vote2/summary.json')); print({k: s[k] for k in ('n_done','vote_correct','vote_accuracy','sample0_correct','sample0_accuracy','truncated_streams')})" 2>/dev/null)"
