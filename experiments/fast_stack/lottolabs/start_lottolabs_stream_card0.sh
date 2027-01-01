#!/usr/bin/env bash
# Jan 1, 2027: the running handoff chain stored this v1 path at startup.
# Forward future launches to v2 static so the JIT cache goes to /mnt/backup.
# Set TINYTENS_USE_ORIGINAL_V1=1 to run the original launcher below.
if [ "${TINYTENS_USE_ORIGINAL_V1:-0}" != "1" ]; then
  V2=/mnt/backup/lottolabs/start_lottolabs_stream_card0_v2.sh
  [ -x "$V2" ] && [ -r "$V2" ] || { echo "[IMPROVEMENTS] FAIL: v2 launcher missing: $V2" >&2; exit 10; }
  exec /bin/bash "$V2" --profile static "$@"
fi
# TinyTens: start Lottolabs Qwen3.8-27B s27v9 on Card 0 ONLY, with ALL applicable TinyTens improvements
# loaded and verified:
#   1. streaming-load sitecustomize hook (fits the 22+ GB checkpoint in 30 GiB host RAM)
#   2. chunked LM-head / DFlash draft-head repack (no post-layer host RAM spike)
#   3. DFlash2 draft-head tile-orientation fix (draft acceptance ~0 -> ~39%)
#   4. CQ wait sleep in libtt_metal.so (TT_METAL_CQ_WAIT_SLEEP_US=50; cuts engine host CPU busy-wait)
# The launcher fails loudly (non-zero exit, container stopped) if any improvement is not active.
# Never expose /dev/tenstorrent/1. Runs under the 10 GiB host-RAM guard.
set -euo pipefail
FS=/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack
HOOK=/mnt/backup/lottolabs/hook
CQ=/mnt/backup/lottolabs/cqsleep
LIB=$CQ/libtt_metal.so.cqsleep
CLIB=/home/container_app_user/tt-metal/build_Release/lib/libtt_metal.so
CLIB2=/home/container_app_user/tt-metal/build_Release/tt_metal/libtt_metal.so
NAME=qwen27b-native-api
VERIFY_TIMEOUT_S=${VERIFY_TIMEOUT_S:-900}

fail() { echo "[IMPROVEMENTS] FAIL: $*" >&2; docker rm -f $NAME >/dev/null 2>&1 || true; exit 10; }

if pgrep -f "run_xylolabs|xylolabs_voting" >/dev/null; then
  echo "Card 0 busy with a Xylolabs job; refusing to start Lottolabs" >&2; exit 3
fi
if pgrep -f "run_gpqa_openai.py --mode arm" >/dev/null; then
  echo "Card 0 busy with a voting arm; refusing to restart Lottolabs" >&2; exit 3
fi
AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
if [ "$AVAIL" -lt 10240 ]; then echo "MemAvailable $AVAIL MiB < 10 GiB; refusing" >&2; exit 4; fi

# --- preflight: improvement files present and correct ---
[ -f "$HOOK/sitecustomize.py" ] || fail "hook sitecustomize.py missing"
grep -q "tinytens fix: tiles are row-major" "$HOOK/sitecustomize.py" || fail "hook lacks the DFlash draft-head tile fix"
grep -q "lazy native checkpoint loader installed" "$HOOK/sitecustomize.py" || fail "hook lacks the streaming loader"
[ -f "$LIB" ] || fail "patched libtt_metal.so missing: $LIB (run $CQ/build_cqsleep_lib.sh)"
grep -aq TT_METAL_CQ_WAIT_SLEEP_US "$LIB" || fail "$LIB does not contain the CQ wait sleep patch"
LIBMD5=$(md5sum "$LIB" | cut -d' ' -f1)
if [ -f "$CQ/libtt_metal.so.cqsleep.md5" ]; then
  grep -q "^$LIBMD5 " "$CQ/libtt_metal.so.cqsleep.md5" || fail "patched lib md5 $LIBMD5 does not match recorded md5"
fi

SCRIPT=/mnt/backup/lottolabs/start_server_card0.sh
INJECT="--mount type=bind,src=$HOOK,dst=/tinytens_hook,readonly -e PYTHONPATH=/tinytens_hook:/home/container_app_user/tt-metal:/home/container_app_user/app -e TINYTENS_STREAM_LOAD=1"
INJECT="$INJECT --mount type=bind,src=/mnt/backup/lottolabs/memlog,dst=/tinytens_mem --memory=12g --memory-swap=12g"
INJECT="$INJECT --mount type=bind,src=$LIB,dst=$CLIB,readonly --mount type=bind,src=$LIB,dst=$CLIB2,readonly"
INJECT="$INJECT -e TT_METAL_CQ_WAIT_SLEEP_US=50"
CMD=$(sed -e 's/^docker rm -f qwen27b-native-api.*$//' -e 's/^set -euo pipefail$//' "$SCRIPT" \
  | sed -e "s#--workdir #$INJECT --workdir #")
docker rm -f $NAME 2>/dev/null || true
echo "$CMD" | grep -q "tinytens_hook" || { echo "override mount not injected" >&2; exit 5; }
echo "$CMD" | grep -q "libtt_metal.so.cqsleep" || { echo "CQ sleep lib mount not injected" >&2; exit 5; }
echo "$CMD" | grep -q "TT_METAL_CQ_WAIT_SLEEP_US=50" || { echo "CQ sleep env not injected" >&2; exit 5; }
if echo "$CMD" | grep -q "tenstorrent/1"; then echo "command references card 1; refusing" >&2; exit 6; fi

# docker run -d returns immediately, so keep the guard alive while the container loads/serves.
python3 "$FS/ram_guard.py" --min-gib 10 --docker-name $NAME -- bash -c "$CMD"

# --- verify in the background that every improvement is active; stop the container if not ---
verify() {
  local t=0 ok_lib=0 ok_env=0
  while [ $t -lt $VERIFY_TIMEOUT_S ]; do
    [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" = "true" ] || { echo "[IMPROVEMENTS] container stopped before verification finished" >&2; return 1; }
    if [ $ok_lib = 0 ]; then
      m1=$(docker exec $NAME md5sum $CLIB 2>/dev/null | cut -d' ' -f1 || true)
      m2=$(docker exec $NAME md5sum $CLIB2 2>/dev/null | cut -d' ' -f1 || true)
      if [ "$m1" = "$LIBMD5" ] && [ "$m2" = "$LIBMD5" ]; then ok_lib=1; echo "[IMPROVEMENTS] OK: patched libtt_metal.so mounted (md5 $LIBMD5)"; fi
    fi
    if [ $ok_env = 0 ]; then
      if docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $NAME 2>/dev/null | grep -qx "TT_METAL_CQ_WAIT_SLEEP_US=50"; then
        ok_env=1; echo "[IMPROVEMENTS] OK: TT_METAL_CQ_WAIT_SLEEP_US=50 set in container env"
      fi
    fi
    L=$(docker logs $NAME 2>&1 || true)
    h1=$(echo "$L" | grep -c "lazy native checkpoint loader installed" || true)
    h2=$(echo "$L" | grep -c "chunked/cache-aware LM-head repack installed" || true)
    h3=$(echo "$L" | grep -c "streaming DFlash draft checkpoint loader installed" || true)
    h4=$(echo "$L" | grep -c "dflash draft head: subset built from tensorbin\\|dflash draft head: cache exists" || true)
    h5=$(echo "$L" | grep -c "CQ sleep libtt_metal.so detected" || true)
    if echo "$L" | grep -q "\\[tinytens\\] install error\\|stage install error\|CQ sleep install error"; then echo "[IMPROVEMENTS] FAIL: hook install error in server log" >&2; docker kill $NAME >/dev/null 2>&1 || true; return 1; fi
    if echo "$L" | grep -q "Application startup complete"; then
      miss=""
      [ $ok_lib = 1 ] || miss="$miss patched-lib-mounted"
      [ $ok_env = 1 ] || miss="$miss cq-sleep-env"
      [ "$h1" -gt 0 ] || miss="$miss streaming-loader"
      [ "$h2" -gt 0 ] || miss="$miss chunked-lm-head-repack"
      [ "$h3" -gt 0 ] || miss="$miss streaming-draft-loader"
      [ "$h4" -gt 0 ] || miss="$miss draft-head-fix-path"
      [ "$h5" -gt 0 ] || miss="$miss cq-sleep-hash-allowance"
      if [ -n "$miss" ]; then echo "[IMPROVEMENTS] FAIL: not active:$miss" >&2; docker kill $NAME >/dev/null 2>&1 || true; return 1; fi
      echo "[IMPROVEMENTS] OK: streaming loader, chunked LM-head repack, streaming draft loader, draft-head fix path, CQ sleep hash allowance"
      echo "[IMPROVEMENTS] ALL ACTIVE: streaming hook + draft-head fix + CQ wait sleep (lib md5 $LIBMD5, TT_METAL_CQ_WAIT_SLEEP_US=50)"
      return 0
    fi
    sleep 5; t=$((t+5))
  done
  echo "[IMPROVEMENTS] FAIL: server not ready after $VERIFY_TIMEOUT_S s" >&2; docker kill $NAME >/dev/null 2>&1 || true; return 1
}
verify >> "$CQ/verify.log" 2>&1 &
VPID=$!

while [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" = "true" ]; do
  AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
  if [ "$AVAIL" -lt 10240 ]; then
    echo "[RAM_GUARD] MemAvailable $AVAIL MiB < 10 GiB; stopping $NAME" >&2
    docker kill $NAME >/dev/null 2>&1 || true
    exit 137
  fi
  sleep 0.5
done
wait $VPID || exit 10

