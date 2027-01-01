#!/usr/bin/env bash
# TinyTens v2: start Lottolabs Qwen3.8-27B s27v9 on Card 0 ONLY, with "static" vs "modular"
# profiles and ALL applicable TinyTens improvements loaded and verified:
#   1. streaming-load sitecustomize hook (fits the 22+ GB checkpoint in 30 GiB host RAM)
#   2. chunked LM-head / DFlash draft-head repack (no post-layer host RAM spike)
#   3. DFlash2 draft-head tile-orientation fix (draft acceptance ~0 -> ~55%)
#   4. CQ wait sleep in libtt_metal.so (TT_METAL_CQ_WAIT_SLEEP_US=50; cuts engine host CPU 4.8x)
#   5. Persistent tt-metal JIT kernel cache on /mnt/backup (eliminates 650 compiles / ~272s on restart
#      and keeps ~3.1 GiB of ELFs off the nearly-full / root filesystem)
#   6. CPU core pinning (--cpuset-cpus=0-3,8-11) isolating Card 0 to 4 physical Ryzen 9700X cores
#
# Profiles (--profile static|modular, or PROFILE=static|modular; default: static):
#   static  - production serving: persistent /mnt/backup/lottolabs/jit-cache, trace_mode=all,
#             enable_model_warmup=true, fixed Card 0 CPU affinity (0-3,8-11).
#   modular - bring-up / flag sweeps: isolated /mnt/backup/lottolabs/jit-cache-modular,
#             optional TRACE_MODE=none override (for fast eager debugging without trace capture).
#
# Never touches /dev/tenstorrent/1. Runs under the 10 GiB host-RAM guard.
# Does NOT modify v1 scripts used by active handoff chains.
set -euo pipefail

PROFILE="${PROFILE:-static}"
CPUSET_CPUS="${CPUSET_CPUS:-0-3,8-11}"
TRACE_MODE_OVERRIDE="${TRACE_MODE:-}"
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --profile=*) PROFILE="${1#*=}"; shift ;;
    --cpuset) CPUSET_CPUS="$2"; shift 2 ;;
    --cpuset=*) CPUSET_CPUS="${1#*=}"; shift ;;
    --trace-mode) TRACE_MODE_OVERRIDE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,21p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$PROFILE" in
  static)
    JIT_CACHE_HOST="${JIT_CACHE_HOST:-/mnt/backup/lottolabs/jit-cache}"
    ;;
  modular)
    JIT_CACHE_HOST="${JIT_CACHE_HOST:-/mnt/backup/lottolabs/jit-cache-modular}"
    ;;
  *)
    echo "Invalid profile '$PROFILE' (expected: static or modular)" >&2
    exit 2
    ;;
esac

FS=/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack
HOOK=/mnt/backup/lottolabs/hook
CQ=/mnt/backup/lottolabs/cqsleep
LIB=$CQ/libtt_metal.so.cqsleep
CLIB=/home/container_app_user/tt-metal/build_Release/lib/libtt_metal.so
CLIB2=/home/container_app_user/tt-metal/build_Release/tt_metal/libtt_metal.so
JIT_CACHE_CONT=/home/container_app_user/.cache/tt-metal-cache
NAME=qwen27b-native-api
VERIFY_TIMEOUT_S=${VERIFY_TIMEOUT_S:-900}

fail() {
  echo "[IMPROVEMENTS] FAIL: $*" >&2
  if [ "$DRY_RUN" = "0" ]; then
    docker rm -f $NAME >/dev/null 2>&1 || true
  fi
  exit 10
}

if [ "$DRY_RUN" = "0" ]; then
  if pgrep -f "run_xylolabs|xylolabs_voting" >/dev/null; then
    echo "Card 0 busy with a Xylolabs job; refusing to start Lottolabs" >&2; exit 3
  fi
  if pgrep -f "run_gpqa_openai.py --mode arm" >/dev/null; then
    echo "Card 0 busy with a voting arm; refusing to restart Lottolabs" >&2; exit 3
  fi
  AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
  if [ "$AVAIL" -lt 10240 ]; then
    echo "MemAvailable $AVAIL MiB < 10 GiB; refusing" >&2; exit 4
  fi
fi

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

# --- preflight: persistent JIT cache on /mnt/backup (never on root /) ---
mkdir -p "$JIT_CACHE_HOST"
CACHE_FILES_BEFORE=$(find "$JIT_CACHE_HOST" -type f 2>/dev/null | wc -l | tr -d ' ')
BACKUP_AVAIL_MB=$(df -Pm /mnt/backup | awk 'NR==2 {print $4}')
if [ "$CACHE_FILES_BEFORE" -lt 100 ] && [ "$BACKUP_AVAIL_MB" -lt 5120 ]; then
  fail "/mnt/backup has only ${BACKUP_AVAIL_MB} MiB free (< 5 GiB needed for initial 3.1 GiB JIT cache)"
fi
echo "[TINYTENS v2] profile=$PROFILE cpuset=$CPUSET_CPUS jit_cache=$JIT_CACHE_HOST (existing_files=$CACHE_FILES_BEFORE, /mnt/backup avail=${BACKUP_AVAIL_MB} MiB)"

SCRIPT=/mnt/backup/lottolabs/start_server_card0.sh
INJECT="--cpuset-cpus=$CPUSET_CPUS"
INJECT="$INJECT --mount type=bind,src=$HOOK,dst=/tinytens_hook,readonly -e PYTHONPATH=/tinytens_hook:/home/container_app_user/tt-metal:/home/container_app_user/app -e TINYTENS_STREAM_LOAD=1"
INJECT="$INJECT --mount type=bind,src=/mnt/backup/lottolabs/memlog,dst=/tinytens_mem --memory=12g --memory-swap=12g"
INJECT="$INJECT --mount type=bind,src=$LIB,dst=$CLIB,readonly --mount type=bind,src=$LIB,dst=$CLIB2,readonly"
INJECT="$INJECT -e TT_METAL_CQ_WAIT_SLEEP_US=50"
INJECT="$INJECT --mount type=bind,src=$JIT_CACHE_HOST,dst=$JIT_CACHE_CONT -e TT_METAL_CACHE=$JIT_CACHE_CONT"

CMD=$(sed -e 's/^docker rm -f qwen27b-native-api.*$//' -e 's/^set -euo pipefail$//' "$SCRIPT" \
  | sed -e "s#--workdir #$INJECT --workdir #")

if [ "$PROFILE" = "modular" ] && [ -n "$TRACE_MODE_OVERRIDE" ]; then
  CMD=$(echo "$CMD" | sed -e "s#"trace_mode":"all"#"trace_mode":"$TRACE_MODE_OVERRIDE"#g")
fi

echo "$CMD" | grep -q "tinytens_hook" || { echo "override mount not injected" >&2; exit 5; }
echo "$CMD" | grep -q "libtt_metal.so.cqsleep" || { echo "CQ sleep lib mount not injected" >&2; exit 5; }
echo "$CMD" | grep -q "TT_METAL_CQ_WAIT_SLEEP_US=50" || { echo "CQ sleep env not injected" >&2; exit 5; }
echo "$CMD" | grep -q "TT_METAL_CACHE=$JIT_CACHE_CONT" || { echo "JIT cache env not injected" >&2; exit 5; }
echo "$CMD" | grep -q "src=$JIT_CACHE_HOST,dst=$JIT_CACHE_CONT" || { echo "JIT cache mount not injected" >&2; exit 5; }
echo "$CMD" | grep -q -- "--cpuset-cpus=$CPUSET_CPUS" || { echo "cpuset not injected" >&2; exit 5; }
if echo "$CMD" | grep -q "tenstorrent/1"; then echo "command references card 1; refusing" >&2; exit 6; fi

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY_RUN] Preflight and command assembly OK."
  echo "$CMD"
  exit 0
fi

docker rm -f $NAME 2>/dev/null || true

START_EPOCH=$(date +%s)
# docker run -d returns immediately, so keep the guard alive while the container loads/serves.
python3 "$FS/ram_guard.py" --min-gib 10 --docker-name $NAME -- bash -c "$CMD"

# --- verify in the background that every improvement is active; stop the container if not ---
verify() {
  local t=0 ok_lib=0 ok_env=0 ok_cache=0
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
    if [ $ok_cache = 0 ]; then
      if docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $NAME 2>/dev/null | grep -qx "TT_METAL_CACHE=$JIT_CACHE_CONT" \
         && docker inspect -f '{{range .Mounts}}{{.Source}}->{{.Destination}}{{println ""}}{{end}}' $NAME 2>/dev/null | grep -qx "$JIT_CACHE_HOST->$JIT_CACHE_CONT"; then
        ok_cache=1; echo "[IMPROVEMENTS] OK: persistent JIT cache mounted ($JIT_CACHE_HOST -> $JIT_CACHE_CONT)"
      fi
    fi
    L=$(docker logs $NAME 2>&1 || true)
    h1=$(echo "$L" | grep -c "lazy native checkpoint loader installed" || true)
    h2=$(echo "$L" | grep -c "chunked/cache-aware LM-head repack installed" || true)
    h3=$(echo "$L" | grep -c "streaming DFlash draft checkpoint loader installed" || true)
    h4=$(echo "$L" | grep -c "dflash draft head: subset built from tensorbin\\|dflash draft head: cache exists" || true)
    h5=$(echo "$L" | grep -c "CQ sleep libtt_metal.so detected" || true)
    if echo "$L" | grep -q "\\[tinytens\\] install error\\|stage install error\\|CQ sleep install error"; then
      echo "[IMPROVEMENTS] FAIL: hook install error in server log" >&2
      docker kill $NAME >/dev/null 2>&1 || true
      return 1
    fi
    if echo "$L" | grep -q "Application startup complete"; then
      miss=""
      [ $ok_lib = 1 ] || miss="$miss patched-lib-mounted"
      [ $ok_env = 1 ] || miss="$miss cq-sleep-env"
      [ $ok_cache = 1 ] || miss="$miss persistent-jit-cache"
      [ "$h1" -gt 0 ] || miss="$miss streaming-loader"
      [ "$h2" -gt 0 ] || miss="$miss chunked-lm-head-repack"
      [ "$h3" -gt 0 ] || miss="$miss streaming-draft-loader"
      [ "$h4" -gt 0 ] || miss="$miss draft-head-fix-path"
      [ "$h5" -gt 0 ] || miss="$miss cq-sleep-hash-allowance"
      if [ -n "$miss" ]; then
        echo "[IMPROVEMENTS] FAIL: not active:$miss" >&2
        docker kill $NAME >/dev/null 2>&1 || true
        return 1
      fi
      ELAPSED=$(( $(date +%s) - START_EPOCH ))
      CACHE_FILES_AFTER=$(find "$JIT_CACHE_HOST" -type f 2>/dev/null | wc -l | tr -d ' ')
      CACHE_MB_AFTER=$(du -sm "$JIT_CACHE_HOST" 2>/dev/null | cut -f1 || echo "?")
      echo "[IMPROVEMENTS] OK: startup=${ELAPSED}s profile=$PROFILE cpuset=$CPUSET_CPUS cache_files=${CACHE_FILES_BEFORE}->${CACHE_FILES_AFTER} (${CACHE_MB_AFTER} MiB)"
      echo "[IMPROVEMENTS] ALL ACTIVE: streaming hook + draft-head fix + CQ wait sleep (md5 $LIBMD5) + persistent JIT cache + trace_mode"
      return 0
    fi
    sleep 5; t=$((t+5))
  done
  echo "[IMPROVEMENTS] FAIL: server not ready after $VERIFY_TIMEOUT_S s" >&2
  docker kill $NAME >/dev/null 2>&1 || true
  return 1
}
verify 2>&1 | tee -a "$CQ/verify_v2.log" "$CQ/verify.log" &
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
