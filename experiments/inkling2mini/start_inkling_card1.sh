#!/usr/bin/env bash
# TinyTens: start the jannisai Inkling 2 Mini P150 bundle on Card 1 ONLY (host /dev/tenstorrent/1),
# with every applicable TinyTens improvement loaded and verified. Fails loudly (non-zero exit,
# container removed) if an applicable improvement is not active.
#
#   Port chosen: jannisai/inkling-2-mini-p150 (tt-model container bundle, vLLM 0.26.0), default profile:
#   one P150, 1,048,576-token context, 16 seqs, DSpark speculative decoding. Pinned to chip 1 with
#   --device-id 1 (tt-model mounts only /dev/tenstorrent/1). Host port 8011 (8000 is Card 0's Qwen).
#
#   Improvements:
#   1. CQ wait sleep (TT_METAL_CQ_WAIT_SLEEP_US=50, port of jaxily tt-metal 0d65228bdbd): APPLIED.
#      The image's tt-metal (978f93b) busy-waits in system_memory_manager.cpp (yield on the timed path,
#      pure spin on the untimed path). Patched lib rebuilt from this image's own objects:
#      /mnt/backup/inkling/cqsleep/libtt_metal.so.cqsleep. Mounted over build_Release/lib/libtt_metal.so
#      (the copy _ttnncpp.so loads) and build_Release/tt_metal/libtt_metal.so.
#   2. Streaming / low-RSS weight loader: NOT APPLICABLE as a hook. The port reads its own native
#      tensorbin pack (bfp4_pack.py read_bytes) and the Qwen/Lottolabs sitecustomize hook targets the
#      Lottolabs checkpoint format. The pack is 19.58 GB on /mnt/backup; host RSS is watched by the
#      10 GiB RAM guard below and logged to memlog.
#   3. Chunked LM-head / draft-head repack and DFlash draft-head tile fix: NOT APPLICABLE. They patch
#      the Lottolabs Qwen3.8 loader and DFlash drafter; Inkling uses its checkpoint's DSpark drafter.
#   4. Compiled-kernel cache: the bundle already persists TT_METAL_CACHE/TT_CACHE_PATH on disk
#      (/mnt/backup/inkling/tt-cache, tt-tensors), so restarts reuse compiled kernels.
#
#   Refuses to start unless ~/tinytens/out/card1_free.flag exists (Card 1 released by DeepSeek).
#   Never mounts /dev/tenstorrent/0. Runs under the 10 GiB host-RAM guard. Runs in the foreground
#   while the container serves (like the Lottolabs launcher); start it with setsid/nohup.
set -euo pipefail
INK=/mnt/backup/inkling
CQ=$INK/cqsleep
FS=/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack
FLAG=/home/jake/tinytens/out/card1_free.flag
LIB=$CQ/libtt_metal.so.cqsleep
CLIB=/home/container_app_user/tt-metal/build_Release/lib/libtt_metal.so
CLIB2=/home/container_app_user/tt-metal/build_Release/tt_metal/libtt_metal.so
NAME=inkling2mini-card1
PORT=${PORT:-8011}
IMG=tt-model/inkling-2-mini-p150:c3a51c0bb954
VERIFY_TIMEOUT_S=${VERIFY_TIMEOUT_S:-3600}
LOG=$INK/launch_card1.log
mkdir -p $INK/tt-cache $INK/tt-weights $INK/tt-tensors $INK/memlog
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
fail() { log "[IMPROVEMENTS] FAIL: $*"; docker rm -f $NAME >/dev/null 2>&1 || true; exit 10; }

[ -f "$FLAG" ] || { log "card1_free.flag missing; Card 1 not released; refusing to start"; exit 3; }
AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
if [ "$AVAIL" -lt 10240 ]; then log "MemAvailable $AVAIL MiB < 10 GiB; refusing"; exit 4; fi
ROOTFREE=$(df -Pm / | awk 'NR==2{print $4}')
if [ "$ROOTFREE" -lt 3072 ]; then log "root filesystem has only $ROOTFREE MiB free (< 3 GiB); refusing"; exit 4; fi

# --- preflight: improvement files present and correct ---
[ -f "$LIB" ] || fail "patched libtt_metal.so missing: $LIB (run $CQ/build_cqsleep_lib.sh)"
# Search the file directly: with pipefail, "strings | grep -q" fails because strings
# gets SIGPIPE (141) when grep exits after the first match, even though the string exists.
LC_ALL=C grep -a -q -F TT_METAL_CQ_WAIT_SLEEP_US "$LIB" || fail "$LIB does not contain the CQ wait sleep patch"
LIBMD5=$(md5sum "$LIB" | cut -d' ' -f1)
[ -f "$CQ/libtt_metal.so.cqsleep.md5" ] || fail "recorded md5 missing: $CQ/libtt_metal.so.cqsleep.md5"
grep -q "^$LIBMD5 " "$CQ/libtt_metal.so.cqsleep.md5" || fail "patched lib md5 $LIBMD5 does not match recorded md5"

# weights complete?
SNAP=$INK/hf/hub/models--jannisai--Inkling-2-Mini-BFP4-BFP8-P150A/snapshots/d8dae6cf392c545da8d9b1abfb77c9a009c950ae
NFILES=$(find -L "$SNAP" -type f 2>/dev/null | wc -l)
[ "$NFILES" -ge 134 ] || fail "weights incomplete: $NFILES/134 files in $SNAP"
grep -q DONE $INK/dl_weights.log || fail "weights download not finished"

# --- resolve the tt-model docker command pinned to chip 1, port $PORT ---
CMD=$(cd $INK && HF_HOME=$INK/hf PATH=$HOME/.local/bin:$PATH timeout 120 tt serve jannisai/inkling-2-mini-p150 \
      --print --port $PORT --device-id 1 2>/dev/null | grep '^docker run ' || true)
[ -n "$CMD" ] || fail "could not resolve tt-model docker command"
echo "$CMD" | grep -q -- "--device /dev/tenstorrent/1:/dev/tenstorrent/1" || fail "command does not pin /dev/tenstorrent/1"
if echo "$CMD" | grep -q "tenstorrent/0"; then fail "command references Card 0; refusing"; fi
echo "$CMD" | grep -q -- "--device /dev/tenstorrent " && fail "command exposes all devices; refusing"
echo "$CMD" | grep -q -- "--device /dev/tenstorrent:/dev/tenstorrent" && fail "command exposes all devices; refusing"

# caches onto /mnt/backup (root filesystem is nearly full)
CMD=$(echo "$CMD" | sed -e "s#/home/jake/.cache/tt-model/inkling-2-mini-p150/cache:#$INK/tt-cache:#" \
  -e "s#/home/jake/.cache/tt-model/inkling-2-mini-p150/weights:#$INK/tt-weights:#" \
  -e "s#/home/jake/.cache/tt-model/inkling-2-mini-p150/tensors:#$INK/tt-tensors:#")
echo "$CMD" | grep -q "$INK/tt-cache" || fail "cache volume redirect failed"

# detached container with restart disabled; improvements injected
INJECT="-d --mount type=bind,src=$LIB,dst=$CLIB,readonly --mount type=bind,src=$LIB,dst=$CLIB2,readonly -e TT_METAL_CQ_WAIT_SLEEP_US=50 -v $INK/memlog:/tinytens_mem"
CMD=$(echo "$CMD" | sed -e "s#^docker run #docker run $INJECT #")
echo "$CMD" | grep -q "libtt_metal.so.cqsleep\|cqsleep" || fail "CQ sleep lib mount not injected"

docker rm -f $NAME >/dev/null 2>&1 || true
docker rm -f tt-model-inkling-2-mini-p150-default >/dev/null 2>&1 || true
log "launching $NAME on Card 1, port $PORT (patched lib md5 $LIBMD5)"
echo "$CMD" | sed -e "s#--name tt-model-inkling-2-mini-p150-default#--name $NAME#" > $INK/last_docker_cmd.txt
bash -c "$(cat $INK/last_docker_cmd.txt)" >> "$LOG" 2>&1 || fail "docker run failed"
sleep 3
docker ps --format '{{.Names}}' | grep -qx $NAME || { docker logs $NAME >> "$LOG" 2>&1 || true; fail "container not running after docker run"; }
# confirm the container sees only chip 1
DEVS=$(docker inspect -f '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' $NAME)
log "container devices: $DEVS"
[ "$(echo $DEVS | xargs)" = "/dev/tenstorrent/1" ] || fail "container device list is not exactly /dev/tenstorrent/1: $DEVS"

# --- verify improvements; stop the container if not active ---
verify() {
  local t=0 ok_lib=0 ok_env=0
  while [ $t -lt $VERIFY_TIMEOUT_S ]; do
    if [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" != "true" ]; then
      echo "[IMPROVEMENTS] FAIL: container stopped before verification finished"; docker logs $NAME 2>&1 | tail -30; return 1
    fi
    if [ $ok_lib = 0 ]; then
      m1=$(docker exec $NAME md5sum $CLIB 2>/dev/null | cut -d' ' -f1 || true)
      m2=$(docker exec $NAME md5sum $CLIB2 2>/dev/null | cut -d' ' -f1 || true)
      if [ "$m1" = "$LIBMD5" ] && [ "$m2" = "$LIBMD5" ]; then
        loaded=$(docker exec $NAME bash -c 'for p in /proc/[0-9]*; do grep -l libtt_metal.so $p/maps 2>/dev/null; done | head -1' || true)
        ok_lib=1; echo "[IMPROVEMENTS] OK: patched libtt_metal.so mounted at both paths (md5 $LIBMD5)"
      fi
    fi
    if [ $ok_env = 0 ]; then
      if docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $NAME 2>/dev/null | grep -qx "TT_METAL_CQ_WAIT_SLEEP_US=50"; then
        ok_env=1; echo "[IMPROVEMENTS] OK: TT_METAL_CQ_WAIT_SLEEP_US=50 set in container env"
      fi
    fi
    L=$(docker logs $NAME 2>&1 || true)
    if echo "$L" | grep -q -i -E "Traceback|TT_THROW|runtime error|fault|thermal|throttl"; then
      echo "[IMPROVEMENTS] WARNING: server log has an error/fault keyword: $(echo "$L" | grep -i -E 'Traceback|TT_THROW|runtime error|fault|thermal|throttl' | tail -2 | tr '\n' ' ')"
    fi
    if curl -s -m 5 localhost:$PORT/v1/models 2>/dev/null | grep -q inkling; then
      miss=""
      [ $ok_lib = 1 ] || miss="$miss patched-lib-mounted"
      [ $ok_env = 1 ] || miss="$miss cq-sleep-env"
      if [ -n "$miss" ]; then echo "[IMPROVEMENTS] FAIL: not active:$miss"; docker kill $NAME >/dev/null 2>&1 || true; return 1; fi
      PID=$(docker inspect -f '{{.State.Pid}}' $NAME)
      MAPPED=$(sudo -n grep -c cqsleep /proc/$PID/maps 2>/dev/null || grep -c "libtt_metal" /proc/$PID/maps 2>/dev/null || echo "?")
      echo "[IMPROVEMENTS] ALL ACTIVE: CQ wait sleep (lib md5 $LIBMD5, TT_METAL_CQ_WAIT_SLEEP_US=50); N/A here: Qwen streaming hook, LM-head/draft repack, DFlash draft-head fix"
      return 0
    fi
    sleep 5; t=$((t+5))
  done
  echo "[IMPROVEMENTS] FAIL: server not ready after $VERIFY_TIMEOUT_S s"; docker kill $NAME >/dev/null 2>&1 || true; return 1
}
verify >> $CQ/verify.log 2>&1 &
VPID=$!

# --- RAM guard + memory log while the container serves ---
while [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" = "true" ]; do
  AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
  CRSS=$(docker stats --no-stream --format '{{.MemUsage}}' $NAME 2>/dev/null | cut -d/ -f1)
  echo "$(date -Is) avail_mib=$AVAIL container_mem=$CRSS" >> $INK/memlog/mem.log
  if [ "$AVAIL" -lt 10240 ]; then
    log "[RAM_GUARD] MemAvailable $AVAIL MiB < 10 GiB; stopping $NAME"
    docker kill $NAME >/dev/null 2>&1 || true
    exit 137
  fi
  sleep 2
done
wait $VPID || exit 10
log "$NAME exited"
