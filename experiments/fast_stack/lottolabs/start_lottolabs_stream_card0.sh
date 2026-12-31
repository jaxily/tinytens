#!/usr/bin/env bash
# TinyTens: start Lottolabs Qwen3.8-27B s27v9 on Card 0 ONLY, with the streaming common.py override
# bind-mounted and the 10 GiB host-RAM guard. Prepared offline; DO NOT run while Card 0 is busy
# (Xylolabs gate / voting arms) and never expose /dev/tenstorrent/1.
set -euo pipefail
FS=/home/jake/tinytens/out/gpqa-eval/qwen38/fast_stack
if pgrep -f "run_xylolabs|xylolabs_voting" >/dev/null; then
  echo "Card 0 busy with a Xylolabs job; refusing to start Lottolabs" >&2; exit 3
fi
AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
if [ "$AVAIL" -lt 10240 ]; then echo "MemAvailable $AVAIL MiB < 10 GiB; refusing" >&2; exit 4; fi

SCRIPT=/mnt/backup/lottolabs/start_server_card0.sh
CMD=$(sed -e 's/^docker rm -f qwen27b-native-api.*$//' -e 's/^set -euo pipefail$//' "$SCRIPT" \
  | sed -e 's#--workdir #--mount type=bind,src=/mnt/backup/lottolabs/hook,dst=/tinytens_hook,readonly -e PYTHONPATH=/tinytens_hook:/home/container_app_user/tt-metal:/home/container_app_user/app -e TINYTENS_STREAM_LOAD=1 --mount type=bind,src=/mnt/backup/lottolabs/memlog,dst=/tinytens_mem --memory=12g --memory-swap=12g --workdir #')
docker rm -f qwen27b-native-api 2>/dev/null || true
echo "$CMD" | grep -q "tinytens_hook" || { echo "override mount not injected" >&2; exit 5; }
if echo "$CMD" | grep -q "tenstorrent/1"; then echo "command references card 1; refusing" >&2; exit 6; fi
# docker run -d returns immediately, so keep the guard alive while the container loads/serves.
python3 "$FS/ram_guard.py" --min-gib 10 --docker-name qwen27b-native-api -- bash -c "$CMD"
while [ "$(docker inspect -f '{{.State.Running}}' qwen27b-native-api 2>/dev/null)" = "true" ]; do
  AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
  if [ "$AVAIL" -lt 10240 ]; then
    echo "[RAM_GUARD] MemAvailable $AVAIL MiB < 10 GiB; stopping qwen27b-native-api" >&2
    docker kill qwen27b-native-api >/dev/null 2>&1 || true
    exit 137
  fi
  sleep 0.5
done
