#!/bin/bash
# TinyTens: build libtt_metal.so for the jannisai Inkling 2 Mini P150 image with the CQ wait sleep patch
# (port of jaxily tt-metal 0d65228bdbd). Rebuilds unity_14 (contains system_memory_manager.cpp) and relinks.
# Runs in a throwaway container with NO Tenstorrent devices, 2 CPUs, low priority.
set -euo pipefail
D=/mnt/backup/inkling/cqsleep
IMG=tt-model/inkling-2-mini-p150:c3a51c0bb954
B=/home/container_app_user/tt-metal/build_Release
SRC=/home/container_app_user/tt-metal/tt_metal/impl/dispatch/system_memory_manager.cpp
U=tt_metal/impl/CMakeFiles/impl.dir/Unity/unity_14_cxx.cxx.o
NAME=tinytens-inkling-cqsleep-build
AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
if [ "$AVAIL" -lt 12288 ]; then echo "MemAvailable $AVAIL MiB < 12 GiB; refusing to build" >&2; exit 4; fi
docker rm -f $NAME >/dev/null 2>&1 || true
docker create --name $NAME --network none --memory=6g --memory-swap=6g --cpus=2 --entrypoint sleep $IMG 7200 >/dev/null
docker start $NAME >/dev/null
trap 'docker rm -f $NAME >/dev/null 2>&1 || true' EXIT
docker cp $NAME:$B/tt_metal/libtt_metal.so $D/libtt_metal.so.shipped
docker cp $NAME:$B/$U $D/unity_14.shipped.o

echo "== step 1: relink unchanged objects"
docker exec -w $B $NAME ninja -t commands tt_metal/libtt_metal.so | tail -1 > $D/link_cmd.sh
docker cp $D/link_cmd.sh $NAME:/tmp/link_cmd.sh
docker exec -w $B $NAME bash -c "sed -e 's#-o tt_metal/libtt_metal.so#-o /tmp/libtt_metal.relink.so#' /tmp/link_cmd.sh > /tmp/l.sh && bash /tmp/l.sh"
docker cp $NAME:/tmp/libtt_metal.relink.so $D/libtt_metal.so.relink

echo "== step 2: recompile unity_14 from unchanged source"
docker exec -w $B $NAME ninja -t commands tt_metal/impl/CMakeFiles/impl.dir/Unity/unity_14_cxx.cxx.o | tail -1 > $D/compile_cmd.sh
docker cp $D/compile_cmd.sh $NAME:/tmp/compile_cmd.sh
docker exec -w $B $NAME bash -c "sed -e 's#-o $U#-o /tmp/unity_14.orig.o#' /tmp/compile_cmd.sh > /tmp/c.sh && nice -n 19 bash /tmp/c.sh"
docker cp $NAME:/tmp/unity_14.orig.o $D/unity_14.rebuilt_orig.o

echo "== step 3: patch source, rebuild unity_14, relink"
docker cp $D/system_memory_manager.cpp $NAME:$SRC
docker exec -w $B $NAME bash -c "sed -e 's#-o $U#-o /tmp/unity_14.patched.o#' /tmp/compile_cmd.sh > /tmp/c.sh && nice -n 19 bash /tmp/c.sh"
docker exec -w $B $NAME cp /tmp/unity_14.patched.o $U
docker exec -w $B $NAME bash -c "sed -e 's#-o tt_metal/libtt_metal.so#-o /tmp/libtt_metal.cqsleep.so#' /tmp/link_cmd.sh > /tmp/l.sh && bash /tmp/l.sh"
docker cp $NAME:/tmp/unity_14.patched.o $D/unity_14.patched.o
docker cp $NAME:/tmp/libtt_metal.cqsleep.so $D/libtt_metal.so.cqsleep
echo "== done"
md5sum $D/*.so* $D/*.o
echo "strings patched:"; strings $D/libtt_metal.so.cqsleep | grep TT_METAL_CQ_WAIT || true
echo "strings shipped:"; strings $D/libtt_metal.so.shipped | grep TT_METAL_CQ_WAIT || true
