#!/bin/bash
# TinyTens: build a libtt_metal.so for the Lottolabs image with the CQ wait sleep patch.
# Rebuilds only the unity TU that contains system_memory_manager.cpp, then relinks libtt_metal.so
# from the image's existing object files. Runs in a throwaway container with NO Tenstorrent devices.
set -euo pipefail
D=/mnt/backup/lottolabs/cqsleep
IMG=lottolabs/qwen27b-tt-p150:ctx5-s27v9
B=/home/container_app_user/tt-metal/build_Release
SRC=/home/container_app_user/tt-metal/tt_metal/impl/dispatch/system_memory_manager.cpp
U=tt_metal/impl/CMakeFiles/impl.dir/Unity
NAME=tinytens-cqsleep-build
AVAIL=$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)
if [ "$AVAIL" -lt 12288 ]; then echo "MemAvailable $AVAIL MiB < 12 GiB; refusing to build" >&2; exit 4; fi
docker rm -f $NAME >/dev/null 2>&1 || true
docker create --name $NAME --memory=6g --memory-swap=6g --cpus=2 --entrypoint sleep $IMG 3600 >/dev/null
docker start $NAME >/dev/null
trap 'docker rm -f $NAME >/dev/null 2>&1 || true' EXIT

echo "== step 1: relink unchanged objects (sanity check that objects match the shipped lib)"
docker exec -w $B $NAME bash -c "$(sed 's#-o tt_metal/libtt_metal.so#-o /tmp/libtt_metal.relink.so#' $D/link_libtt_metal.sh)"
docker cp $NAME:$B/tt_metal/libtt_metal.so $D/libtt_metal.so.shipped
docker cp $NAME:/tmp/libtt_metal.relink.so $D/libtt_metal.so.relink

echo "== step 2: recompile unity_12 from unchanged source"
docker exec -w $B $NAME bash -c "$(sed 's#-o tt_metal/impl/CMakeFiles/impl.dir/Unity/unity_12_cxx.cxx.o#-o /tmp/unity_12.orig.o#' $D/compile_unity12.sh)"
docker cp $NAME:$B/$U/unity_12_cxx.cxx.o $D/unity_12.shipped.o
docker cp $NAME:/tmp/unity_12.orig.o $D/unity_12.rebuilt_orig.o

echo "== step 3: patch source, rebuild unity_12, relink"
docker cp $D/system_memory_manager.cpp $NAME:$SRC
docker exec -w $B $NAME bash -c "$(sed 's#-o tt_metal/impl/CMakeFiles/impl.dir/Unity/unity_12_cxx.cxx.o#-o /tmp/unity_12.patched.o#' $D/compile_unity12.sh)"
docker exec -w $B $NAME cp /tmp/unity_12.patched.o $U/unity_12_cxx.cxx.o
docker exec -w $B $NAME bash -c "$(sed 's#-o tt_metal/libtt_metal.so#-o /tmp/libtt_metal.cqsleep.so#' $D/link_libtt_metal.sh)"
docker cp $NAME:/tmp/unity_12.patched.o $D/unity_12.patched.o
docker cp $NAME:/tmp/libtt_metal.cqsleep.so $D/libtt_metal.so.cqsleep
echo "== done"
ls -la $D
md5sum $D/*.so* $D/*.o
echo "strings patched:"; strings $D/libtt_metal.so.cqsleep | grep TT_METAL_CQ_WAIT || true
echo "strings shipped:"; strings $D/libtt_metal.so.shipped | grep TT_METAL_CQ_WAIT || true

