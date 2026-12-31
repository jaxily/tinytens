#!/bin/bash
# Stop the Lottolabs server (freeing Card 0) once Run B reaches the yield threshold or the gate logs a yield.
G=$HOME/tinytens/out/gpqa-eval/qwen38/fast_stack/lottolabs_stream/gate
DS=$HOME/tinytens/out/gpqa-eval/ds16k_1card/outputs.jsonl
while docker ps --format "{{.Names}}" | grep -q qwen27b-native-api; do
  n=$(python3 -c "import json;print(len({json.loads(l)['id'] for l in open('$DS') if l.strip()}))" 2>/dev/null || echo 0)
  if [ "$n" -ge 190 ] || grep -q "Yielding Card 0" $G/run.log 2>/dev/null; then
    echo "$(date -Is) yielding Card 0 (ds16k done=$n)" >> $G/yield.log
    docker stop -t 20 qwen27b-native-api >/dev/null 2>&1
    break
  fi
  sleep 30
done
