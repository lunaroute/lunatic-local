#!/bin/bash
# usage: bench_server.sh <label> [extra llama-server args...]
LABEL=$1; shift
BIN=./build-vulkan/bin/llama-server
$BIN -m models/Qwen3.8-27B-UD-IQ4_XS.gguf -ngl 99 -fa 1 -t 8 \
  --port 8099 --host 127.0.0.1 -c 8192 -n 512 "$@" > /tmp/srv-$LABEL.log 2>&1 &
PID=$!
for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8099/health >/dev/null 2>&1 && break
  kill -0 $PID 2>/dev/null || { echo "$LABEL: SERVER DIED"; tail -5 /tmp/srv-$LABEL.log; exit 1; }
  sleep 1
done
# warmup
curl -s http://127.0.0.1:8099/completion -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","n_predict":8,"cache_prompt":false}' >/dev/null
RESP=$(curl -s http://127.0.0.1:8099/completion -H 'Content-Type: application/json' \
  -d '{"prompt":"Write a detailed technical explanation of how transformer attention works, covering queries, keys, values, and multi-head attention.","n_predict":512,"cache_prompt":false,"temperature":0}')
echo "$RESP" | python3 -c "
import json,sys
d=json.load(sys.stdin); t=d.get('timings',{})
print('$LABEL: pp %.1f t/s | tg %.2f t/s | drafted %s accepted %s'%(
 t.get('prompt_per_second',0), t.get('predicted_per_second',0),
 d.get('tokens_drafted','-'), d.get('tokens_predicted','-')))
" 2>/dev/null || { echo "$LABEL failed"; echo "$RESP" | head -c 300; }
kill $PID 2>/dev/null; wait $PID 2>/dev/null
