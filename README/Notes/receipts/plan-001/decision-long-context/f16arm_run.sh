#!/bin/bash
cd /Users/matt/.omp/wt/perf-decode-roofline-01a2-739993c
M=tmp/models/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
B=tmp/pr476gate/lunatic-local.pr476
export DEC_QS=1
for i in 1 2 3; do
  echo "PAIR $i default"; env -u LUNATIC_DEC_F16 python3 tmp/one/decision_ttft.py $B $M 32768 40960
  echo "PAIR $i quant"; env LUNATIC_DEC_F16=0 python3 tmp/one/decision_ttft.py $B $M 32768 40960
done
