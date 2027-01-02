#!/bin/bash
cd /Users/matt/.omp/wt/perf-decode-roofline-01a2-739993c
export DEC_QS=1 LUNATIC_DEC_ATTN=1
for n in stock noscore nopv noexp nobars stock; do
  echo ARM $n; python3 tmp/one/decision_ttft.py tmp/ndk_profile/lunatic-local.$n /Users/matt/.omp/wt/perf-decode-roofline-01a2-739993c/tmp/models/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf 32768 40960
done
