#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export CUDA_VISIBLE_DEVICES=7,8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SWEEP_DIR="$ROOT_DIR/results/gsm8k_ouro14b_looped_echo_sweep_gpu78_n10_d64"
mkdir -p "$SWEEP_DIR"

for setting in "1 3" "1 5" "2 3" "2 5"; do
  read -r shallow_steps verification_threshold <<<"$setting"
  run_name="S${shallow_steps}_T${verification_threshold}"
  run_dir="$SWEEP_DIR/$run_name"
  mkdir -p "$run_dir"

  echo "[$(date -Ins)] starting $run_name on physical GPU 7=draft, GPU 8=target"
  timeout --signal=TERM --kill-after=30s 1200s \
    .venv-looped/bin/python evaluation/inference_echo_looped.py \
    --mode echo \
    --model-path ../LOOPSPEC/models/Ouro-1.4B \
    --draft-device cuda:0 \
    --target-device cuda:1 \
    --bench-name gsm8k \
    --model-id "ouro-1.4b-looped-echo-${run_name}-N10-D64" \
    --question-begin 0 \
    --question-end 100 \
    --answer-file "$run_dir/answers.jsonl" \
    --max-new-tokens 256 \
    --shallow-steps "$shallow_steps" \
    --verification-threshold "$verification_threshold" \
    --max-num-draft 64 \
    --max-nodes 300000 \
    --max-breadth 8 \
    --ngram 10 \
    --dtype bfloat16 \
    --attn-implementation sdpa \
    2>&1 | tee "$run_dir/run.log"
  echo "[$(date -Ins)] completed $run_name"
done

echo "[$(date -Ins)] sweep completed"
