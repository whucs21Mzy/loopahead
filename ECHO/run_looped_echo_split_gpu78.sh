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

RUN_DIR="$ROOT_DIR/results/gsm8k_ouro14b_looped_echo_split_gpu78_100_stop_q"
mkdir -p "$RUN_DIR"
ANSWER_FILE="$RUN_DIR/answers.jsonl"
LOG_FILE="$RUN_DIR/run.log"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date -Ins)] physical GPU 7=draft, GPU 8=target"
echo "[$(date -Ins)] hard timeout: 3600 seconds"

timeout --signal=TERM --kill-after=30s 3600s \
  .venv-looped/bin/python evaluation/inference_echo_looped.py \
  --model-path ../LOOPSPEC/models/Ouro-1.4B \
  --draft-device cuda:0 \
  --target-device cuda:1 \
  --bench-name gsm8k \
  --model-id ouro-1.4b-looped-echo-split \
  --question-begin 0 \
  --question-end 100 \
  --answer-file "$ANSWER_FILE" \
  --max-new-tokens 256 \
  --shallow-steps 2 \
  --verification-threshold 5 \
  --max-num-draft 64 \
  --max-nodes 300000 \
  --max-breadth 8 \
  --ngram 4 \
  --dtype bfloat16 \
  --attn-implementation sdpa

echo "[$(date -Ins)] completed"
