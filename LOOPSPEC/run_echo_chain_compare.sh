#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <gpu-id> <legacy|chain> <port>" >&2
  exit 2
fi

gpu_id="$1"
mode="$2"
port="$3"
if [[ "$mode" != "legacy" && "$mode" != "chain" && "$mode" != "pure" && "$mode" != "chain_gap0" ]]; then
  echo "mode must be legacy, chain, pure, or chain_gap0" >&2
  exit 2
fi

repo_dir="/data/mazy/ECHO_loopspec/LOOPSPEC"
run_dir="$repo_dir/results/gsm8k_ouro14b_echo_chain20_seed0_${mode}_gpu${gpu_id}"
if [[ "$mode" == "chain_gap0" ]]; then
  run_dir="${run_dir}_strict"
fi
if [[ -n "${RUN_TAG:-}" ]]; then
  if [[ ! "$RUN_TAG" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "RUN_TAG must contain only letters, digits, underscore or hyphen" >&2
    exit 2
  fi
  run_dir="${run_dir}_${RUN_TAG}"
fi
mkdir -p "$run_dir"
mkdir -p "$run_dir/tvm_ffi_cache"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

server_pid=""
cleanup() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "$repo_dir"
mode_args=(--loopspec --first 1 --second 2)
if [[ "$mode" != "pure" ]]; then
  mode_args+=(--echo-ngram 4 --echo-max-breadth 8)
fi
if [[ "$mode" == "chain" ]]; then
  mode_args+=(
    --echo-chain-depth 4
    --echo-chain-branches "${ECHO_CHAIN_BRANCHES:-1}"
    --echo-chain-logit-gap "${ECHO_CHAIN_LOGIT_GAP:-1.0}"
    --echo-history-min-support "${ECHO_HISTORY_MIN_SUPPORT:-1}"
    --echo-history-min-agreement "${ECHO_HISTORY_MIN_AGREEMENT:-0.0}"
  )
  if [[ -n "${ECHO_HISTORY_LOGIT_GAP:-}" ]]; then
    mode_args+=(--echo-history-logit-gap "$ECHO_HISTORY_LOGIT_GAP")
  fi
  if [[ -n "${ECHO_BONUS_LOGIT_GAP:-}" ]]; then
    mode_args+=(--echo-bonus-logit-gap "$ECHO_BONUS_LOGIT_GAP")
  fi
elif [[ "$mode" == "chain_gap0" ]]; then
  mode_args+=(--echo-chain-depth 4 --echo-chain-logit-gap 0.0)
fi

setsid timeout --signal=TERM --kill-after=30s 1800s \
  env CUDA_VISIBLE_DEVICES="$gpu_id" \
      LOOPSPEC_FORCE_NATIVE_ROPE=1 \
      HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 \
      TOKENIZERS_PARALLELISM=false \
      TVM_FFI_CACHE_DIR="$run_dir/tvm_ffi_cache" \
      .venv/bin/python -m sglang_recurrent.server \
        --model models/Ouro-1.4B \
        --host 127.0.0.1 --port "$port" \
        --random-seed 0 \
        "${mode_args[@]}" \
  >"$run_dir/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$run_dir/server.pid"

ready=0
for _ in $(seq 1 240); do
  if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "LoopSpec server did not become ready: $run_dir/server.log" >&2
  exit 1
fi

env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    .venv/bin/python -m evaluations \
      --trace-path "$run_dir/generation_tokens.jsonl" \
      --model sglang-generate \
      --include_path evaluations/tasks \
      --model_args "model=models/Ouro-1.4B,base_url=http://127.0.0.1:$port/generate,num_concurrent=1,max_retries=1,timeout=3600,max_length=2048" \
      --gen_kwargs "max_gen_toks=512,do_sample=false,temperature=0" \
      --tasks gsm8k_cot --num_fewshot 3 --batch_size 1 --limit 20 \
      --output_path "$run_dir/results.json" --log_samples \
  2>&1 | tee "$run_dir/lm_eval.log"
