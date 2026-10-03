#!/usr/bin/env bash
set -euo pipefail

repo_dir="/data/mazy/ECHO_loopspec/LOOPSPEC"
run_dir="$repo_dir/results/gsm8k_ouro14b_loopspec_1_2_echo_v2_n4_b8"
port=30013
server_pid=""

mkdir -p "$run_dir"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

cleanup() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "$repo_dir"

# The timeout is a safety net. Normal completion stops the server immediately.
setsid timeout --signal=TERM --kill-after=30s 3600s \
  env CUDA_VISIBLE_DEVICES=3 \
      LOOPSPEC_FORCE_NATIVE_ROPE=1 \
      HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 \
      TOKENIZERS_PARALLELISM=false \
      .venv/bin/python -m sglang_recurrent.server \
        --model models/Ouro-1.4B \
        --host 127.0.0.1 \
        --port "$port" \
        --loopspec --first 1 --second 2 \
        --echo-ngram 4 --echo-max-breadth 8 \
  >"$run_dir/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$run_dir/server.pid"

ready=0
for _ in $(seq 1 180); do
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
  echo "LoopSpec server did not become ready; see $run_dir/server.log" >&2
  exit 1
fi

env HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    .venv/bin/python -m evaluations \
      --trace-path "$run_dir/generation_tokens.jsonl" \
      --model sglang-generate \
      --include_path evaluations/tasks \
      --model_args "model=models/Ouro-1.4B,base_url=http://127.0.0.1:$port/generate,num_concurrent=1,max_retries=1,timeout=3600,max_length=2048" \
      --gen_kwargs "max_gen_toks=512,do_sample=false,temperature=0" \
      --tasks gsm8k_cot \
      --num_fewshot 3 \
      --batch_size 1 \
      --output_path "$run_dir/results.json" \
      --log_samples \
  2>&1 | tee "$run_dir/lm_eval.log"

