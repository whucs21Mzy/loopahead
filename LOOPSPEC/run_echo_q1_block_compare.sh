#!/usr/bin/env bash
set -euo pipefail

# Sequential, same-GPU comparison. The third arm isolates chain retrieval from
# the eager EXTEND / full-logit overhead of the experimental block runtime.
gpu_id="${1:-7}"
port="${2:-32170}"
run_tag="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
if [[ ! "$gpu_id" =~ ^[0-9]+$ || ! "$port" =~ ^[0-9]+$ || ! "$run_tag" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "usage: $0 [gpu-id] [port]; RUN_TAG must be alphanumeric, '-' or '_'" >&2
  exit 2
fi

repo_dir="/data/mazy/ECHO_loopspec/LOOPSPEC"
run_dir="$repo_dir/results/echo_q1_block_compare_${run_tag}_gpu${gpu_id}"
mkdir -p "$run_dir"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LOOPSPEC_FORCE_NATIVE_ROPE=1 LOOPSPEC_DISABLE_JIT_KVCACHE=1
export CUDA_VISIBLE_DEVICES="$gpu_id"
cd "$repo_dir"

server_pid=""
stop_server() {
  if [[ -n "$server_pid" ]]; then
    # setsid makes the timeout process its own process group. Stop only that
    # group, including SGLang's scheduler/detokenizer children.
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=""
  fi
}
trap stop_server EXIT INT TERM

printf 'run_dir=%s gpu=%s port=%s limit=20 max_gen_toks=512 seed=0\n' "$run_dir" "$gpu_id" "$port"
for mode in pure no_chain echo_block; do
  mode_dir="$run_dir/$mode"
  mkdir -p "$mode_dir/tvm_ffi_cache"
  mode_args=(--loopspec --first 1 --second 2)
  case "$mode" in
    pure) ;;
    no_chain) mode_args+=(--echo-ngram 4096 --echo-max-breadth 8 --echo-q1-block-size 4) ;;
    echo_block) mode_args+=(--echo-ngram 4 --echo-max-breadth 8 --echo-q1-block-size 4) ;;
  esac

  printf 'starting mode=%s at %s\n' "$mode" "$(date -Is)"
  export TVM_FFI_CACHE_DIR="$mode_dir/tvm_ffi_cache"
  setsid timeout --signal=TERM --kill-after=30s 3600s \
    .venv/bin/python -m sglang_recurrent.server \
      --model models/Ouro-1.4B --host 127.0.0.1 --port "$port" \
      --random-seed 0 "${mode_args[@]}" \
    >"$mode_dir/server.log" 2>&1 &
  server_pid=$!
  printf '%s\n' "$server_pid" >"$mode_dir/server.pid"

  ready=0
  for _ in $(seq 1 300); do
    if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "server failed mode=$mode; inspect $mode_dir/server.log" >&2
    exit 1
  fi

  .venv/bin/python -m evaluations \
    --trace-path "$mode_dir/generation_tokens.jsonl" \
    --model sglang-generate --include_path evaluations/tasks \
    --model_args "model=models/Ouro-1.4B,base_url=http://127.0.0.1:$port/generate,num_concurrent=1,max_retries=1,timeout=3600,max_length=2048" \
    --gen_kwargs "max_gen_toks=512,do_sample=false,temperature=0" \
    --tasks gsm8k_cot --num_fewshot 3 --batch_size 1 --limit 20 \
    --output_path "$mode_dir/results.json" --log_samples \
    >"$mode_dir/lm_eval.log" 2>&1
  printf 'finished mode=%s at %s\n' "$mode" "$(date -Is)"
  stop_server
  # Verify the previous server released the port before starting the next arm.
  for _ in $(seq 1 30); do
    if ! curl --noproxy '*' -fsS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
done

.venv/bin/python scripts/summarize_echo_q1_block_compare.py "$run_dir" \
  >"$run_dir/summary.json"
printf 'comparison complete: %s/summary.json\n' "$run_dir"
