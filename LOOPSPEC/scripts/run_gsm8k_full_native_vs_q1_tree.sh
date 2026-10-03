#!/usr/bin/env bash
set -euo pipefail

# Sequential full GSM8K comparison: native LoopSpec vs. validated q1 tree only.
repo_dir="/data/mazy/ECHO_loopspec/LOOPSPEC"
gpu_id="${1:-9}"
port="${2:-32491}"
run_tag="${RUN_TAG:-20260926}"
if [[ ! "$gpu_id" =~ ^[0-9]+$ || ! "$port" =~ ^[0-9]+$ || ! "$run_tag" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "usage: $0 [gpu-id] [port]; RUN_TAG must be alphanumeric, '-' or '_'" >&2
  exit 2
fi

run_dir="$repo_dir/results/gsm8k_full_native_vs_q1tree32d6_gate4_${run_tag}_gpu${gpu_id}"
if [[ -e "$run_dir" ]]; then
  echo "refusing to overwrite existing run directory: $run_dir" >&2
  exit 2
fi
mkdir -p "$run_dir"

# The home cache is read-only in this runtime; copy the small cached Arrow data
# into a run-local writable cache so datasets can create lock files offline.
original_dataset_cache="/data/mazy/.cache/huggingface/datasets/gsm8k"
lm_eval_dataset_cache="/data/mazy/.cache/huggingface/datasets/openai___gsm8k"
mkdir -p "$run_dir/hf_datasets_cache"
cp -a "$original_dataset_cache" "$run_dir/hf_datasets_cache/"
cp -a "$lm_eval_dataset_cache" "$run_dir/hf_datasets_cache/"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_CACHE="$run_dir/hf_datasets_cache"
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LOOPSPEC_FORCE_NATIVE_ROPE=1 LOOPSPEC_DISABLE_JIT_KVCACHE=1
export CUDA_VISIBLE_DEVICES="$gpu_id"
cd "$repo_dir"

python_bin="$repo_dir/.venv/bin/python"
dataset_size="$($python_bin -c 'from datasets import load_dataset; print(len(load_dataset("openai/gsm8k", "main", split="test")))')"
if [[ "$dataset_size" != "1319" ]]; then
  echo "expected full GSM8K test split (1319), got $dataset_size" >&2
  exit 3
fi

server_pid=""
stop_server() {
  if [[ -n "$server_pid" ]]; then
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=""
  fi
}
trap stop_server EXIT INT TERM

printf 'run_dir=%s gpu=%s port=%s gsm8k_test=%s fewshot=3 max_gen_toks=512 seed=0\n' \
  "$run_dir" "$gpu_id" "$port" "$dataset_size" | tee "$run_dir/run_info.txt"
printf 'config=native LoopSpec vs q1-tree-only(nodes=32,depth=6,min_mean_accepted=4,ngram=4,breadth=4); block_commit=off\n' \
  | tee -a "$run_dir/run_info.txt"

for mode in native q1tree32d6_gate4; do
  mode_dir="$run_dir/$mode"
  mkdir -p "$mode_dir/tvm_ffi_cache"
  mode_args=(--loopspec --first 1 --second 2)
  if [[ "$mode" == "q1tree32d6_gate4" ]]; then
    mode_args+=(
      --echo-ngram 4 --echo-max-breadth 4
      --echo-q1-tree-nodes 32 --echo-q1-tree-depth 6
      --echo-q1-tree-min-mean-accepted 4
    )
  fi

  printf 'starting mode=%s at %s\n' "$mode" "$(date -Is)" | tee -a "$run_dir/run_info.txt"
  export TVM_FFI_CACHE_DIR="$mode_dir/tvm_ffi_cache"
  setsid timeout --signal=TERM --kill-after=60s 10800s \
    "$python_bin" -m sglang_recurrent.server \
      --model models/Ouro-1.4B --host 127.0.0.1 --port "$port" \
      --random-seed 0 "${mode_args[@]}" \
    >"$mode_dir/server.log" 2>&1 &
  server_pid=$!
  printf '%s\n' "$server_pid" >"$mode_dir/server.pid"

  ready=0
  for _ in $(seq 1 600); do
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
    echo "server failed to become ready for $mode; inspect $mode_dir/server.log" >&2
    exit 1
  fi

  "$python_bin" -m evaluations \
    --trace-path "$mode_dir/generation_tokens.jsonl" \
    --model sglang-generate --include_path evaluations/tasks \
    --model_args "model=models/Ouro-1.4B,base_url=http://127.0.0.1:$port/generate,num_concurrent=1,max_retries=3,timeout=120,max_length=2048" \
    --gen_kwargs "max_gen_toks=512,do_sample=false,temperature=0" \
    --tasks gsm8k_cot --num_fewshot 3 --batch_size 1 \
    --output_path "$mode_dir/results.json" --log_samples \
    >"$mode_dir/lm_eval.log" 2>&1
  printf 'finished mode=%s at %s\n' "$mode" "$(date -Is)" | tee -a "$run_dir/run_info.txt"
  stop_server

  for _ in $(seq 1 60); do
    if ! curl --noproxy '*' -fsS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
done

printf 'both full GSM8K arms completed; results and generation traces are under %s\n' "$run_dir"
