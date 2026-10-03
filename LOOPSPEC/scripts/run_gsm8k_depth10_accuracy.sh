#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
gpu_id="${1:?usage: $0 GPU PORT MODE TAG [LIMIT]}"
port="${2:?usage: $0 GPU PORT MODE TAG [LIMIT]}"
mode="${3:?usage: $0 GPU PORT MODE TAG [LIMIT]}"
tag="${4:?usage: $0 GPU PORT MODE TAG [LIMIT]}"
limit="${5:-}"
tree_decode_attention="${GSM8K_TREE_DECODE_ATTENTION:-0}"
tree_warmup_tokens="${GSM8K_TREE_WARMUP_TOKENS:-0}"
if [[ ! "$gpu_id" =~ ^[0-9]+$ || ! "$port" =~ ^[0-9]+$ || ! "$tag" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "invalid GPU, port, or tag" >&2
  exit 2
fi
if [[ "$mode" != native && "$mode" != fusion && "$mode" != native_sglang ]]; then
  echo "mode must be native, fusion, or native_sglang" >&2
  exit 2
fi
if [[ -n "$limit" && ( ! "$limit" =~ ^[0-9]+$ || "$limit" -lt 1 || "$limit" -gt 1319 ) ]]; then
  echo "limit must be between 1 and 1319" >&2
  exit 2
fi
if [[ "$tree_decode_attention" != 0 && "$tree_decode_attention" != 1 ]]; then
  echo "GSM8K_TREE_DECODE_ATTENTION must be 0 or 1" >&2
  exit 2
fi
if [[ ! "$tree_warmup_tokens" =~ ^[0-9]+$ ]]; then
  echo "GSM8K_TREE_WARMUP_TOKENS must be a nonnegative integer" >&2
  exit 2
fi

run_dir="$repo_dir/results/gsm8k_depth10_accuracy_${tag}_${mode}_gpu${gpu_id}"
if [[ -e "$run_dir" ]]; then
  echo "refusing to overwrite $run_dir" >&2
  exit 2
fi
mkdir -p "$run_dir/tvm_ffi_cache" "$run_dir/hf_datasets_cache"
cd "$repo_dir"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
unset LOOPSPEC_TREE_DECODE_ATTENTION LOOPSPEC_SINGLETON_VERIFY_ATTENTION
unset LOOPSPEC_Q1_BLOCK_PREPARE_AHEAD LOOPSPEC_Q1_BLOCK_PARALLEL_TAIL
unset LOOPSPEC_Q1_BLOCK_ADAPTIVE_WIDTH
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_CACHE="$run_dir/hf_datasets_cache"
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LOOPSPEC_FORCE_NATIVE_ROPE=1 LOOPSPEC_DISABLE_JIT_KVCACHE=1
export LOOPSPEC_Q1_BLOCK_STAGGERED=0
export LOOPSPEC_ECHO_Q1_HISTORY_SPAN=8 LOOPSPEC_ECHO_Q1_HISTORY_CHAIN=1
if [[ "$tree_decode_attention" == 1 ]]; then
  export LOOPSPEC_TREE_DECODE_ATTENTION=1
fi
export CUDA_VISIBLE_DEVICES="$gpu_id"
export TVM_FFI_CACHE_DIR="$run_dir/tvm_ffi_cache"

python_bin="$repo_dir/.venv/bin/python"
dataset_size="$($python_bin -c 'from datasets import Dataset; print(len(Dataset.from_file("results/gsm8k_full_native_vs_q1tree32d6_gate4_20260926_gpu9/hf_datasets_cache/gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866/gsm8k-test.arrow")))')"
if [[ "$dataset_size" != 1319 ]]; then
  echo "expected GSM8K test size 1319, got $dataset_size" >&2
  exit 3
fi

mode_args=()
if [[ "$mode" != native_sglang ]]; then
  mode_args+=(--loopspec --first 1 --second 2)
fi
if [[ "$mode" == fusion ]]; then
  mode_args+=(
    --echo-ngram 4 --echo-max-breadth 4
    --echo-q1-tree-nodes 16 --echo-q1-tree-depth 10
    --echo-q1-tree-min-history-support 3 --echo-q1-tree-min-mean-accepted 3
    --echo-q1-tree-warmup-tokens "$tree_warmup_tokens"
    --echo-q1-block-consume --echo-q1-block-min-tokens 5
    --echo-q1-block-min-acceptance-ratio 0.75 --echo-q1-block-commit
    --echo-q1-block-bonus-prefetch --echo-q1-block-bonus-q2-overlap
    --echo-q1-block-bonus-wavefront
  )
fi

printf 'mode=%s gpu=%s port=%s limit=%s dataset_size=%s\n' "$mode" "$gpu_id" "$port" "${limit:-all}" "$dataset_size" >"$run_dir/run_info.txt"
printf 'protocol=gsm8k_cot 3-shot greedy seed=0 max_gen_toks=512 ignore_eos=false\n' >>"$run_dir/run_info.txt"
printf 'fusion=16nodes depth10 breadth4 support3 gate3 block_min5 history_span8 chain=1 staggered=0 bonus_wavefront=1\n' >>"$run_dir/run_info.txt"
printf 'server_args=%s\n' "${mode_args[*]}" >>"$run_dir/run_info.txt"
printf 'tree_decode_attention=%s\n' "$tree_decode_attention" >>"$run_dir/run_info.txt"
printf 'tree_warmup_tokens=%s\n' "$tree_warmup_tokens" >>"$run_dir/run_info.txt"

server_pid=""
stop_server() {
  if [[ -n "$server_pid" ]]; then
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=""
  fi
}
trap stop_server EXIT INT TERM

if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
  echo "port $port already has a server" >&2
  exit 4
fi
setsid timeout --signal=TERM --kill-after=60s 10800s \
  "$python_bin" -m sglang_recurrent.server \
    --model models/Ouro-1.4B --host 127.0.0.1 --port "$port" \
    --random-seed 0 "${mode_args[@]}" \
  >"$run_dir/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$run_dir/server.pid"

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
  echo "server failed to become ready; inspect $run_dir/server.log" >&2
  exit 1
fi

eval_args=(
  --trace-path "$run_dir/generation_tokens.jsonl"
  --model sglang-generate --include_path evaluations/tasks
  --model_args "model=models/Ouro-1.4B,base_url=http://127.0.0.1:$port/generate,num_concurrent=1,max_retries=3,timeout=120,max_length=2048"
  --gen_kwargs "max_gen_toks=512,do_sample=false,temperature=0"
  --tasks gsm8k_cot_local --num_fewshot 3 --batch_size 1
  --output_path "$run_dir/results.json" --log_samples
)
if [[ -n "$limit" ]]; then
  eval_args+=(--limit "$limit")
fi
"$python_bin" -m evaluations "${eval_args[@]}" >"$run_dir/lm_eval.log" 2>&1
printf 'complete=%s\n' "$(date -Is)" >>"$run_dir/run_info.txt"
