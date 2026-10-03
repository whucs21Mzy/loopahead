#!/usr/bin/env bash
set -euo pipefail

repo_dir="/data/mazy/ECHO_loopspec/LOOPSPEC"
gpu_id="${1:?GPU id required}"
port="${2:?port required}"
run_tag="${3:?run tag required}"
mode_order="${4:?mode order required}"
prompt_order="${5:?prompt-set order required}"
fusion_tree_depth="${FUSION_TREE_DEPTH:-6}"
fusion_block_staggered="${FUSION_BLOCK_STAGGERED:-1}"
fusion_tree_warmup_tokens="${FUSION_TREE_WARMUP_TOKENS:-0}"

if [[ ! "$gpu_id" =~ ^[0-9]+$ || ! "$port" =~ ^[0-9]+$ || ! "$run_tag" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "invalid gpu, port, or run tag" >&2
  exit 2
fi
if [[ ! "$fusion_tree_depth" =~ ^[0-9]+$ ]] || (( fusion_tree_depth < 5 || fusion_tree_depth > 16 )); then
  echo "FUSION_TREE_DEPTH must be an integer from 5 to 16" >&2
  exit 2
fi
if [[ "$fusion_block_staggered" != 0 && "$fusion_block_staggered" != 1 ]]; then
  echo "FUSION_BLOCK_STAGGERED must be 0 or 1" >&2
  exit 2
fi
if [[ ! "$fusion_tree_warmup_tokens" =~ ^[0-9]+$ ]]; then
  echo "FUSION_TREE_WARMUP_TOKENS must be a nonnegative integer" >&2
  exit 2
fi

run_dir="$repo_dir/results/longgen3k_${run_tag}_gpu${gpu_id}"
if [[ -e "$run_dir" ]]; then
  echo "refusing to overwrite existing run directory: $run_dir" >&2
  exit 2
fi
mkdir -p "$run_dir"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LOOPSPEC_FORCE_NATIVE_ROPE=1 LOOPSPEC_DISABLE_JIT_KVCACHE=1
export LOOPSPEC_Q1_BLOCK_STAGGERED="$fusion_block_staggered"
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"

read -r -a modes <<< "$mode_order"
printf 'gpu=%s port=%s run_tag=%s\n' "$gpu_id" "$port" "$run_tag" >"$run_dir/run_info.txt"
printf 'modes=%s\n' "$mode_order" >>"$run_dir/run_info.txt"
printf 'prompt_sets=%s output_tokens=3072 rounds=2 seed=0 ignore_eos=true\n' "$prompt_order" >>"$run_dir/run_info.txt"
printf 'fusion=online16commit depth=%s breadth=4 history_support=3 mean_gate=3 block_min=5 history_span=8 chain=true staggered=%s bonus_prefetch=true bonus_q2_overlap=true bonus_wavefront=true tail_tree_cache=false\n' "$fusion_tree_depth" "$fusion_block_staggered" >>"$run_dir/run_info.txt"
printf 'fusion_tree_warmup_tokens=%s\n' "$fusion_tree_warmup_tokens" >>"$run_dir/run_info.txt"

cd "$repo_dir"
python_bin="$repo_dir/.venv/bin/python"
gsm8k_arrow="$repo_dir/results/gsm8k_full_native_vs_q1tree32d6_gate4_20260926_gpu9/hf_datasets_cache/gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866/gsm8k-test.arrow"
if [[ ! -f "$gsm8k_arrow" ]]; then
  echo "cached GSM8K arrow file is missing: $gsm8k_arrow" >&2
  exit 3
fi

for prompt_set in $prompt_order; do
  suite_dir="$run_dir/$prompt_set"
  mkdir -p "$suite_dir"
  args=(
    --gpu "$gpu_id" --port "$port" --rounds 2 --lengths 3072
    --modes "${modes[@]}"
    --tree-depth "$fusion_tree_depth" --breadth 4 --min-history-support 3
    --tree-warmup-tokens "$fusion_tree_warmup_tokens"
    --min-mean-accepted 3 --block-min-tokens 5
    --history-span 8 --history-chain
    --block-bonus-prefetch --block-bonus-q2-overlap --block-bonus-wavefront
    --prompt-set "$prompt_set" --save-output-ids --output "$suite_dir"
  )
  if [[ "$prompt_set" == "gsm8k20" ]]; then
    args+=(--gsm8k-arrow "$gsm8k_arrow")
  fi
  printf 'starting prompt_set=%s at %s\n' "$prompt_set" "$(date -Is)" | tee -a "$run_dir/run_info.txt"
  "$python_bin" scripts/benchmark_q1_tree_memory.py "${args[@]}" >"$suite_dir/runner.log" 2>&1
  printf 'finished prompt_set=%s at %s\n' "$prompt_set" "$(date -Is)" | tee -a "$run_dir/run_info.txt"
done

printf 'all prompt sets complete at %s\n' "$(date -Is)" | tee -a "$run_dir/run_info.txt"
