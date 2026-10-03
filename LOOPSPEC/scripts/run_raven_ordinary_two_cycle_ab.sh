#!/bin/sh
# Native ordinary graphs only; compare one versus two queued feedback cycles.
set -eu
window_gpu=${1:-6}
window_output=${2:-results/raven_ordinary_two_cycle64_256_gpu6_20261001}
window_rounds=${3:-2}
window_prompt_set=${4:-mixed}
window_prompt_limit=${5:-2}
window_gsm8k_arrow=${6:-results/gsm8k_full_native_vs_q1tree32d6_gate4_20260926_gpu9/hf_datasets_cache/gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866/gsm8k-test.arrow}
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export FLASHINFER_WORKSPACE_BASE=/tmp/echo-loopspec-flashinfer
export LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT=0
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES=0
export LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS=0
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_K=0
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_SPLIT=0
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_Q2=0
export LOOPSPEC_RAVEN_PRIVATE_FUSED_K=0
export LOOPSPEC_RAVEN_PRIVATE_BLOCK_WINDOW=0
export LOOPSPEC_RAVEN_PRIVATE_BLOCK_WINDOW_EXTRA_K=0
export LOOPSPEC_RAVEN_PRIVATE_ROLE_WINDOW=0
export LOOPSPEC_RAVEN_PRIVATE_ROLLING_TARGETS=0
export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY=all
export LOOPSPEC_RAVEN_BLOCK_CORE_GROUP=0
export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW=off
export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CAPTURE_TOKENS=0
for window_arm in off on; do
    export LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE=0
    if [ "$window_arm" = on ]; then
        export LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE=1
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$window_gpu" --port 46932 --model models/huginn-0125 \
        --server-timeout 900 --rounds "$window_rounds" --lengths 64 256 \
        --modes online16 --first 2 --second 8 --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set "$window_prompt_set" --prompt-limit "$window_prompt_limit" \
        --gsm8k-arrow "$window_gsm8k_arrow" --save-output-ids \
        --output "$window_output/$window_arm"
done
