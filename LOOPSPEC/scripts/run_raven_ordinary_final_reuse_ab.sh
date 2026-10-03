#!/bin/sh
# Audit existing ordinary final opportunities; no block/private verification.
set -eu
ordinary_gpu=${1:-6}
ordinary_output=${2:-results/raven_ordinary_final_reuse64_256_gpu6_20261001}
ordinary_rounds=${3:-2}
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export FLASHINFER_WORKSPACE_BASE=/tmp/echo-loopspec-flashinfer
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
for ordinary_arm in off on; do
    export LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT=0
    unset LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_DIR
    if [ "$ordinary_arm" = on ]; then
        export LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT=1
        export LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_DIR="$ordinary_output/$ordinary_arm/final_ledger"
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$ordinary_gpu" --port 46931 --model models/huginn-0125 \
        --server-timeout 900 --rounds "$ordinary_rounds" --lengths 64 256 \
        --modes online16 --first 2 --second 8 --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit 2 --save-output-ids \
        --output "$ordinary_output/$ordinary_arm"
done
