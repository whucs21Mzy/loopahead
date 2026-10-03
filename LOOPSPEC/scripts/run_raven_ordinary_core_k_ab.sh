#!/bin/sh
# No block/private execution. Isolate graph grouping, then bank carry.
set -eu
core_gpu=${1:-6}
core_output=${2:-results/raven_ordinary_core_k64_256_gpu6_20261001}
core_rounds=${3:-2}
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export FLASHINFER_WORKSPACE_BASE=/tmp/echo-loopspec-flashinfer
export LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE=0
export LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT=0
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES=0
export LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS=0
export LOOPSPEC_RAVEN_BLOCK_CORE_GROUP=0
export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW=off
export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CAPTURE_TOKENS=0
for core_arm in off grouped carry; do
    export LOOPSPEC_RAVEN_ORDINARY_CORE_K=0
    export LOOPSPEC_RAVEN_ORDINARY_K_CARRY=0
    if [ "$core_arm" != off ]; then
        export LOOPSPEC_RAVEN_ORDINARY_CORE_K=1
    fi
    if [ "$core_arm" = carry ]; then
        export LOOPSPEC_RAVEN_ORDINARY_K_CARRY=1
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$core_gpu" --port 46933 --model models/huginn-0125 \
        --server-timeout 900 --rounds "$core_rounds" --lengths 64 256 \
        --modes online16 --first 2 --second 8 --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit 2 --save-output-ids \
        --output "$core_output/$core_arm"
done
