#!/bin/sh
# Keep all 32 target loops and the q1 tree. Isolate q2, then ordinary K.
set -eu
schedule_gpu=${1:-6}
schedule_output=${2:-results/raven_ordinary_schedule64_256_gpu6_20261001}
schedule_rounds=${3:-2}
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export FLASHINFER_WORKSPACE_BASE=/tmp/echo-loopspec-flashinfer
export LOOPSPEC_RAVEN_ORDINARY_CORE_K=0
export LOOPSPEC_RAVEN_ORDINARY_K_PROBE=0
export LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE=0
export LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT=0
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES=0
export LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS=0
export LOOPSPEC_RAVEN_BLOCK_CORE_GROUP=0
export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW=off
unset LOOPSPEC_ORDINARY_DECODE_PROFILE
for schedule_arm in off q1only2 q1only1; do
    schedule_first=2
    if [ "$schedule_arm" = q1only1 ]; then
        schedule_first=1
    fi
    set -- --gpu "$schedule_gpu" --port 46935 --model models/huginn-0125 \
        --server-timeout 900 --rounds "$schedule_rounds" --lengths 64 256 \
        --modes online16 --first "$schedule_first" --second 8 --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit 2 --save-output-ids \
        --output "$schedule_output/$schedule_arm"
    if [ "$schedule_arm" != off ]; then
        set -- "$@" --q1-only
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py "$@"
done
