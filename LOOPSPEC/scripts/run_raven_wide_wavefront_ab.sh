#!/bin/sh
set -eu
wide_gpu=${1:-6}
wide_output=${2:-results/raven_wide_wavefront_q2_64_256_gpu6_20261001}
wide_rounds=${3:-2}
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
for wide_arm in off on; do
    wide_first=2
    wide_second=8
    if [ "$wide_arm" = on ]; then
        wide_first=1
        wide_second=16
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$wide_gpu" --port 46936 --model models/huginn-0125 \
        --server-timeout 900 --rounds "$wide_rounds" --lengths 64 256 \
        --modes online16 --first "$wide_first" --second "$wide_second" --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit 2 --save-output-ids \
        --output "$wide_output/$wide_arm"
done
