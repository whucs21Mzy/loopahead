#!/bin/sh
# Same GPU, same prompts/budget/full S32. off=K2 legacy block scheduling;
# legacywide=K1 old cache capacity/probes; tree=K1 no block; on=K1 repaired.
# This is admission repair, not a claim that negative-yield blocks speed up.
set -eu
full_gpu=${1:-6}
full_output=${2:-results/raven_full_pipeline_cost_gpu6_20261001}
full_rounds=${3:-1}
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
export LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=1
unset LOOPSPEC_ORDINARY_DECODE_PROFILE LOOPSPEC_Q1_BLOCK_LEDGER_DIR
for full_arm in off legacywide tree on; do
    full_first=1
    full_second=16
    full_mode=online16commit
    export LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY=0
    export LOOPSPEC_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL=8
    if [ "$full_arm" = off ]; then
        full_first=2
        full_second=8
    elif [ "$full_arm" = tree ]; then
        full_mode=online16
    elif [ "$full_arm" = on ]; then
        export LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY=1
        export LOOPSPEC_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL=0
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$full_gpu" --port 46937 --model models/huginn-0125 \
        --server-timeout 900 --rounds "$full_rounds" --lengths 64 256 \
        --modes "$full_mode" --first "$full_first" --second "$full_second" --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit 2 --save-output-ids \
        --output "$full_output/$full_arm"
done
python3 scripts/summarize_ordinary_two_cycle.py "$full_output" \
    --arms off legacywide tree on \
    --request-modes online16commit online16commit online16 online16commit \
    --output "$full_output/comparison.json"
