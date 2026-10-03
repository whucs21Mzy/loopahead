#!/bin/sh
set -eu
causal_gpu=${1:-6}
causal_output=${2:-results/raven_ordinary_causal_gpu6_20261001}
causal_rounds=${3:-1}
causal_length=${4:-256}
causal_prompts=${5:-1}
causal_port=${LOOPSPEC_RAVEN_ORDINARY_CAUSAL_PORT:-$((46948 + causal_gpu))}
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export FLASHINFER_WORKSPACE_BASE=/tmp/echo-loopspec-flashinfer
export LOOPSPEC_RAVEN_ORDINARY_CORE_K=0
export LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE=0
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES=0
export LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS=0
export LOOPSPEC_RAVEN_BLOCK_CORE_GROUP=0
export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW=off
export LOOPSPEC_RAVEN_Q1_FUSE_ROOT_FINAL=0
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_OVERLAP=0
export LOOPSPEC_RAVEN_Q1_BLOCK_LATE_TAKEOVER=0
export LOOPSPEC_RAVEN_BLOCK_DENSE_STATE=1
export LOOPSPEC_RAVEN_BLOCK_BULK_KV=1
export LOOPSPEC_RAVEN_BLOCK_MAX_TOKENS=5
export LOOPSPEC_RAVEN_BLOCK_MERGED_TAIL_MAX=2
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES=2
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_ADVANCE=1
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE=1
export LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY=1
export LOOPSPEC_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL=0
export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=block
export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS=6
unset LOOPSPEC_ORDINARY_DECODE_PROFILE LOOPSPEC_Q1_BLOCK_LEDGER_DIR
for causal_arm in off on tree; do
    causal_mode=online16commit
    export LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=0
    export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=1
    export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=0
    if [ "$causal_arm" = on ]; then
        export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=1
    elif [ "$causal_arm" = tree ]; then
        causal_mode=online16
    fi
    if [ -n "${LOOPSPEC_RAVEN_ORDINARY_CAUSAL_LEDGER_ROOT:-}" ]; then
        export LOOPSPEC_Q1_BLOCK_LEDGER_DIR="$LOOPSPEC_RAVEN_ORDINARY_CAUSAL_LEDGER_ROOT/$causal_arm"
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$causal_gpu" --port "$causal_port" --model models/huginn-0125 \
        --server-timeout 900 --rounds "$causal_rounds" --lengths "$causal_length" \
        --modes "$causal_mode" --first 1 --second 16 --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit "$causal_prompts" --save-output-ids \
        --output "$causal_output/$causal_arm"
done
python3 scripts/summarize_ordinary_two_cycle.py "$causal_output" \
    --arms off on tree --request-modes online16commit online16commit online16 \
    --output "$causal_output/comparison.json"
