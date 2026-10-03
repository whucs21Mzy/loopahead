#!/bin/sh
# Same S/K/tree/automaton; isolate activation timing and target-block work.
set -eu
start_gpu=${1:-6}
start_output=${2:-results/raven_causal_start_gpu6_20261001}
start_rounds=${3:-2}
start_lengths=${4:-"64 256 512"}
start_prompts=${5:-2}
start_port=${LOOPSPEC_RAVEN_CAUSAL_START_PORT:-$((47160 + start_gpu))}
if [ -e "$start_output" ]; then
    printf '%s\n' "Refusing to overwrite existing experiment: $start_output" >&2
    exit 1
fi
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
unset LOOPSPEC_ORDINARY_DECODE_PROFILE LOOPSPEC_Q1_BLOCK_LEDGER_DIR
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
export LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=0
export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS=6
for start_arm in off block always alwaysblock; do
    start_mode=online16
    export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=1
    export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=always
    export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
    case "$start_arm" in
        off)
            export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=0
            export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=block
            ;;
        block)
            start_mode=online16commit
            export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=block
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=1
            ;;
        alwaysblock)
            start_mode=online16commit
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=1
            ;;
    esac
    if [ -n "${LOOPSPEC_RAVEN_CAUSAL_START_LEDGER_ROOT:-}" ]; then
        export LOOPSPEC_Q1_BLOCK_LEDGER_DIR="$LOOPSPEC_RAVEN_CAUSAL_START_LEDGER_ROOT/$start_arm"
    fi
    # Deliberate splitting: benchmark accepts multiple integer lengths.
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$start_gpu" --port "$start_port" --model models/huginn-0125 \
        --server-timeout 1200 --rounds "$start_rounds" --lengths $start_lengths \
        --modes "$start_mode" --first 1 --second 16 --tree-depth 6 \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --min-mean-accepted 2 --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit "$start_prompts" --save-output-ids \
        --output "$start_output/$start_arm"
done
python3 scripts/summarize_ordinary_two_cycle.py "$start_output" \
    --arms off block always alwaysblock \
    --request-modes online16 online16commit online16 online16commit \
    --output "$start_output/comparison.json"
python3 scripts/summarize_raven_causal_start.py "$start_output" \
    --output "$start_output/start_ablation.json" --quiet
