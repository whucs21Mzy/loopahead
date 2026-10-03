#!/bin/sh
# Matched Raven rolling/critical-root mechanism ablation; fixed model/tree/K quotas.
set -eu
rolling_gpu=${1:-6}
rolling_output=${2:-results/raven_rolling_targets64_256_gpu6_20261001}
rolling_rounds=${3:-2}
rolling_arms=${4:-"off on"}
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export FLASHINFER_WORKSPACE_BASE=/tmp/echo-loopspec-flashinfer
export LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS=1
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_K=1
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_SPLIT=1
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_Q2=1
export LOOPSPEC_RAVEN_PRIVATE_FUSED_K=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES=6
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_FILL_Q1=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_DECODE=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_NO_COPY=1
export LOOPSPEC_RAVEN_BLOCK_CORE_GROUP=1
export LOOPSPEC_RAVEN_PRIVATE_BLOCK_WINDOW=1
export LOOPSPEC_RAVEN_PRIVATE_BLOCK_WINDOW_EXTRA_K=1
export LOOPSPEC_RAVEN_PRIVATE_ROLE_WINDOW=1
export LOOPSPEC_RAVEN_PRIVATE_Q2_LATE_READ=0
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_TIMING=0
export LOOPSPEC_RAVEN_REUSE_STAGE0_CACHE=1
export LOOPSPEC_RAVEN_BLOCK_BULK_KV=1
export LOOPSPEC_RAVEN_Q1_BLOCK_LATE_TAKEOVER=1
export LOOPSPEC_RAVEN_BLOCK_MAX_TOKENS=5
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_ADVANCE=1
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE=1
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES=2
# Force blocks in both arms to isolate the mechanism, not a deployment preset.
export LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=0
for rolling_arm in $rolling_arms; do
    export LOOPSPEC_RAVEN_PRIVATE_ROLLING_TARGETS=1
    export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY=all
    export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD=0
    export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW=off
    export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_HEAD_GOAL=0
    export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CHAIN_GOAL=0
    case "$rolling_arm" in
        off) export LOOPSPEC_RAVEN_PRIVATE_ROLLING_TARGETS=0 ;;
        on) ;;
        windowoff|windowbridge|windowcached)
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW="${rolling_arm#window}"
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CAPTURE_TOKENS=8
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_MAX_TOKENS=8 ;;
        windowbridgegoal|windowcachedgoal)
            rolling_window="${rolling_arm#window}"
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW="${rolling_window%goal}"
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_HEAD_GOAL=1
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CAPTURE_TOKENS=8
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_MAX_TOKENS=8 ;;
        windowbridgechain|windowcachedchain)
            rolling_window="${rolling_arm#window}"
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW="${rolling_window%chain}"
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_HEAD_GOAL=1
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CHAIN_GOAL=1
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CAPTURE_TOKENS=8
            export LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_MAX_TOKENS=8 ;;
        corridor0|corridor2|corridor4)
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY=corridor
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD="${rolling_arm#corridor}" ;;
        deadline0|deadline2|deadline4)
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY=deadline
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD="${rolling_arm#deadline}" ;;
        horizon0|horizon2|horizon4)
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY=horizon
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD="${rolling_arm#horizon}" ;;
        wave0|wave2|wave4)
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY=wave
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD="${rolling_arm#wave}" ;;
        budget0|budget2|budget4)
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY=budget
            export LOOPSPEC_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD="${rolling_arm#budget}" ;;
        *) echo "unknown experiment arm: $rolling_arm" >&2; exit 2 ;;
    esac
    export LOOPSPEC_Q1_BLOCK_LEDGER_DIR="$rolling_output/$rolling_arm/ledger"
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$rolling_gpu" --port 46930 --model models/huginn-0125 \
        --server-timeout 900 --rounds "$rolling_rounds" --lengths 64 256 \
        --modes online16commit --first 2 --second 8 \
        --tree-depth 6 --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --block-min-tokens 5 --history-span 8 --history-chain \
        --block-bonus-prefetch --block-bonus-wavefront --block-bonus-tree-cache \
        --prompt-set mixed --prompt-limit 2 --save-output-ids \
        --output "$rolling_output/$rolling_arm"
done
