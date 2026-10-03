#!/bin/sh
set -eu
policy_gpu=${1:-6}
policy_output=${2:-results/raven_causal_block_policy_gpu6_20261001}
policy_rounds=${3:-2}
policy_lengths=${4:-"256 512"}
policy_prompts=${5:-2}
policy_arms=${LOOPSPEC_RAVEN_CAUSAL_BLOCK_ARMS:-"off allowed frontier"}
policy_port=${LOOPSPEC_RAVEN_CAUSAL_BLOCK_PORT:-$((47340 + policy_gpu))}
if [ -e "$policy_output" ]; then
    printf '%s\n' "Refusing to overwrite existing experiment: $policy_output" >&2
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
export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=1
export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=always
export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS=6
export LOOPSPEC_ORDINARY_WAIT_AUDIT=1
policy_modes=""
for policy_arm in $policy_arms; do
    export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=0
    export LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES=0
    export LOOPSPEC_RAVEN_ORDINARY_COALESCED_MIN_ROWS=16
    export LOOPSPEC_RAVEN_ORDINARY_PATCH_FUSED=0
    export LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=final
    export LOOPSPEC_RAVEN_ORDINARY_PATCH_ROWS=6
    export LOOPSPEC_RAVEN_ORDINARY_PATCH_WINDOW=6
    export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS=6
    export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS=0
    export LOOPSPEC_Q1_TREE_REBALANCE16=0
    export LOOPSPEC_Q1_TREE_SPINE_RESERVE=4
    policy_tree_depth=6
    export LOOPSPEC_RAVEN_BLOCK_TERMINAL_OUTPUT_ONLY=0
    export LOOPSPEC_RAVEN_CAUSAL_BLOCK_POLICY=legacy
    export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=1
    policy_mode=online16commit
    case "$policy_arm" in
        off)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            ;;
        pack2|pack4|pack2min32|pack4min32)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            case "$policy_arm" in
                pack2*) export LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES=2 ;;
                pack4*) export LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES=4 ;;
            esac
            case "$policy_arm" in
                *min32) export LOOPSPEC_RAVEN_ORDINARY_COALESCED_MIN_ROWS=32 ;;
            esac
            ;;
        long6|longfull|spine6|spinefull|spinewide)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            policy_tree_depth=14
            case "$policy_arm" in
                *full|spinewide) export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS=full ;;
            esac
            if [ "$policy_arm" = spinewide ]; then
                export LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS=336
            fi
            case "$policy_arm" in
                spine*) export LOOPSPEC_Q1_TREE_REBALANCE16=1
                        export LOOPSPEC_Q1_TREE_SPINE_RESERVE=2 ;;
            esac
            ;;
        patch1|patch2|patch4)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#patch}
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=bounded
            ;;
        join1|join2|join4)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#join}
            ;;
        front1|front2|front4)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#front}
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=frontier
            ;;
        wide1|wide2)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#wide}
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=wide
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_ROWS=48
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_WINDOW=32
            ;;
        critical2|critical4|fused2|fused4|window2|window4|wfused2|wfused4)
            policy_mode=online16
            export LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=0
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=critical
            export LOOPSPEC_RAVEN_ORDINARY_PATCH_WINDOW=32
            case "$policy_arm" in
                critical*) export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#critical} ;;
                fused*) export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#fused}
                        export LOOPSPEC_RAVEN_ORDINARY_PATCH_FUSED=1 ;;
                window*) export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#window}
                         export LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=window ;;
                wfused*) export LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=${policy_arm#wfused}
                         export LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=window
                         export LOOPSPEC_RAVEN_ORDINARY_PATCH_FUSED=1 ;;
            esac
            ;;
        allowed) ;;
        frontier) export LOOPSPEC_RAVEN_CAUSAL_BLOCK_POLICY=frontier ;;
        terminal)
            export LOOPSPEC_RAVEN_CAUSAL_BLOCK_POLICY=frontier
            export LOOPSPEC_RAVEN_BLOCK_TERMINAL_OUTPUT_ONLY=1
            ;;
        *) printf '%s\n' "Unknown arm: $policy_arm" >&2; exit 1 ;;
    esac
    policy_modes="$policy_modes $policy_mode"
    if [ -n "${LOOPSPEC_RAVEN_CAUSAL_BLOCK_LEDGER_ROOT:-}" ]; then
        export LOOPSPEC_Q1_BLOCK_LEDGER_DIR="$LOOPSPEC_RAVEN_CAUSAL_BLOCK_LEDGER_ROOT/$policy_arm"
    fi
    if [ -n "${LOOPSPEC_ORDINARY_WAIT_LEDGER_ROOT:-}" ]; then
        export LOOPSPEC_ORDINARY_WAIT_LEDGER_DIR="$LOOPSPEC_ORDINARY_WAIT_LEDGER_ROOT/$policy_arm"
    fi
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
        --gpu "$policy_gpu" --port "$policy_port" --model models/huginn-0125 \
        --server-timeout 1200 --rounds "$policy_rounds" --lengths $policy_lengths \
        --modes "$policy_mode" --first 1 --second 16 --tree-depth "$policy_tree_depth" \
        --raven-parallel-tree --breadth 4 --min-history-support 1 \
        --min-mean-accepted 2 --block-min-tokens 5 --history-span 8 --history-chain \
        --prompt-set mixed --prompt-limit "$policy_prompts" --save-output-ids \
        --output "$policy_output/$policy_arm"
done
policy_reference=${LOOPSPEC_RAVEN_CAUSAL_BLOCK_REFERENCE:-off}
case " $policy_arms " in
    *" $policy_reference "*)
        python3 scripts/summarize_ordinary_two_cycle.py "$policy_output" \
            --arms $policy_arms --request-modes $policy_modes \
            --reference-arm "$policy_reference" \
            --output "$policy_output/comparison.json"
        ;;
esac
