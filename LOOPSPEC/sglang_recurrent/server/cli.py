"""Launch recurrent models through SGLang's standard HTTP server."""

import argparse
import sys
from types import SimpleNamespace

from transformers import PreTrainedConfig

from sglang.srt.entrypoints.http_server import launch_server
from sglang.srt.server_args import ServerArgs

from ..integrations.sglang import (
    init_recurrent_tokenizer_manager,
    install_sglang_config_compatibility,
    use_ouro_tokenizer_special_tokens,
)
from .baseline_scheduler import run_recurrent_scheduler_process
from .loopspec_scheduler import run_loopspec_scheduler_process


def run_recurrent_detokenizer_process(server_args, port_args):
    """Run SGLang's detokenizer with recurrent tokenizer compatibility fixes."""

    from sglang.srt.managers.detokenizer_manager import (
        DetokenizerManager,
        run_detokenizer_process,
    )

    class RecurrentDetokenizerManager(DetokenizerManager):
        def init_tokenizer(self, args):
            super().init_tokenizer(args)
            config_dict, _ = PreTrainedConfig.get_config_dict(
                args.model_path,
                cache_dir=args.download_dir,
                revision=args.revision,
            )
            model_config = SimpleNamespace(model_type=config_dict.get("model_type"))
            use_ouro_tokenizer_special_tokens(model_config, self.tokenizer)

    return run_detokenizer_process(
        server_args,
        port_args,
        detokenizer_manager_class=RecurrentDetokenizerManager,
    )


def _positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parser.set_defaults(
        attention_backend="triton",
        dtype="bfloat16",
        host="0.0.0.0",
        max_running_requests=1,
        mem_fraction_static=0.55,
        port=30000,
        trust_remote_code=True,
    )
    parser.add_argument("--loopspec", action="store_true")
    parser.add_argument(
        "--first",
        type=_positive_int,
        default=1,
        help="K: first proposal depth; must divide the recurrent depth R",
    )
    parser.add_argument(
        "--second",
        type=_positive_int,
        help=(
            "D: optional second proposal depth, read out after D iterations; "
            "must be a multiple of K with K < D < R"
        ),
    )
    parser.add_argument(
        "--echo-ngram",
        type=_positive_int,
        help=(
            "enable ECHO-style q1 bonus-logit retrieval with this n-gram "
            "context length (greedy LoopSpec only)"
        ),
    )
    parser.add_argument(
        "--echo-max-breadth",
        type=_positive_int,
        default=8,
        help="top-k q1 bonus candidates retained per ECHO automaton entry",
    )
    parser.add_argument(
        "--echo-chain-depth", type=_positive_int,
        help="enable one-path ECHO drafts with this maximum lookahead depth",
    )
    parser.add_argument(
        "--echo-q1-block-size", type=_positive_int,
        help="experimental causal q1 block verifier; maximum tokens including the anchored root",
    )
    parser.add_argument(
        "--echo-q1-graph-prefetch", action="store_true",
        help="ECHO q1 lookahead on LoopSpec's existing CUDA graphs and pipeline",
    )
    parser.add_argument(
        "--echo-q1-tree-nodes", type=_positive_int,
        help=(
            "experimental ECHO q1 draft tree (greedy Ouro fused graph or "
            "Raven staged/opt-in parallel role graphs)"
        ),
    )
    parser.add_argument(
        "--echo-q1-tree-adaptive-budget", action="store_true",
        help=(
            "experimental: capture 8/16/... q1 graphs and adapt per-root target work; "
            "mixed-width exact-output parity is not yet established"
        ),
    )
    parser.add_argument(
        "--echo-q1-tree-target-logits", action="store_true",
        help="experimental: reuse final-endpoint top-k to fill distinct q1 tree drafts",
    )
    parser.add_argument(
        "--echo-q1-tree-depth", type=_positive_int, default=3,
        help="maximum accepted q1 tree tokens handed to the LoopSpec pipeline",
    )
    parser.add_argument(
        "--echo-raven-parallel-tree", action="store_true",
        help="experimental: verify Raven q1 candidates in batched per-role TARGET_VERIFY graphs",
    )
    parser.add_argument(
        "--echo-q1-tree-min-mean-accepted", type=float, default=2.0,
        help=(
            "after two observations of the same root token, skip q1 trees "
            "whose mean accepted path length is below this value; 1 disables gating"
        ),
    )
    parser.add_argument(
        "--echo-q1-tree-min-history-support", type=_positive_int, default=1,
        help="minimum verified occurrences of the current n-gram context before q1 tree launch",
    )
    parser.add_argument(
        "--echo-q1-tree-warmup-tokens", type=int, default=0,
        help="keep ordinary LoopSpec q1 for this many generated tokens before launching ECHO trees",
    )
    parser.add_argument(
        "--echo-q1-tree-early-launch", action="store_true",
        help="start the surviving q1 tree immediately after previous-cycle branch selection",
    )
    parser.add_argument(
        "--echo-q1-block-consume", action="store_true",
        help="experimental overlapped q1-path block probe (width follows q1-tree depth); commit is separately opt-in",
    )
    parser.add_argument(
        "--echo-q1-block-commit", action="store_true",
        help="opt in to committing depth-batched TARGET_VERIFY results instead of the ordinary token path",
    )
    parser.add_argument(
        "--echo-q1-block-bonus-prefetch", action="store_true",
        help="speculatively run q1 for a full block's bonus token and retain it on an exact final match",
    )
    parser.add_argument(
        "--echo-q1-block-bonus-q2-overlap", action="store_true",
        help="advance the speculative block-end bonus through q2 while final block verification runs",
    )
    parser.add_argument(
        "--echo-q1-block-bonus-wavefront", action="store_true",
        help="also precompute q1 for the bonus successor to preserve a staggered wavefront",
    )
    parser.add_argument(
        "--echo-q1-block-bonus-tree-cache", action="store_true",
        help="verify two q1 successors in the ECHO tree to cache block-bonus q1 states",
    )
    parser.add_argument(
        "--echo-q1-block-min-tokens", type=_positive_int,
        help="minimum verified q1 path length to launch the overlapped block (default: tree depth - 1)",
    )
    parser.add_argument(
        "--echo-q1-block-min-acceptance-ratio", type=float, default=0.75,
        help="after two outcomes for a block length, suppress blocks below this mean accepted fraction",
    )
    parser.add_argument(
        "--echo-q1-tree-static-memory", action="store_true",
        help="ablation: seed the q1 tree from the prompt but disable online learning",
    )
    parser.add_argument(
        "--echo-q1-tree-history-only", action="store_true",
        help="ablation: learn verified n-grams but do not promote q1 top-k rows",
    )
    parser.add_argument(
        "--echo-q1-tree-committed-logits-only", action="store_true",
        help=(
            "ablation: promote q1 top-k only after final commit; disable "
            "branch-local provisional q1 rows"
        ),
    )
    parser.add_argument(
        "--echo-q2-tree-prefetch", action="store_true",
        help="experimental: batch q2 on q1's selected tree path without new branches",
    )
    parser.add_argument(
        "--echo-chain-branches", type=_positive_int, default=1,
        help="q1 child count including native; experimental batched multi-chain supports 2",
    )
    parser.add_argument(
        "--echo-chain-logit-gap", type=float, default=1.0,
        help="maximum q1 top-1 minus chain-token logit gap (default: 1.0)",
    )
    parser.add_argument(
        "--echo-history-min-support", type=_positive_int, default=1,
        help="minimum verified n-gram successor count before a history override",
    )
    parser.add_argument(
        "--echo-history-min-agreement", type=float, default=0.0,
        help="minimum fraction of verified successors matching a history chain head",
    )
    parser.add_argument(
        "--echo-history-logit-gap", type=float,
        help="override gap for history chain heads (default: --echo-chain-logit-gap)",
    )
    parser.add_argument(
        "--echo-bonus-logit-gap", type=float,
        help="override gap for q1 bonus chain heads (default: --echo-chain-logit-gap)",
    )

    argv = sys.argv[1:]
    if "--config" in argv:
        from sglang.srt.server_args_config_parser import ConfigArgumentMerger

        argv = ConfigArgumentMerger(parser).merge_config_with_args(argv)
    args = parser.parse_args(argv)

    if args.loopspec and args.max_running_requests != 1:
        parser.error("--max-running-requests greater than 1 is baseline-only")
    if args.loopspec and args.stream_interval != 1:
        parser.error("--loopspec currently requires --stream-interval=1")
    if args.loopspec and args.second is not None:
        if args.second <= args.first:
            parser.error("--second must be greater than --first")
        if args.second % args.first:
            parser.error("--second must be a multiple of --first")
    if args.echo_ngram is not None and not args.loopspec:
        parser.error("--echo-ngram requires --loopspec")
    if args.echo_chain_depth is not None and args.echo_ngram is None:
        parser.error("--echo-chain-depth requires --echo-ngram")
    if args.echo_q1_block_size is not None:
        if not args.loopspec or args.echo_ngram is None:
            parser.error("--echo-q1-block-size requires --loopspec and --echo-ngram")
        if args.echo_chain_depth is not None or args.echo_chain_branches != 1:
            parser.error("q1 block mode cannot be combined with the per-token ECHO chain")
        if args.echo_q1_block_size < 2:
            parser.error("--echo-q1-block-size must be at least 2")
    if args.echo_q1_graph_prefetch:
        if not args.loopspec or args.echo_ngram is None:
            parser.error("--echo-q1-graph-prefetch requires --loopspec and --echo-ngram")
        if args.echo_q1_block_size is not None or args.echo_chain_depth is not None:
            parser.error("graph prefetch cannot be combined with eager block or chain replacement")
        if args.echo_chain_branches != 1:
            parser.error("graph prefetch uses one ECHO q1 chain")
    if args.echo_q1_tree_nodes is not None:
        if not args.loopspec or args.echo_ngram is None:
            parser.error("q1 tree requires --loopspec and --echo-ngram")
        if args.echo_ngram < 2:
            parser.error("q1 tree requires --echo-ngram at least 2")
        if args.echo_q1_tree_nodes < 2 or args.echo_q1_tree_depth < 1:
            parser.error("q1 tree requires at least two nodes and positive depth")
        if args.echo_q1_tree_min_mean_accepted < 1:
            parser.error("--echo-q1-tree-min-mean-accepted must be at least 1")
        if args.echo_q1_tree_warmup_tokens < 0:
            parser.error("--echo-q1-tree-warmup-tokens must be nonnegative")
        if (args.echo_q1_block_size is not None or args.echo_q1_graph_prefetch
                or args.echo_chain_depth is not None or args.echo_chain_branches != 1):
            parser.error("q1 tree cannot be combined with other ECHO draft modes")
    elif args.echo_q1_tree_adaptive_budget:
        parser.error("--echo-q1-tree-adaptive-budget requires --echo-q1-tree-nodes")
    elif args.echo_q1_tree_warmup_tokens:
        parser.error("--echo-q1-tree-warmup-tokens requires --echo-q1-tree-nodes")
    if args.echo_q1_tree_nodes is None and args.echo_q1_tree_min_history_support != 1:
        parser.error("--echo-q1-tree-min-history-support requires --echo-q1-tree-nodes")
    if args.echo_q1_tree_target_logits and args.echo_q1_tree_nodes is None:
        parser.error("--echo-q1-tree-target-logits requires --echo-q1-tree-nodes")
    if args.echo_q1_tree_adaptive_budget and args.echo_q1_tree_nodes < 16:
        parser.error("adaptive q1 tree budget requires --echo-q1-tree-nodes >= 16")
    if (
        args.echo_q1_tree_static_memory
        or args.echo_q1_tree_history_only
        or args.echo_q1_tree_committed_logits_only
    ) and args.echo_q1_tree_nodes is None:
        parser.error("q1 tree memory ablations require --echo-q1-tree-nodes")
    if args.echo_q1_tree_early_launch and args.echo_q1_tree_nodes is None:
        parser.error("--echo-q1-tree-early-launch requires --echo-q1-tree-nodes")
    if args.echo_raven_parallel_tree and args.echo_q1_tree_nodes is None:
        parser.error("--echo-raven-parallel-tree requires --echo-q1-tree-nodes")
    if args.echo_q1_block_consume and (
        args.echo_q1_tree_nodes is None
        or args.echo_q2_tree_prefetch or args.echo_q1_tree_depth < 2
    ):
        parser.error("--echo-q1-block-consume requires a q1 tree of depth >=2 and no q2 tree prefetch")
    if args.echo_q1_block_min_tokens is not None:
        if not args.echo_q1_block_consume:
            parser.error("--echo-q1-block-min-tokens requires --echo-q1-block-consume")
        if not 2 <= args.echo_q1_block_min_tokens <= args.echo_q1_tree_depth:
            parser.error("--echo-q1-block-min-tokens must be between 2 and q1 tree depth")
    if not 0 <= args.echo_q1_block_min_acceptance_ratio <= 1:
        parser.error("--echo-q1-block-min-acceptance-ratio must be between 0 and 1")
    if args.echo_q1_block_commit and not args.echo_q1_block_consume:
        parser.error("--echo-q1-block-commit requires --echo-q1-block-consume")
    if args.echo_q1_block_bonus_prefetch and not args.echo_q1_block_commit:
        parser.error("--echo-q1-block-bonus-prefetch requires --echo-q1-block-commit")
    if args.echo_q1_block_bonus_q2_overlap and not args.echo_q1_block_bonus_prefetch:
        parser.error("--echo-q1-block-bonus-q2-overlap requires --echo-q1-block-bonus-prefetch")
    if (
        args.echo_q1_block_bonus_wavefront
        and not args.echo_q1_block_bonus_q2_overlap
        and not args.echo_q1_block_bonus_tree_cache
    ):
        parser.error(
            "--echo-q1-block-bonus-wavefront requires q2 overlap, or the "
            "tree-cache path used by Raven"
        )
    if args.echo_q1_block_bonus_tree_cache and not args.echo_q1_block_bonus_wavefront:
        parser.error("--echo-q1-block-bonus-tree-cache requires --echo-q1-block-bonus-wavefront")
    if sum((
        args.echo_q1_tree_static_memory,
        args.echo_q1_tree_history_only,
        args.echo_q1_tree_committed_logits_only,
    )) > 1:
        parser.error("q1 tree memory ablations are mutually exclusive")
    if args.echo_q2_tree_prefetch and (
        args.echo_q1_tree_nodes is None or args.second != 2
    ):
        parser.error("--echo-q2-tree-prefetch requires a q1 tree and --second 2")
    if args.echo_chain_branches not in (1, 2):
        parser.error("--echo-chain-branches currently supports only 1 or 2")
    if args.echo_chain_branches > 1 and args.echo_chain_depth is None:
        parser.error("--echo-chain-branches 2 requires --echo-chain-depth")
    if args.echo_chain_logit_gap < 0:
        parser.error("--echo-chain-logit-gap must be nonnegative")
    if not 0 <= args.echo_history_min_agreement <= 1:
        parser.error("--echo-history-min-agreement must be in [0, 1]")
    if (args.echo_history_logit_gap is not None and args.echo_history_logit_gap < 0) or (
        args.echo_bonus_logit_gap is not None and args.echo_bonus_logit_gap < 0
    ):
        parser.error("source-specific ECHO logit gaps must be nonnegative")
    if args.loopspec and any(
        size != 1
        for size in (
            args.tp_size,
            args.pp_size,
            args.dp_size,
            args.ep_size,
            args.attn_cp_size,
            args.moe_dp_size,
        )
    ):
        parser.error("--loopspec requires all parallel sizes to equal 1")
    loopspec_attention_backends = {
        args.prefill_attention_backend or args.attention_backend,
        args.decode_attention_backend or args.attention_backend,
    }
    if args.loopspec and loopspec_attention_backends != {"triton"}:
        parser.error("--loopspec currently requires the Triton attention backend")
    if args.loopspec and args.disaggregation_mode != "null":
        parser.error("--loopspec does not support PD disaggregation")
    if args.loopspec and args.enable_pdmux:
        parser.error("--loopspec does not support PDMux")
    if args.loopspec and args.skip_tokenizer_init:
        parser.error("--loopspec requires SGLang's tokenizer manager")
    if (
        args.speculative_algorithm is not None
        or args.speculative_draft_model_path is not None
    ):
        parser.error("this server does not support SGLang speculative decoding")

    config_dict, _ = PreTrainedConfig.get_config_dict(
        args.model_path,
        cache_dir=args.download_dir,
        revision=args.revision,
    )
    model_type = config_dict.get("model_type")

    if model_type not in {"huginn_raven", "ouro"}:
        parser.error(
            f"this server serves recurrent models only, got {model_type}"
        )
    if (
        args.echo_q1_tree_nodes is not None
        and model_type == "ouro"
        and args.first != 1
    ):
        parser.error("the fused Ouro q1-tree graph currently requires --first 1")
    if model_type == "huginn_raven" and args.echo_q1_tree_nodes is not None:
        if args.echo_q2_tree_prefetch:
            parser.error(
                "Raven q1-tree mode does not yet support q2-tree prefetch"
            )
        if args.echo_q1_block_consume and not args.echo_raven_parallel_tree:
            parser.error("Raven q1 block consume requires --echo-raven-parallel-tree")
        raven_bonus_cache_mode = bool(
            args.echo_q1_block_bonus_prefetch
            and args.echo_q1_block_bonus_wavefront
            and args.echo_q1_block_bonus_tree_cache
            and not args.echo_q1_block_bonus_q2_overlap
        )
        if args.echo_q1_block_consume and (
            args.echo_q1_block_bonus_prefetch
            or args.echo_q1_block_bonus_q2_overlap
            or args.echo_q1_block_bonus_wavefront
            or args.echo_q1_block_bonus_tree_cache
        ) and not raven_bonus_cache_mode:
            parser.error(
                "Raven q1 block bonus wavefront requires cached q1 nodes: "
                "--echo-q1-block-bonus-prefetch --echo-q1-block-bonus-wavefront "
                "--echo-q1-block-bonus-tree-cache (without q2 overlap)"
            )
    if model_type == "ouro" and args.echo_q1_block_consume and args.second != 2:
        parser.error("Ouro q1 block consume requires --second 2")
    if args.echo_raven_parallel_tree and model_type != "huginn_raven":
        parser.error("--echo-raven-parallel-tree requires a Raven model")
    if model_type == "huginn_raven" and args.skip_tokenizer_init:
        parser.error("Raven requires SGLang's tokenizer manager")
    if args.pp_size != 1:
        parser.error("recurrent models currently require --pp-size=1")
    if args.model_impl not in ("auto", "sglang"):
        parser.error("recurrent models require SGLang's model implementation")

    if args.loopspec:
        architecture = "RecurrentServingModel"
        args.disable_overlap_schedule = True
        args.page_size = 1
        scheduler_target = run_loopspec_scheduler_process
    else:
        architecture = "LoopedRecurrentServingModel"
        if model_type == "huginn_raven":
            # Model-owned recurrent state is not represented by a radix-cache
            # key. CUDA-graph selection remains owned by SGLang.
            args.disable_radix_cache = True
            args.chunked_prefill_size = -1
        scheduler_target = run_recurrent_scheduler_process

    args.model_config_parser = install_sglang_config_compatibility(architecture)

    server_args = ServerArgs.from_cli_args(args)
    if args.loopspec:
        server_args.recurrent_step_size = args.first
        # The schedule takes the q2 cycle multiplier X; --second is the
        # absolute depth D = K * X.
        server_args.recurrent_second_step = (
            args.second // args.first if args.second is not None else None
        )
        # ServerArgs does not own project-specific parser fields; preserve them
        # explicitly for the LoopSpec child process.
        server_args.echo_ngram = args.echo_ngram
        server_args.echo_max_breadth = args.echo_max_breadth
        server_args.echo_chain_depth = args.echo_chain_depth or 0
        server_args.echo_q1_block_size = args.echo_q1_block_size or 0
        server_args.echo_q1_graph_prefetch = args.echo_q1_graph_prefetch
        server_args.echo_q1_tree_nodes = args.echo_q1_tree_nodes or 0
        server_args.echo_q1_tree_adaptive_budget = args.echo_q1_tree_adaptive_budget
        server_args.echo_q1_tree_target_logits = args.echo_q1_tree_target_logits
        server_args.echo_q1_tree_depth = args.echo_q1_tree_depth
        server_args.echo_raven_parallel_tree = args.echo_raven_parallel_tree
        server_args.echo_q1_tree_min_mean_accepted = args.echo_q1_tree_min_mean_accepted
        server_args.echo_q1_tree_min_history_support = args.echo_q1_tree_min_history_support
        server_args.echo_q1_tree_warmup_tokens = args.echo_q1_tree_warmup_tokens
        server_args.echo_q1_tree_early_launch = args.echo_q1_tree_early_launch
        server_args.echo_q1_block_consume = args.echo_q1_block_consume
        server_args.echo_q1_block_commit = args.echo_q1_block_commit
        server_args.echo_q1_block_bonus_prefetch = args.echo_q1_block_bonus_prefetch
        server_args.echo_q1_block_bonus_q2_overlap = args.echo_q1_block_bonus_q2_overlap
        server_args.echo_q1_block_bonus_wavefront = args.echo_q1_block_bonus_wavefront
        server_args.echo_q1_block_bonus_tree_cache = args.echo_q1_block_bonus_tree_cache
        server_args.echo_q1_block_min_tokens = args.echo_q1_block_min_tokens
        server_args.echo_q1_block_min_acceptance_ratio = args.echo_q1_block_min_acceptance_ratio
        server_args.echo_q1_tree_static_memory = args.echo_q1_tree_static_memory
        server_args.echo_q1_tree_history_only = args.echo_q1_tree_history_only
        server_args.echo_q1_tree_committed_logits_only = (
            args.echo_q1_tree_committed_logits_only
        )
        server_args.echo_q2_tree_prefetch = args.echo_q2_tree_prefetch
        server_args.echo_chain_branches = args.echo_chain_branches
        server_args.echo_chain_logit_gap = args.echo_chain_logit_gap
        server_args.echo_history_min_support = args.echo_history_min_support
        server_args.echo_history_min_agreement = args.echo_history_min_agreement
        server_args.echo_history_logit_gap = args.echo_history_logit_gap
        server_args.echo_bonus_logit_gap = args.echo_bonus_logit_gap

    launch_server(
        server_args,
        init_tokenizer_manager_func=init_recurrent_tokenizer_manager,
        run_scheduler_process_func=scheduler_target,
        run_detokenizer_process_func=run_recurrent_detokenizer_process,
    )
