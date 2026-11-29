"""Load the model/tokenizer and prepare role-specific LoopAhead CUDA graphs.

Called inside the scheduler subprocess after model registration and backend
setup. This module builds execution resources; scheduler owns the IPC
loop, request handling, and tokenizer special-token alignment afterward.
"""

import copy
import json
import os
from functools import partial
from types import MethodType
from typing import Any

from transformers import PreTrainedConfig, PreTrainedTokenizerBase

from sglang import bench_one_batch as one_batch
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner import (
    decode_cuda_graph_runner as decode_graph_module,
)
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.utils import set_random_seed
from sglang.srt.utils.hf_transformers import get_config

from ..modeling.contracts import recurrence_count
from ..engine.cuda_graph import RecurrentCudaGraphRunner
from ..engine.pipeline import PipelineSchedule
from ..engine.sampling.sampler import CategoricalSampler
from ..engine.request_mapping import tree_mapping_reservation


def _native_rope_dispatch(instance: RotaryEmbedding):
    """Avoid SGLang's runtime-compiled CUDA RoPE kernel on legacy toolchains.

    SGLang 0.5.14's fused CUDA RoPE JIT emits ``-std=c++20``.  Some serving
    hosts (including the CUDA 11.5 host used for the reproduction scripts)
    cannot compile that flag even though their NVIDIA driver can run the
    installed PyTorch CUDA runtime.  Selecting the existing native PyTorch
    implementation at model construction time preserves RoPE semantics and
    lets the model run without modifying the host CUDA installation.

    This is deliberately opt-in: the fused kernel remains the default on
    modern toolchains.  Existing instances retain their bound dispatch method
    after the temporary class patch is restored.
    """
    return instance.forward_native


def _native_silu_dispatch(instance: SiluAndMul):
    """Select the existing PyTorch SiLU-Gated MLP implementation."""
    return instance.forward_native


def _graph_configuration(
    stages: int,
    step_size: int,
    second_step: int | None,
    branch_width: int = 1,
) -> tuple[PipelineSchedule, dict[str, list[int]], list[int], int]:
    """Return (schedule, role graph sizes, union graph sizes, request capacity).

    stages is the fixed recurrence count S, not the physical layer count.
    step_size is K; second_step is the optional q2 multiplier X (depth K*X).
    PipelineSchedule validates these values and bounds live pipeline rows.
    Graph sizes count internal rows, not independent user requests.
    """
    from ..engine.ordinary_causal import ordinary_causal_enabled, ordinary_causal_option
    wide = ordinary_causal_enabled()
    default_capacity = '0'
    if os.environ.get('LOOPAHEAD_OURO_ORDINARY_CAUSAL_WIDE', '0') == '1':
        birth_bound = sum(PipelineSchedule(stages, step_size, second_step, branch_width).row_birth_sizes)
        default_capacity = str(max(64, birth_bound))
    capacity = int(ordinary_causal_option('ROWS', default_capacity))
    if capacity < 0 or (capacity and not wide):
        raise ValueError('ordinary causal row capacity requires causal-wide mode')
    schedule = PipelineSchedule(stages, step_size, second_step, branch_width, capacity or None)

    # Each pre/recurrent/post role can see a different number of active rows.
    role_batch_sizes = schedule.role_batch_sizes()
    if wide:
        # Multiple same-stage q1-cache lanes can reach q2/final together.
        role_batch_sizes['pre'] = list(range(1, schedule.max_rows + 1))
        role_batch_sizes['post'] = list(range(1, schedule.max_rows + 1))
    # SGLang first allocates shared graph buffers for the union of all sizes;
    # RecurrentCudaGraphRunner then captures only the sizes each role needs.
    graph_batch_sizes = {size for sizes in role_batch_sizes.values() for size in sizes}
    graph_batch_sizes = sorted(graph_batch_sizes)

    # The model is not loaded yet; conservatively include pre/post attention.
    # This is request-row capacity, separate from graph lanes and KV tokens.
    max_requests = schedule.request_pool_capacity()
    if wide:
        max_requests = max(max_requests, (schedule.max_rows * 2 + 1) * (stages + 4))
    return schedule, role_batch_sizes, graph_batch_sizes, max_requests


def _pipeline_branch_width(config, server_args) -> int:
    """Return the maximum number of q1-created live children per lane.

    Ouro's fused q1 tree can materialize alternative child branches, so its
    graph schedule reserves width two. Raven's current staged reference walks
    only the selected greedy path and never launches tree siblings; counting
    those siblings would inflate captured batch sizes beyond Raven's KV-backed
    request capacity without representing real live lanes.
    """
    if (
        getattr(config, "model_type", None) == "huginn_raven"
        and getattr(server_args, "draft_q1_tree_nodes", 0)
    ):
        return 1
    if (
        getattr(server_args, "draft_q1_graph_prefetch", False)
        or getattr(server_args, "draft_q1_tree_nodes", 0)
    ):
        return 2
    return getattr(server_args, "draft_chain_branches", 1)


def _install_eager_recurrent_state_bridge(runner: ModelRunner) -> None:
    """Patch this runner's eager load_batch in place; return nothing.

    SGLang extracts a ForwardBatch from its registered eager buffers. The
    project-added recurrent_role and Raven injected state must survive that
    extraction too, particularly during the eager full-prompt prefill.
    """
    eager_runner = runner.eager_runner
    original_load_batch = eager_runner.load_batch

    def load_batch(
        self: EagerRunner,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None = None,
        **kwargs: Any,
    ) -> ForwardBatch:
        """Load standard buffers, then restore the two project-owned fields.

        pp_proxy_tensors carries upstream pipeline-parallel intermediates;
        LoopAhead does not use PP, but preserves the upstream method signature.
        Additional keyword arguments are forwarded unchanged.
        """
        loaded = original_load_batch(forward_batch, pp_proxy_tensors=pp_proxy_tensors, **kwargs)
        # Preserve references, including the injected tensor; do not clone it.
        for name in ("recurrent_role", "injected", "loopahead_all_logits"):
            if hasattr(forward_batch, name):
                setattr(loaded, name, getattr(forward_batch, name))
        return loaded

    # Bind only this instance. original_load_batch above is already bound.
    eager_runner.load_batch = MethodType(load_batch, eager_runner)


def _load_loopahead_config(server_args: Any) -> PreTrainedConfig:
    """Read the normalized HF config without loading weights or a tokenizer.

    server_args is SGLang ServerArgs with the project's recurrent options.
    The scheduler must register the recurrent config/parser in this process
    before calling this loader; this function does not install compatibility.
    Require the LoopAhead parser so recurrence/graph sizing uses the same config
    interpretation as the later model load; a different parser raises ValueError.
    """

    configured_parser = server_args.model_config_parser
    if configured_parser != "looped_transformer_loopahead":
        raise ValueError(
            "LoopAhead requires its recurrent SGLang config parser, got "
            f"{configured_parser!r}"
        )
    return get_config(
        server_args.model_path,
        trust_remote_code=server_args.trust_remote_code,
        revision=server_args.revision,
        model_override_args=json.loads(server_args.json_model_override_args),
        model_config_parser=configured_parser,
    )


def make_runner(
    server_args: Any,
    port_args: Any,
    gpu_id: int,
    tp_rank: int,
) -> tuple[ModelRunner, PreTrainedTokenizerBase]:
    """Return (initialized PyTorch model runner, loaded tokenizer).

    server_args/port_args are SGLang ServerArgs/PortArgs. gpu_id selects the
    local device; tp_rank is the tensor-parallel rank (zero in supported LoopAhead).
    The runner owns model weights, KV/request pools, role CUDA graphs, and
    sampling buffers. The caller applies family-specific tokenizer fixes.
    """
    config = _load_loopahead_config(server_args)
    from ..engine.ordinary_causal import configure_ouro_causal_defaults
    configure_ouro_causal_defaults(config, server_args)
    stages = recurrence_count(config)
    from ..engine.q1_final_prefix import configure_raven_final_prefix_defaults
    configure_raven_final_prefix_defaults(config, server_args, stages)
    schedule, role_sizes, graph_sizes, max_requests = _graph_configuration(
        stages,
        server_args.recurrent_step_size,
        server_args.recurrent_second_step,
        _pipeline_branch_width(config, server_args),
    )

    # Graph configuration is nested and mutable. Keep the scheduler's public
    # settings, especially its external one-request limit, unchanged.
    runner_args = copy.deepcopy(server_args)
    runner_args.loopahead_stages = stages
    runner_args.recurrent_role_batch_sizes = role_sizes
    # Prefill executes eagerly; decode replays exact-width full CUDA graphs.
    runner_args.cuda_graph_config.prefill.backend = Backend.DISABLED
    if getattr(server_args, "shallow_verify_size", 0):
        # The block path exclusively uses eager EXTEND; capturing decode graphs
        # would consume memory and initialize kernels that it never calls.
        runner_args.cuda_graph_config.decode.backend = Backend.DISABLED
    else:
        runner_args.cuda_graph_config.decode.backend = Backend.FULL
        runner_args.cuda_graph_config.decode.bs = graph_sizes
        runner_args.cuda_graph_config.decode.max_bs = schedule.max_rows
    # This is internal branch/request-row capacity, not external concurrency.
    runner_args.max_running_requests = max_requests

    if os.environ.get("LOOPAHEAD_DISABLE_JIT_KVCACHE") == "1":
        # Some CUDA-13 / TileLang builds abort the process (rather than raise)
        # while compiling SGLang's optional KV-store kernel. Its standard
        # tensor-indexed fallback preserves semantics for diagnostic runs.
        from sglang.srt.mem_cache import memory_pool

        memory_pool.can_use_store_cache = lambda _row_bytes: False

    # Temporarily replace the classes/functions used by the upstream loader.
    # These are process-local module globals, not changes to SGLang on disk.
    original_graph_runner = decode_graph_module.DecodeCudaGraphRunner
    original_tokenizer_loader = one_batch.get_tokenizer
    original_rope_dispatch = RotaryEmbedding.dispatch_forward
    original_silu_dispatch = SiluAndMul.dispatch_forward
    # bench_one_batch.load_model does not forward revision/backend itself.
    patched_tokenizer_loader = partial(
        original_tokenizer_loader,
        tokenizer_revision=runner_args.revision,
        tokenizer_backend=runner_args.tokenizer_backend,
    )
    decode_graph_module.DecodeCudaGraphRunner = RecurrentCudaGraphRunner
    one_batch.get_tokenizer = patched_tokenizer_loader
    use_native_rope = os.environ.get("LOOPAHEAD_FORCE_NATIVE_ROPE") == "1"
    if use_native_rope:
        # This affects only RotaryEmbedding instances constructed by load_model.
        # Restore the class immediately afterward so future model loads retain
        # SGLang's normal dispatch unless they opt in as well.
        RotaryEmbedding.dispatch_forward = _native_rope_dispatch
        SiluAndMul.dispatch_forward = _native_silu_dispatch

    try:
        # Loads weights, allocates pools, captures model graphs, and creates
        # the tokenizer. The benchmark API returns a wrapper around ModelRunner.
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        tree_nodes = getattr(server_args, "draft_q1_tree_nodes", 0)
        mapping_reserve = max(tree_nodes, int(os.environ.get(
            "LOOPAHEAD_TREE_MAPPING_EXTRA_TOKENS", "0"))) if tree_nodes else 0
        with tree_mapping_reservation(ReqToTokenPool, mapping_reserve):
            loaded_runner, tokenizer = one_batch.load_model(runner_args, port_args, gpu_id, tp_rank)
        runner = loaded_runner.torch_runner
        _install_eager_recurrent_state_bridge(runner)

        # Reset RNGs after model/graph initialization; this does not reload or
        # reinitialize model weights. Sampler warmups use their own generators.
        set_random_seed(runner_args.random_seed)
        runner.recurrent_stages = stages
        runner.pipeline_schedule = schedule
        runner.draft_ngram = getattr(server_args, "draft_ngram", None)
        runner.draft_max_breadth = getattr(server_args, "draft_max_breadth", 8)
        runner.draft_chain_depth = getattr(server_args, "draft_chain_depth", 0)
        runner.shallow_verify_size = getattr(server_args, "shallow_verify_size", 0)
        runner.draft_q1_graph_prefetch = getattr(server_args, "draft_q1_graph_prefetch", False)
        runner.draft_q1_tree_nodes = getattr(server_args, "draft_q1_tree_nodes", 0)
        runner.draft_q1_tree_adaptive_budget = getattr(
            server_args, "draft_q1_tree_adaptive_budget", False
        )
        runner.draft_q1_tree_target_logits = getattr(
            server_args, "draft_q1_tree_target_logits", False
        )
        runner.draft_q1_tree_depth = getattr(server_args, "draft_q1_tree_depth", 3)
        runner.draft_q1_tree_min_mean_accepted = getattr(
            server_args, "draft_q1_tree_min_mean_accepted", 2.0
        )
        runner.draft_q1_tree_min_history_support = getattr(
            server_args, "draft_q1_tree_min_history_support", 1
        )
        runner.draft_q1_tree_warmup_tokens = getattr(
            server_args, "draft_q1_tree_warmup_tokens", 0
        )
        runner.shallow_verify_consume = getattr(server_args, "shallow_verify_consume", False)
        runner.shallow_verify_commit = getattr(server_args, "shallow_verify_commit", False)
        runner.shallow_verify_bonus_prefetch = getattr(
            server_args, "shallow_verify_bonus_prefetch", False
        )
        runner.shallow_verify_bonus_q2_overlap = getattr(
            server_args, "shallow_verify_bonus_q2_overlap", False
        )
        runner.shallow_verify_bonus_wavefront = getattr(
            server_args, "shallow_verify_bonus_wavefront", False
        )
        runner.shallow_verify_bonus_tree_cache = getattr(
            server_args, "shallow_verify_bonus_tree_cache", False
        )
        runner.shallow_verify_min_tokens = getattr(
            server_args, "shallow_verify_min_tokens", None
        )
        runner.shallow_verify_min_acceptance_ratio = getattr(
            server_args, "shallow_verify_min_acceptance_ratio", 0.75
        )
        runner.draft_q1_tree_early_launch = getattr(
            server_args, "draft_q1_tree_early_launch", False
        )
        runner.draft_q1_tree_static_memory = getattr(
            server_args, "draft_q1_tree_static_memory", False
        )
        runner.draft_q1_tree_history_only = getattr(
            server_args, "draft_q1_tree_history_only", False
        )
        runner.draft_q1_tree_committed_logits_only = getattr(
            server_args, "draft_q1_tree_committed_logits_only", False
        )
        runner.draft_q2_tree_prefetch = getattr(
            server_args, "draft_q2_tree_prefetch", False
        )
        runner.draft_chain_logit_gap = getattr(server_args, "draft_chain_logit_gap", 1.0)
        runner.draft_history_min_support = getattr(server_args, "draft_history_min_support", 1)
        runner.draft_history_min_agreement = getattr(server_args, "draft_history_min_agreement", 0.0)
        runner.draft_history_logit_gap = getattr(server_args, "draft_history_logit_gap", None)
        runner.candidates_logit_gap = getattr(server_args, "candidates_logit_gap", None)
        runner.draft_chain_branches = getattr(server_args, "draft_chain_branches", 1)

        # Prepare sampling too, even if the first request will be greedy.
        # Capacity follows internal live rows, not HTTP request concurrency.
        sampler = CategoricalSampler(
            schedule.max_rows,
            runner.model_config.hf_config.vocab_size,
            runner.device,
        )
        # Compile sampling/filter kernels and capture the rejection graph now
        # so this setup is completed before the scheduler reports ready.
        sampler.warmup()
        sampler.warmup_filtered(runner.model_config.dtype)
        sampler.capture_rejection_graph()
        runner.loopahead_categorical_sampler = sampler

        return runner, tokenizer
    finally:
        # Restore both globals after success or any loading/warmup failure.
        decode_graph_module.DecodeCudaGraphRunner = original_graph_runner
        one_batch.get_tokenizer = original_tokenizer_loader
        RotaryEmbedding.dispatch_forward = original_rope_dispatch
        SiluAndMul.dispatch_forward = original_silu_dispatch
