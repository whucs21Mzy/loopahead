"""Small, stable generation metrics emitted by both scheduler paths."""

import json
from collections.abc import Mapping
from logging import Logger


def log_decode_metrics(
    logger: Logger,
    decode_tokens: int,
    decode_seconds: float,
    loopahead_stats: Mapping[str, int] | None = None,
    *,
    request_id: str | None = None,
) -> None:
    """Emit one generation_metrics JSON log.

    decode_tokens and decode_seconds describe the interval after the first
    completion token; callers measure that interval. loopahead_stats optionally
    supplies the LoopAhead executor's integer counters (None for baseline).
    Counter consistency is checked by the offline result parser, not here.
    request_id correlates an HTTP response with its potentially delayed log;
    it does not participate in model execution or verification authority.
    """
    metrics: dict[str, int | float | str | None] = {
        "decode_seconds": decode_seconds,
        "decode_tokens": decode_tokens,
        # No generated decode tokens or a nonpositive duration means no rate.
        # None is serialized as JSON null rather than a misleading zero rate.
        "decode_tok_s": (
            decode_tokens / decode_seconds
            if decode_tokens and decode_seconds > 0
            else None
        ),
    }
    if request_id is not None:
        metrics["request_id"] = request_id

    if (
        loopahead_stats is not None
        and "q1_block_calls" in loopahead_stats
        and "pipeline_cycles" not in loopahead_stats
    ):
        for key, value in loopahead_stats.items():
            if key.startswith("q1_block_"):
                metrics[key] = value
    elif loopahead_stats is not None:
        for key, value in loopahead_stats.items():
            if key.startswith(('q1_tree_final_yield_', 'q1_tree_row_pruning_', 'q1_tree_cost_', 'q1_tree_final_admission_')):
                metrics[key] = value
        for key, value in loopahead_stats.items():
            if key == 'q1_tree_stochastic':
                metrics[key] = value
            if key.startswith(('ouro_root_repairs_', 'ouro_final_critical_', 'stable_wavefront_', 'causal_group_attention_', 'q1_state_reuse_', 'q1_final_prefix_', 'q1_tree_survival_', 'q1_tree_continuous_', 'q1_tree_ancestor_', 'q1_tree_root_', 'q1_tree_anchor_', 'q1_tree_coverage_', 'q1_tree_sibling_', 'q1_sibling_cache_', 'q1_repair_coverage_', 'q1_materialize_', 'joint_core_', 'joint_post_', 'committed_', 'ordinary_conflict_', 'ordinary_causal_', 'ordinary_repair_')):
                metrics[key] = value
        # First-stage acceptances are all verifications minus rejections.
        # A first-stage rejection skips q2 when no second proposal is verified;
        # otherwise it contributes to second_accept or second_reject.
        metrics.update(
            pipeline_cycles=loopahead_stats["pipeline_cycles"],
            pipeline_stages=loopahead_stats.get("pipeline_stages"),
            pre_rows=loopahead_stats["pre_rows"],
            recurrent_rows=loopahead_stats["recurrent_rows"],
            post_rows=loopahead_stats["post_rows"],
            first_accept=loopahead_stats["verified_proposals"] - loopahead_stats["first_rejections"],
            first_reject=loopahead_stats["first_rejections"],
            second_skip=loopahead_stats["first_rejections"] - loopahead_stats["second_verifications"],
            second_accept=loopahead_stats["second_acceptances"],
            second_reject=loopahead_stats["second_rejections"],
        )
        chain_keys = (
            "draft_chain_offered", "draft_chain_selected", "draft_chain_verified",
            "draft_chain_accepted", "draft_chain_selected_override",
            "draft_chain_verified_override", "draft_chain_accepted_override",
            "draft_chain_override_native_would_accept",
        )
        source_keys = tuple(
            f"draft_chain_{stage}_{source}"
            for stage in ("offered", "selected", "verified", "accepted")
            for source in ("history", "bonus")
        ) + tuple(
            f"draft_chain_override_{stage}_{source}"
            for stage in ("selected", "verified", "accepted", "native_would_accept")
            for source in ("history", "bonus")
        )
        for key in chain_keys + source_keys:
            if key in loopahead_stats:
                metrics[key] = loopahead_stats[key]
        for key in ("q1_graph_prefetch_attempts", "q1_graph_prefetch_matches"):
            if key in loopahead_stats:
                metrics[key] = loopahead_stats[key]
        for key in (
            "q1_tree_main_calls", "q1_total_forward_passes", "q1_total_target_rows",
            "q1_main_model_event_seconds", "q1_total_model_event_seconds",
            "q1_tree_calls", "q1_tree_nodes", "q1_tree_target_rows", "q1_tree_metadata_builds",
            "q1_tree_target_logits",
            "ordinary_q1_topk_enabled", "ordinary_q1_topk_rows", "q1_topk_all_staged",
            "ordinary_q2_topk_enabled", "ordinary_q2_topk_rows", "ordinary_q2_topk_changed_rows",
            "ordinary_q2_overlay_descendant_rows",
            "q1_tree_adaptive_budget", "q1_tree_budget_probes",
            "q1_tree_budget_promotions", "q1_tree_budget_demotions",
            "q1_tree_accepted",
            "q1_tree_accept_one", "q1_tree_accept_multi", "q1_tree_seconds",
            "q1_tree_skipped_no_history", "q1_tree_skipped_low_support",
            "q1_tree_min_history_support", "q1_tree_history_span",
            "q1_tree_history_chain",
            "q1_tree_warmup_tokens", "q1_tree_skipped_warmup",
            "q1_tree_max_uncommitted_gap", "q1_tree_skipped_prefix_gap",
            "q1_tree_skipped_low_yield",
            "q1_tree_yield_probes",
            "q1_tree_reused_rows",
            "q1_tree_overlap_cycles",
            "q1_tree_gpu_seconds", "q1_tree_gpu_overlap_seconds",
            "q1_tree_gpu_model_seconds", "q1_tree_gpu_select_seconds",
            "q1_tree_pre_gpu_seconds", "q1_tree_recurrent_gpu_seconds",
            "q1_tree_post_gpu_seconds",
            "q1_tree_gpu_before_role_seconds", "q1_tree_gpu_after_role_seconds",
            "q1_tree_host_wait_seconds", "decision_read_host_seconds",
            "decision_read_sync_wait_seconds", "decision_read_cpu_after_sync_seconds",
            "q1_tree_launch_host_seconds", "q1_tree_finish_host_seconds",
            "q1_tree_early_launches",
            "q1_tree_paths_ge_block_min",
            "q1_tree_parent_q1_selected",
            "q1_tree_parent_q1_selected_long",
            "q1_tree_parent_gate_floor", "q1_tree_parent_gate_skipped", "q1_tree_parent_gate_probes",
            "q1_tree_topk_staged", "q1_tree_topk_promoted",
            "q1_tree_topk_unpromoted",
            "q1_tree_target_only_promotions", "q1_tree_target_changed_rows",
            "q1_tree_context_refill_nodes", "q1_tree_spine_added_nodes",
            "q1_tree_expansion_breadth", "q1_tree_spine_reserve",
            "q1_tree_shape_calls", "q1_tree_shape_initial_nodes",
            "q1_tree_shape_main_spine_nodes", "q1_tree_shape_non_spine_nodes",
            "q1_tree_shape_branching_points", "q1_tree_shape_leaf_nodes",
            "q1_tree_shape_max_depth",
            "q1_tree_rebalance16", "q1_tree_context_cache_hits",
            "q1_tree_branch_overlay_hits", "q1_tree_context_cache_rows",
            "q1_tree_branch_overlay_delay_cycles",
            "q1_tree_branch_overlay_delayed_skips",
            "q1_tree_branch_overlay_no_committed_row_hits",
            "q1_tree_branch_overlay_redundant_hits",
            "q1_tree_branch_overlay_conflicting_hits",
            "q1_tree_branch_overlay_early_commit_hits",
            "q1_tree_branch_overlay_early_commit_lead_cycles",
            "q1_tree_candidate_nodes_history",
            "q1_tree_candidate_nodes_context_cache",
            "q1_tree_candidate_nodes_branch_overlay",
            "q1_tree_accepted_nodes_history",
            "q1_tree_accepted_nodes_context_cache",
            "q1_tree_accepted_nodes_branch_overlay",
            "q1_tree_memory_online",
            "q1_tree_committed_logits_only",
            "q1_tree_branch_logit_overlay",
            "q1_tree_block_ready_gate", "q1_tree_skipped_block_ready",
            "q1_tree_topk_online",
            "q1_block_calls", "q1_block_tokens", "q1_block_accepted",
            "q1_block_root_prefix_reuse", "q1_block_root_reused_rows",
            "q1_block_final_parent_inclusive",
            "q1_block_final_parent_prelaunch",
            "q1_block_final_parent_replace",
            "q1_block_final_parent_split",
            "q1_block_final_parent_split_serial",
            "q1_block_final_parent_gpu_seconds",
            "q1_block_final_parent_lead_seconds",
            "q1_block_parent_async_readback",
            "q1_block_parent_decision_wait_seconds",
            "q1_block_ready_at_parent_selection",
            "q1_block_pending_at_parent_selection",
            "q1_block_final_full_accept_calls",
            "q1_block_bonus_attempts",
            "q1_block_bonus_full_accepts",
            "q1_block_bonus_token_matches",
            "q1_block_bonus_promotions",
            "q1_block_bonus_deferred_for_wavefront",
            "q1_block_bonus_skipped_no_q1_parent",
            "q1_block_bonus_skipped_low_yield",
            "q1_block_bonus_q2_advances",
            "q1_block_bonus_q2_promotions",
            "q1_block_bonus_wavefront_attempts",
            "q1_block_bonus_wavefront_promotions",
            "q1_block_bonus_continuation_gpu_seconds",
            "q1_block_bonus_continuation_overlap_gpu_seconds",
            "q1_block_bonus_continuation_host_seconds",
            "q1_block_bonus_continuation_read_wait_seconds",
            "q1_block_bonus_q2_early", "q1_block_bonus_q2_early_calls",
            "q1_block_bonus_q2_early_gpu_seconds",
            "q1_block_staggered", "q1_block_bonus_early_wavefront",
            "q1_block_parallel_tail", "q1_block_parallel_tail_calls",
            "q1_block_early_prefix_calls",
            "q1_block_prepare_ahead", "q1_block_prepare_host_seconds",
            "q1_block_launch_host_seconds",
            "q1_block_diagnostics_enabled",
            "q1_block_seconds",
            "q1_block_prefix_calls", "q1_block_prefix_gpu_seconds",
            "q1_block_stage1_gpu_seconds", "q1_block_stage2_gpu_seconds",
            "q1_block_stage3_gpu_seconds",
            "q1_block_before_role_gpu_seconds", "q1_block_after_role_gpu_seconds",
            "q1_block_host_wait_seconds",
            "q1_block_skipped_short_path", "q1_block_skipped_low_yield",
            "q1_block_yield_probes",
            "q1_block_overlap_gpu_seconds",
            "q1_block_two_cycle_overlap_gpu_seconds",
            "q1_block_between_cycles_gpu_seconds",
            "q1_block_fallbacks",
            "q1_block_root_stage1_max_error",
            "q1_block_root_stage1_nonfinite",
            "q1_block_input_max_error",
            "q1_block_stage3_probe_calls",
            "q1_block_stage3_probe_tokens",
            "q1_block_stage3_compared",
            "q1_block_stage3_token_matches",
            "q1_block_stage3_token_mismatches",
            "q1_block_commit_enabled", "q1_block_causal_verify",
            "q1_block_loop_count", "q1_block_final_stage",
            "q1_block_middle_graphs_per_block",
            "q1_block_fused_root_final",
            "q1_block_fused_root_final_calls",
            "raven_block_wavefront_reuse_count",
            "raven_block_stage0_cache_reuse_count",
            "raven_block_wavefront_reuse_stage_sum",
            "raven_block_wavefront_candidate_count",
            "raven_block_tail_attempts", "raven_block_tail_commits",
            "raven_block_target_core_rows", "raven_block_target_core_launches",
            "raven_private_staircase_builds", "raven_private_staircase_promotions",
            "raven_private_staircase_rejections", "raven_private_staircase_core_rows",
            "raven_private_staircase_launches", "raven_private_staircase_advance_stages",
            "raven_private_staircase_max_rows", "raven_private_staircase_build_seconds",
            "raven_private_staircase_q1_births",
            "raven_private_staircase_snapshot_copies", "raven_private_staircase_writeback_copies",
            "raven_private_staircase_tasks_prepared", "raven_private_staircase_tasks_enqueued",
            "raven_private_staircase_tasks_completed", "raven_private_staircase_tasks_discarded",
            "raven_private_staircase_tasks_stale", "raven_private_staircase_readback_batches",
            "raven_private_staircase_async_jobs", "raven_private_staircase_async_rows",
            "raven_private_staircase_async_consumed", "raven_private_staircase_async_kv_waits",
            "raven_private_staircase_async_state_waits", "raven_private_staircase_async_q2_deferred",
            "raven_private_staircase_async_q2_batches", "raven_private_staircase_async_q2_rows",
            "raven_private_staircase_async_q2_births", "raven_private_staircase_async_q2_stale",
            "raven_private_staircase_async_q2_wait_host_seconds",
            "raven_private_staircase_async_block_window_jobs", "raven_private_staircase_async_block_window_rows",
            "raven_private_staircase_async_block_window_no_kv", "raven_private_staircase_async_overlap_block_seconds",
            "raven_private_staircase_async_block_window_extra_jobs",
            "raven_private_staircase_async_role_window_jobs", "raven_private_staircase_async_role_window_rows",
            "raven_private_staircase_async_role_window_skipped", "raven_private_staircase_async_late_q2_birth_rows",
            "raven_private_staircase_async_rolling_replans", "raven_private_staircase_async_rolling_goal_rows",
            "raven_private_staircase_async_rolling_goal_stages", "raven_private_staircase_async_rolling_capacity_deferred",
            "raven_private_staircase_async_critical_plans", "raven_private_staircase_async_critical_no_root",
            "raven_private_staircase_async_critical_filtered_rows", "raven_private_staircase_async_critical_slack_rows",
            "raven_private_staircase_async_critical_predicted_gain", "raven_private_staircase_async_critical_gain_batches",
            "raven_private_staircase_async_critical_selected_rows",
            "raven_private_staircase_async_critical_gap_added_rows", "raven_private_staircase_async_critical_gap_deferred",
            "raven_private_staircase_critical_plan_host_seconds",
            "raven_continuous_window_plans", "raven_continuous_window_added_nodes",
            "raven_continuous_window_ownership_skips", "raven_continuous_window_accepted_extra",
            "raven_continuous_window_next_root_reused",
            "raven_continuous_window_early_map_slots", "raven_continuous_window_head_goal_rows",
            "raven_continuous_window_head_goal_stages",
            "raven_continuous_window_chain_goal_rows", "raven_continuous_window_chain_goal_stages",
            "raven_ordinary_final_cycles", "raven_ordinary_final_final_cycles",
            "raven_ordinary_final_final_rows", "raven_ordinary_final_ready_tokens",
            "raven_ordinary_final_multi_ready_cycles", "raven_ordinary_final_held_final_rows",
            "raven_ordinary_final_next_wait_cycles", "raven_ordinary_final_next_wait_samples",
            "raven_ordinary_final_committed_tokens", "raven_ordinary_final_extra_committed_tokens",
            "raven_ordinary_two_windows", "raven_ordinary_two_guard_fallbacks",
            "raven_ordinary_two_queued_core_rows", "raven_ordinary_two_queued_post_rows",
            "raven_ordinary_two_readbacks_saved", "raven_ordinary_two_reused_rows",
            "raven_ordinary_two_discarded_rows", "raven_ordinary_two_partial_cycles",
            "raven_ordinary_two_complete_cycles", "decision_readback_batches",
            "ordinary_core_graph_launches", "ordinary_core_fused_cycles", "ordinary_core_model_batches",
            "raven_tree_cache_only", "raven_block_net_cycle_probe_interval",
            "raven_block_snapshot_rows", "raven_block_snapshot_skipped_short",
            "raven_block_merged_tail_calls", "raven_block_merged_tail_rows",
            "raven_block_merged_tail_saved_launches",
            "raven_ordinary_causal_births", "raven_ordinary_causal_same_stage_rows",
            "raven_ordinary_causal_cached_birth_batches", "raven_ordinary_causal_deferred_cached_birth_rows",
            "raven_ordinary_causal_max_cached_birth_width",
            "raven_ordinary_causal_final_batches", "raven_ordinary_causal_extra_finals",
            "raven_ordinary_causal_batched_commits",
            "raven_ordinary_causal_target_bypasses",
            "raven_ordinary_patch_batches", "raven_ordinary_patch_core_rows",
            "raven_ordinary_patch_core_launches", "raven_ordinary_patch_aligned_rows",
            "raven_ordinary_patch_kv_skips", "raven_ordinary_patch_host_seconds",
            "raven_ordinary_patch_joined_final_rows",
            "raven_ordinary_coalesced_extra_passes", "raven_ordinary_coalesced_core_batches",
            "raven_ordinary_coalesced_extra_core_rows", "raven_ordinary_coalesced_endpoint_rows",
            "raven_ordinary_coalesced_width_stops", "raven_ordinary_coalesced_root_stops",
            "raven_ordinary_coalesced_host_seconds",
            "raven_ordinary_wait_roots", "raven_ordinary_wait_wait_cycles",
            "raven_ordinary_wait_estimated_wait_cycles", "raven_ordinary_wait_patched_roots",
            "raven_ordinary_wait_patched_wait_cycles", "raven_ordinary_wait_patched_estimated_wait_cycles",
            "raven_ordinary_wait_patched_core_steps",
            "raven_ordinary_wait_prefix64_cycle", "raven_ordinary_wait_prefix64_core_replays",
            "raven_ordinary_wait_prefix128_cycle", "raven_ordinary_wait_prefix128_core_replays",
            "raven_ordinary_wait_prefix256_cycle", "raven_ordinary_wait_prefix256_core_replays",
            "raven_ordinary_wait_prefix512_cycle", "raven_ordinary_wait_prefix512_core_replays",
            "raven_causal_block_snapshot_skipped_cohort", "raven_causal_block_snapshot_skipped_rows",
            "raven_causal_block_snapshot_skipped_interior", "raven_causal_block_gate_calls",
            "raven_causal_block_gate_skips", "raven_causal_block_missing_live_path",
            "raven_causal_block_unchanged_frontier", "raven_causal_block_no_tail_lead",
            "raven_causal_block_tail_deadline",
            "raven_causal_block_terminal_output_calls", "raven_causal_block_terminal_output_rows",
            "raven_block_core_group_launches", "raven_block_core_group_rows",
            "raven_private_staircase_async_gpu_seconds", "raven_private_staircase_async_overlap_seconds",
            "raven_private_staircase_async_consumer_wait_seconds",
            "raven_private_staircase_async_overlap_normal_seconds",
            "raven_private_staircase_async_overlap_tree_seconds",
            "raven_private_staircase_async_normal_extra_launches",
            "raven_private_staircase_private_ring_launches",
            "raven_private_staircase_prepare_host_seconds", "raven_private_staircase_enqueue_host_seconds",
            "raven_private_staircase_snapshot_host_seconds", "raven_private_staircase_wait_host_seconds",
            "raven_private_staircase_readback_host_seconds", "raven_private_staircase_install_host_seconds",
            "raven_private_staircase_publish_host_seconds",
            "raven_block_target_post_rows", "raven_block_cached_kv_slot_reads",
            "raven_block_cached_kv_readback_batches",
            "raven_block_tail_overlap_attempts",
            "raven_block_tail_overlap_queued",
            "raven_block_tail_overlap_seconds",
            "raven_block_tail_frontier_attempts",
            "raven_block_tail_frontier_commits",
            "raven_block_tail_frontier_stages",
            "raven_block_net_cycle_gate",
            "raven_block_net_cycle_gate_calls",
            "raven_block_net_cycle_gate_skips",
            "raven_block_net_cycle_gate_probes",
            "raven_block_net_cycle_estimate_sum",
            "raven_block_net_cycle_remaining_sum",
            "raven_block_net_cycle_verify_sum",
            "raven_block_net_cycle_stage_sum",
            "q1_block_adaptive_width",
            "q1_block_adaptive_width_calls",
            "q1_block_adaptive_rows_saved",
            "q1_block_adaptive_width_probes",
            "q1_block_suspended_lanes",
        ):
            if key in loopahead_stats:
                metrics[key] = loopahead_stats[key]
        for key in ("q2_tree_calls", "q2_tree_reused_rows", "q2_tree_seconds"):
            if key in loopahead_stats:
                metrics[key] = loopahead_stats[key]
        for key in (
            "draft_multi_alternates_offered",
            "draft_multi_alternates_verified",
            "draft_multi_alternates_accepted",
        ) + tuple(
            f"draft_multi_alternates_{stage}_{source}"
            for stage in ("offered", "verified", "accepted")
            for source in ("history", "bonus")
        ):
            if key in loopahead_stats:
                metrics[key] = loopahead_stats[key]

    # The result parser locates records by this prefix and reads the JSON body.
    logger.info(
        "generation_metrics %s",
        json.dumps(metrics, separators=(",", ":"), sort_keys=True),
    )
