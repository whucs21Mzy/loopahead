"""Greedy LOOPAHEAD chain drafts verified as causal SGLang EXTEND blocks.

This deliberately does not overlap adjacent blocks. It verifies a single q1
chain, reuses its accepted hidden states for later loop iterations, and keeps
the final readout authoritative. No tree attention or SGLang spec API is used.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import torch

from ..modeling.contracts import RecurrentState
from .candidates import EarlyBonusAutomaton


def _accepted_prefix(tokens: Sequence[int], predictions: Sequence[int]) -> int:
    """Count tokens accepted by greedy causal logits (the root is anchored)."""
    if not tokens or len(predictions) != len(tokens):
        raise ValueError("chain and per-position predictions must have equal nonzero length")
    accepted = 1
    while accepted < len(tokens) and tokens[accepted] == predictions[accepted - 1]:
        accepted += 1
    return accepted


@torch.inference_mode()
def generate_shallow_verify(
    runner,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    *,
    ngram: int,
    max_breadth: int,
    block_size: int,
    should_stop: Callable[[Sequence[int]], bool],
) -> tuple[list[int], dict[str, int | float]]:
    """Run opt-in q1-chain block verification with lossless final commits."""
    if max_new_tokens < 1 or block_size < 1:
        raise ValueError("completion budget and q1 block size must be positive")
    from .request import RecurrentRequest

    request = RecurrentRequest(runner, prompt_ids, max_new_tokens)
    automaton = EarlyBonusAutomaton(ngram, max_breadth)
    final_logits = request.prefill()
    root = int(final_logits.argmax(dim=-1).item())
    output = [root]
    automaton.seed_verified((*prompt_ids, root))
    stats: dict[str, int | float] = {
        "q1_block_calls": 0,
        "q1_block_draft_tokens": 0,
        "q1_block_early_accepted": 0,
        "q1_block_final_accepted": 0,
        "q1_block_early_rejections": 0,
        "q1_block_final_rejections": 0,
        "q1_block_history_drafts": 0,
        "q1_block_bonus_drafts": 0,
    }
    if should_stop(output):
        request.finish_without_pipeline()
        stats["decode_tokens"] = 0
        return output, stats
    stats["decode_started_at"] = time.perf_counter()

    pre_cursors, core_cursors, post_cursors = request.branch_manager.root_cursors()
    q1_stage = request.endpoint_stages[0]
    while len(output) < max_new_tokens:
        # The last emitted token is the next authoritative root. Earlier output
        # tokens have already been processed by all recurrent stages.
        prefix_ids = [*prompt_ids, *output[:-1]]
        continuation, sources = automaton.chain_with_sources(
            [*prefix_ids, output[-1]], min(block_size - 1, max_new_tokens - len(output))
        )
        draft = [output[-1], *continuation]
        stats["q1_block_calls"] += 1
        stats["q1_block_draft_tokens"] += len(draft)
        for source in sources:
            stats[f"q1_block_{source}_drafts"] += 1

        state, core_batch = request.extend_root_pre_and_core0(prefix_ids, draft)
        for stage in range(1, q1_stage + 1):
            state, core_batch = request.extend_root(
                "recurrent", core_cursors[stage], prefix_ids, draft, state
            )
        q1_state = state
        q1_logits, _ = request.extend_root(
            "post", post_cursors.get(q1_stage), prefix_ids, draft, q1_state,
            all_logits=True, template=core_batch,
        )
        q1_top = q1_logits.next_token_logits.topk(max_breadth, dim=-1).indices.tolist()
        q1_choices = [row[0] for row in q1_top]
        for index, row in enumerate(q1_top):
            automaton.observe([*prefix_ids, *draft[: index + 1]], row)
        shallow_count = _accepted_prefix(draft, q1_choices)
        stats["q1_block_early_accepted"] += shallow_count
        stats["q1_block_early_rejections"] += shallow_count < len(draft)
        shallow_tokens = draft[:shallow_count]
        shallow_target_len = len(prefix_ids) + shallow_count
        # q1's rejected suffix cannot be fed into the deeper causal pass.
        for cursor in (*pre_cursors.values(), *(core_cursors[s] for s in range(q1_stage + 1)),
                       *post_cursors.values()):
            if cursor.seq_len > shallow_target_len:
                request.branch_manager.truncate_root_eager(cursor, shallow_target_len)
        state = RecurrentState(
            hidden=q1_state.hidden[:shallow_count],
            positions=q1_state.positions[:shallow_count],
            injected=(None if q1_state.injected is None else q1_state.injected[:shallow_count]),
        )

        for stage in range(q1_stage + 1, request.stages):
            state, core_batch = request.extend_root(
                "recurrent", core_cursors[stage], prefix_ids, shallow_tokens, state
            )
        final_logits, _ = request.extend_root(
            "post", post_cursors.get(request.stages - 1), prefix_ids,
            shallow_tokens, state, all_logits=True, template=core_batch,
        )
        final_choices = final_logits.next_token_logits.argmax(dim=-1).tolist()
        final_count = _accepted_prefix(shallow_tokens, final_choices)
        stats["q1_block_final_accepted"] += final_count
        stats["q1_block_final_rejections"] += final_count < shallow_count
        committed_len = len(prefix_ids) + final_count
        for cursor in (*pre_cursors.values(), *core_cursors.values(), *post_cursors.values()):
            if cursor.seq_len > committed_len:
                request.branch_manager.truncate_root_eager(cursor, committed_len)

        # The root was emitted on the preceding cycle. Emit only newly verified
        # draft tokens, then the final readout's corrective/bonus token.
        stopped = False
        for token in shallow_tokens[1:final_count]:
            output.append(token)
            automaton.observe_verified([*prompt_ids, *output[:-1]], token)
            if should_stop(output):
                stopped = True
                break
        if stopped or len(output) >= max_new_tokens:
            break
        next_token = final_choices[final_count - 1]
        output.append(next_token)
        automaton.observe_verified([*prompt_ids, *output[:-1]], next_token)
        if should_stop(output):
            break

    request.finish_without_pipeline()
    torch.cuda.synchronize(runner.device)
    stats["decode_tokens"] = len(output) - 1
    return output, stats
