"""Standalone ECHO decoding for Looped Transformers (Ouro prototype).

This path uses ECHO's multi-path Aho--Corasick draft tree and tree attention,
but splits work at a recurrent-step boundary instead of a physical layer.  It
does not import or call LoopSpec's speculative pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import torch

from echo.model.looped_ouro import OuroLoopedEchoBackend


@dataclass
class DraftTree:
    candidates: torch.Tensor
    tree_tokens: torch.Tensor
    tree_mask: torch.Tensor
    position_ids: torch.Tensor
    retrieve_indices: torch.Tensor


@dataclass
class LoopedEchoStats:
    outer_steps: int = 0
    draft_trees: int = 0
    drafted_nodes: int = 0
    draft_budgets: list[int] = field(default_factory=list)
    shallow_accepted: int = 0
    target_accepted: int = 0
    corrections: int = 0
    target_accept_lengths: list[int] = field(default_factory=list)
    stage_timings: dict[str, float | int] = field(default_factory=dict)

    @property
    def mean_target_accept(self) -> float:
        if not self.target_accept_lengths:
            return 0.0
        return sum(self.target_accept_lengths) / len(self.target_accept_lengths)


@dataclass
class LoopedEchoResult:
    sequences: torch.Tensor
    stats: LoopedEchoStats


@dataclass
class AdaptiveDraftBudget:
    """Spend fewer tree nodes only while full-target verification stays stable.

    This controller is deliberately independent of the model and automaton so
    the same budget decision can later be used before LoopSpec's q1 readout.
    The maximum is the safe recovery setting; a shallow root-only hit or any
    target rejection immediately restores it.
    """

    minimum: int
    maximum: int
    current: int = field(init=False)
    full_accept_streak: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.minimum <= self.maximum:
            raise ValueError("draft budget requires 1 <= minimum <= maximum")
        self.current = self.maximum

    def observe_shallow(self, accepted: int) -> None:
        if accepted <= 1:
            self.current = self.maximum
            self.full_accept_streak = 0

    def observe_target(self, accepted: int, proposed: int) -> None:
        if accepted < proposed:
            self.current = self.maximum
            self.full_accept_streak = 0
            return
        self.full_accept_streak += 1
        if self.full_accept_streak >= 2:
            self.current = self.minimum


def _pad(rows: list[list[int]], value: int) -> list[list[int]]:
    width = max(len(row) for row in rows)
    return [row + [value] * (width - len(row)) for row in rows]


def build_draft_tree(
    logits: torch.Tensor,
    automaton,
    *,
    pad_token_id: int,
    max_num_draft: int,
    device: torch.device,
) -> DraftTree:
    """Retrieve ECHO's shared-prefix multi-token tree from its automaton."""
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    root_token = int(logits.argmax(dim=-1)[0].item())
    buf = automaton.retrieve(root_token, max_num_draft)
    candidates = [list(row) for row in buf.candidates]
    tree_tokens = list(buf.tree_candidates)
    tree_mask = [list(row) for row in buf.attn_mask]
    position_ids = list(buf.position_ids)
    retrieve_indices = [list(row) for row in buf.retrieve_indices]

    # A root-only trie cannot produce parent logits for posterior checking.
    # Match the original ECHO fallback by adding one harmless padded child.
    if len(tree_tokens) <= 1:
        candidates = [[root_token, pad_token_id]]
        tree_tokens = [root_token, pad_token_id]
        tree_mask = [[1, 0], [1, 1]]
        position_ids = [0, 1]
        retrieve_indices = [[0, 1]]

    candidates = _pad(candidates, pad_token_id)
    retrieve_indices = _pad(retrieve_indices, -1)
    return DraftTree(
        candidates=torch.tensor(candidates, dtype=torch.long, device=device),
        tree_tokens=torch.tensor(tree_tokens, dtype=torch.long, device=device),
        tree_mask=torch.tensor(tree_mask, dtype=torch.bool, device=device),
        position_ids=torch.tensor(position_ids, dtype=torch.long, device=device),
        retrieve_indices=torch.tensor(
            retrieve_indices, dtype=torch.long, device=device
        ),
    )


def select_greedy_path(
    path_logits: torch.Tensor, candidates: torch.Tensor
) -> tuple[int, int]:
    """Return ``(best_path, accepted_tokens_including_root)``."""
    child_matches = candidates[:, 1:] == path_logits[:, :-1, :].argmax(dim=-1)
    lengths = child_matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
    best = int(lengths.argmax().item())
    return best, int(lengths[best].item()) + 1


def _valid_path_indices(
    retrieve_indices: torch.Tensor, best: int, count: int
) -> torch.Tensor:
    values = retrieve_indices[best, :count]
    return values[values >= 0]


def _update_adjacency(automaton, tokens: torch.Tensor, logits: torch.Tensor, top_k: int) -> None:
    if top_k <= 0 or tokens.numel() == 0:
        return
    flat_logits = logits.reshape(-1, logits.shape[-1])
    count = min(tokens.numel(), flat_logits.shape[0])
    adjacency = flat_logits[:count].topk(top_k, dim=-1).indices.detach().cpu().tolist()
    automaton.update(tokens.reshape(-1)[:count].detach().cpu().tolist(), adjacency)


def _insert_recent_ngrams(automaton, ids: torch.Tensor, ngram: int, num_new: int) -> None:
    if ngram <= 0:
        return
    values = ids.reshape(-1).detach().cpu().tolist()
    for offset in range(num_new):
        end = len(values) - offset
        start = end - ngram
        if start < 0:
            break
        automaton.insert(values[start:end])


def _rewind_automaton(automaton, ids: torch.Tensor) -> None:
    if hasattr(automaton, "reset_to_root"):
        automaton.reset_to_root()
        automaton.trans_tokens(ids.reshape(-1).detach().cpu().tolist())


def _first_stop_index(
    ids: torch.Tensor,
    prompt_length: int,
    stop_token_sequences: Sequence[Sequence[int]],
) -> int | None:
    """Return the completion-relative start of the earliest stop sequence."""
    if not stop_token_sequences:
        return None
    completion = ids[0, prompt_length:].detach().cpu().tolist()
    earliest = None
    for raw_stop in stop_token_sequences:
        stop = list(raw_stop)
        if not stop or len(stop) > len(completion):
            continue
        for start in range(len(completion) - len(stop) + 1):
            if completion[start : start + len(stop)] == stop:
                earliest = start if earliest is None else min(earliest, start)
                break
    return earliest


class LoopedEchoGenerator:
    """Greedy ECHO generator whose shallow/deep split is over UT steps."""

    def __init__(self, backend: OuroLoopedEchoBackend, tokenizer, automaton):
        self.backend = backend
        self.tokenizer = tokenizer
        self.automaton = automaton

    def _prepare_automaton(
        self,
        input_ids: torch.Tensor,
        prompt_logits: torch.Tensor,
        ngram: int,
        max_breadth: int,
    ) -> None:
        automaton = self.automaton
        if hasattr(automaton, "reset_to_root"):
            automaton.reset_to_root()
        values = input_ids[0].detach().cpu().tolist()
        if ngram > 0:
            for start in range(max(0, len(values) - ngram + 1)):
                automaton.insert(values[start : start + ngram])
        automaton.build()
        _update_adjacency(automaton, input_ids[0], prompt_logits[0], max_breadth)
        automaton.trans_tokens(values)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        verification_threshold: int = 5,
        max_num_draft: int = 64,
        min_num_draft: int | None = None,
        max_breadth: int = 8,
        ngram: int = 10,
        stop_token_sequences: Sequence[Sequence[int]] = (),
    ) -> LoopedEchoResult:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("standalone looped ECHO currently supports batch size 1")
        if verification_threshold <= 0:
            raise ValueError("verification_threshold must be positive")
        budget = (
            AdaptiveDraftBudget(min_num_draft, max_num_draft)
            if min_num_draft is not None
            else None
        )
        input_ids = input_ids.to(self.backend.device)
        prompt_length = input_ids.shape[1]
        cache, prefill = self.backend.prefill(input_ids)
        committed = input_ids.clone()
        target_logits = prefill.logits[:, -1:, :]
        self._prepare_automaton(committed, prefill.logits, ngram, max_breadth)
        reset_timings = getattr(self.backend, "reset_stage_timings", None)
        if reset_timings is not None:
            reset_timings()

        stats = LoopedEchoStats()
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        while committed.shape[1] - prompt_length < max_new_tokens:
            stats.outer_steps += 1
            committed_prefix = committed.shape[1]
            remaining = max_new_tokens - (committed_prefix - prompt_length)
            tentative_tokens: list[torch.Tensor] = []
            tentative_hidden: list[torch.Tensor] = []
            shallow_count = 0
            draft_logits = target_logits
            saw_eos = False

            while shallow_count < min(verification_threshold, remaining) and not saw_eos:
                tree = build_draft_tree(
                    draft_logits,
                    self.automaton,
                    pad_token_id=int(pad_id),
                    max_num_draft=budget.current if budget is not None else max_num_draft,
                    device=self.backend.device,
                )
                tree_prefix = committed_prefix + shallow_count
                tree_output = self.backend.forward_shallow_tree(
                    tree.tree_tokens,
                    tree.tree_mask,
                    tree.position_ids,
                    tree_prefix,
                    cache,
                )
                safe_indices = tree.retrieve_indices.clamp_min(0)
                path_logits = tree_output.logits[0, safe_indices]
                best, accepted = select_greedy_path(path_logits, tree.candidates)
                accepted = min(accepted, remaining - shallow_count)
                path_indices = _valid_path_indices(tree.retrieve_indices, best, accepted)
                accepted = int(path_indices.numel())
                if accepted == 0:
                    cache.truncate(
                        tree_prefix, slot_start=0, slot_end=self.backend.shallow_slot_end
                    )
                    break

                cache.compact_tree(
                    tree_prefix,
                    path_indices,
                    slot_start=0,
                    slot_end=self.backend.shallow_slot_end,
                )
                path_tokens = tree.candidates[best, :accepted]
                path_hidden = tree_output.hidden_states.index_select(1, path_indices)
                tentative_tokens.append(path_tokens)
                tentative_hidden.append(path_hidden)
                shallow_count += accepted
                stats.draft_trees += 1
                stats.drafted_nodes += int(tree.tree_tokens.numel())
                stats.draft_budgets.append(
                    budget.current if budget is not None else max_num_draft
                )
                stats.shallow_accepted += accepted
                if budget is not None:
                    budget.observe_shallow(accepted)

                _update_adjacency(
                    self.automaton, tree.tree_tokens, tree_output.logits[0], max_breadth
                )
                tentative_ids = torch.cat((committed[0], *tentative_tokens), dim=0)
                _insert_recent_ngrams(self.automaton, tentative_ids, ngram, accepted)
                # retrieve() consumed the root; advance over the rest of the path.
                if accepted > 1:
                    self.automaton.trans_tokens(
                        path_tokens[1:].detach().cpu().tolist()
                    )
                draft_logits = path_logits[best, accepted - 1 : accepted, :]
                saw_eos = eos_id is not None and bool((path_tokens == eos_id).any().item())

            if not tentative_tokens:
                # The target root is always safe.  This fallback also guarantees
                # progress when the automaton has no useful continuation yet.
                root = target_logits[:, -1, :].argmax(dim=-1).to(committed.device)
                output = self.backend.forward_token_ids(root, committed_prefix, cache)
                committed = torch.cat((committed, root[:, None]), dim=1)
                target_logits = output.logits[:, -1:, :]
                stats.corrections += 1
                stop_index = _first_stop_index(
                    committed, prompt_length, stop_token_sequences
                )
                if stop_index is not None:
                    committed = committed[:, : prompt_length + stop_index]
                    break
                _update_adjacency(self.automaton, root, output.logits[0], max_breadth)
                _insert_recent_ngrams(self.automaton, committed[0], ngram, 1)
                _rewind_automaton(self.automaton, committed)
                if eos_id is not None and int(root.item()) == eos_id:
                    break
                continue

            buffer_tokens = torch.cat(tentative_tokens, dim=0)
            buffer_hidden = torch.cat(tentative_hidden, dim=1)
            # Stop at EOS before target verification so no token after EOS can
            # accidentally be committed from the same shallow block.
            if eos_id is not None:
                eos_positions = (buffer_tokens == eos_id).nonzero(as_tuple=False)
                if eos_positions.numel():
                    keep = int(eos_positions[0, 0].item()) + 1
                    buffer_tokens = buffer_tokens[:keep]
                    buffer_hidden = buffer_hidden[:, :keep, :]
                    cache.truncate(
                        committed_prefix + keep,
                        slot_start=0,
                        slot_end=self.backend.shallow_slot_end,
                    )

            deep = self.backend.forward_deep(buffer_hidden, committed_prefix, cache)
            accepted = 1  # buffer[0] is argmax(target_logits) by construction.
            if int(buffer_tokens[0].item()) != int(target_logits.argmax(dim=-1).item()):
                raise RuntimeError("first ECHO root diverged from the frozen target logit")
            if buffer_tokens.numel() > 1:
                predictions = deep.logits[0, :-1, :].argmax(dim=-1)
                matches = predictions == buffer_tokens[1:].to(predictions.device)
                accepted += int(matches.to(torch.int32).cumprod(dim=0).sum().item())

            stats.target_accepted += accepted
            stats.target_accept_lengths.append(accepted)
            if budget is not None:
                budget.observe_target(accepted, int(buffer_tokens.numel()))
            accepted_tokens = buffer_tokens[:accepted]
            committed = torch.cat((committed, accepted_tokens[None, :]), dim=1)
            stop_index = _first_stop_index(
                committed, prompt_length, stop_token_sequences
            )
            if stop_index is not None:
                committed = committed[:, : prompt_length + stop_index]
                break
            _update_adjacency(
                self.automaton,
                accepted_tokens,
                deep.logits[0, :accepted, :],
                max_breadth,
            )

            if eos_id is not None and bool((accepted_tokens == eos_id).any().item()):
                cache.truncate(committed.shape[1])
                break

            if accepted == buffer_tokens.numel():
                target_logits = deep.logits[:, accepted - 1 : accepted, :]
                continue

            # The target rejected buffer[accepted].  Keep its accepted prefix,
            # discard all tentative cache entries, then run the target's
            # correction token through every recurrent step.
            cache.truncate(committed.shape[1])
            correction_logits = deep.logits[:, accepted - 1, :]
            correction = correction_logits.argmax(dim=-1).to(committed.device)
            if committed.shape[1] - prompt_length >= max_new_tokens:
                target_logits = correction_logits[:, None, :]
                break
            correction_output = self.backend.forward_token_ids(
                correction, committed.shape[1], cache
            )
            committed = torch.cat((committed, correction[:, None]), dim=1)
            target_logits = correction_output.logits[:, -1:, :]
            stats.corrections += 1
            stop_index = _first_stop_index(
                committed, prompt_length, stop_token_sequences
            )
            if stop_index is not None:
                committed = committed[:, : prompt_length + stop_index]
                break
            _update_adjacency(
                self.automaton, correction, correction_output.logits[0], max_breadth
            )
            _insert_recent_ngrams(self.automaton, committed[0], ngram, 1)
            _rewind_automaton(self.automaton, committed)
            if eos_id is not None and int(correction.item()) == eos_id:
                break

        stage_timings = getattr(self.backend, "stage_timings", None)
        if stage_timings is not None:
            stats.stage_timings = stage_timings()
        return LoopedEchoResult(sequences=committed, stats=stats)
