"""CPU proof for a Raven q1 coda read-only committed FINAL-prefix overlay.

The prompt belongs to this request. Pipeline contexts contain its known tail
plus *all* completion input tokens, not just an n-gram lookup key. We check
that entire retained context and absolute position before publishing a FINAL
input or allowing a shallow row to read the committed prefix. A FINAL bonus
prediction is not a completed input and is never published ahead of time.
"""
from collections import Counter
import os


def configure_raven_final_prefix_defaults(config, args, stages):
    """Default only the supported ordinary Raven fusion path to committed.

    Native LoopAhead/Ouro and unbound private consumers keep their old defaults.
    An explicit off (or prompt) always wins; request-time proposal/identity
    proofs are still mandatory even when the server default is enabled.
    """
    if (getattr(config, 'model_type', None) != 'huginn_raven'
            or not getattr(args, 'draft_q1_tree_nodes', 0)
            or not getattr(args, 'draft_raven_parallel_tree', False)
            or stages <= getattr(args, 'recurrent_step_size', stages)
            or any(getattr(args, name, False) for name in (
                'shallow_verify_consume', 'shallow_verify_commit',
                'shallow_verify_size', 'draft_q2_tree_prefetch'))):
        return
    excluded = (
        'LOOPAHEAD_RAVEN_ORDINARY_TWO_CYCLE', 'LOOPAHEAD_RAVEN_ORDINARY_PATCH_BATCHES',
        'LOOPAHEAD_RAVEN_ORDINARY_COALESCED_PASSES', 'LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES',
        'LOOPAHEAD_Q1_TREE_BONUS_PROBE', 'LOOPAHEAD_Q1_TREE_NATIVE_TAIL_STEPS',
        'LOOPAHEAD_RAVEN_JOINT_Q1_POST_CHECK',
    )
    if any(os.environ.get(name, '0') != '0' for name in excluded):
        return
    os.environ.setdefault('LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX', 'committed')


def validate_prefix_runtime(*, sampling=False, tree=False, parallel_tree=False,
                            block=False, two_cycle=False, patch=False,
                            coalesced=False, bonus=False, native_tail=False,
                            private=False, stochastic_tree=False):
    """Reject paths without per-call, full-context q1 read-bound staging.

    Keeping unsupported paths explicit is safer than replaying an ordinary
    post graph with a previous batch's bounds. This experiment does not yet
    adapt private block/bonus/two-cycle post consumers.
    """
    if (sampling and not stochastic_tree or block or two_cycle or patch or coalesced or bonus
            or native_tail or private or tree and not parallel_tree):
        raise ValueError('q1 FINAL-prefix experiment requires an unpatched ordinary supported '
                         'wavefront and parallel Raven trees (no private block/bonus/two-cycle paths)')


class Q1FinalPrefixPolicy:
    MODES = ('off', 'prompt', 'committed')

    def __init__(self, prompt, *, mode, q1_stage, final_stage):
        if mode not in self.MODES or not prompt or not 0 <= q1_stage < final_stage:
            raise ValueError('q1 final prefix needs a prompt and distinct q1/FINAL stages')
        self.prompt = tuple(map(int, prompt))
        self.mode, self.q1_stage, self.final_stage = mode, q1_stage, final_stage
        self.origin = None
        self.completion = []
        self.published_length = len(self.prompt)
        self.counters = Counter()

    def bind(self, first_token, origin):
        origin = tuple(map(int, origin))
        if self.origin is not None:
            raise RuntimeError('q1 final prefix request already bound')
        if origin and (len(origin) > len(self.prompt) or self.prompt[-len(origin):] != origin):
            raise ValueError('q1 context origin is not this request prompt tail')
        self.origin = origin
        self.completion = [int(first_token)]

    def _matches(self, lane, *, exact=False):
        if self.origin is None or lane.index < 1:
            return False
        context = tuple(lane.context)
        if (len(context) != len(self.origin) + lane.index
                or context[:len(self.origin)] != self.origin
                or context[-1] != int(lane.token)):
            return False
        known = min(lane.index, len(self.completion))
        if context[len(self.origin):len(self.origin) + known] != tuple(self.completion[:known]):
            return False
        return not exact or lane.index == len(self.completion)

    def plan(self, lane, *, stage, input_position, kind='ordinary', rows=1):
        """Return a frozen read bound; self, suffix and non-q1 roles stay local."""
        if stage != self.q1_stage:
            self.counters['non_q1_rows'] += rows
            return 0
        self.counters[kind + '_q1_rows'] += rows
        if input_position != len(self.prompt) + lane.index - 1 or not self._matches(lane):
            self.counters[kind + '_context_rejected_rows'] += rows
            return 0
        available = min(input_position, self.published_length)
        self.counters[kind + '_eligible_rows'] += rows
        self.counters[kind + '_available_generated_positions'] += rows * max(0, available - len(self.prompt))
        limit = (0 if self.mode == 'off' else min(available, len(self.prompt))
                 if self.mode == 'prompt' else available)
        self.counters[kind + '_read_positions'] += rows * limit
        self.counters[kind + '_read_generated_positions'] += rows * max(0, limit - len(self.prompt))
        return limit

    def read_bound(self, lane, *, input_position):
        """Read-only cache identity; do not count a model read that never ran."""
        if input_position != len(self.prompt) + lane.index - 1 or not self._matches(lane):
            return 0
        available = min(input_position, self.published_length)
        return (0 if self.mode == 'off' else min(available, len(self.prompt))
                if self.mode == 'prompt' else available)

    def commit(self, lane, token, *, cursor_length, pending_parent, stage):
        """Publish only the just-completed, ordered FINAL input (one position)."""
        if stage != self.final_stage or pending_parent is not None:
            raise RuntimeError('FINAL publication requires its materialized FINAL cursor')
        if not self._matches(lane, exact=True):
            raise RuntimeError('FINAL publication input/context/order mismatch')
        expected = len(self.prompt) + lane.index
        if cursor_length != expected or self.published_length != expected - 1:
            raise RuntimeError('FINAL publication cursor/absolute position mismatch')
        start = self.published_length
        self.published_length = expected
        self.completion.append(int(token))
        self.counters['published_generated_inputs'] += 1
        if getattr(lane, 'first_token', None) is not None:
            self.counters['committed_q1_compared'] += 1
            self.counters['committed_q1_matched'] += int(lane.first_token == token)
        return start, expected

    def metrics(self):
        return {'q1_final_prefix_mode': self.MODES.index(self.mode),
                'q1_final_prefix_published_length': self.published_length,
                **{'q1_final_prefix_' + k: v for k, v in self.counters.items()}}


def overlay_reference(indices, indptr, final_slots, limits):
    """Small CPU specification: index substitution only, never a KV/map write."""
    output = list(indices)
    if len(indptr) != len(limits) + 1:
        raise ValueError('one bound per attention row required')
    for row, limit in enumerate(limits):
        if not 0 <= limit <= min(indptr[row + 1] - indptr[row], len(final_slots)):
            raise ValueError('prefix bound exceeds available row/source')
        output[indptr[row]:indptr[row] + limit] = final_slots[:limit]
    return output
