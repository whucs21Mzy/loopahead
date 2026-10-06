"""FINAL-boundary successor selection and bounded critical-path accounting.

Only an ordered parent FINAL supplies the successor token. Progress selection
may retain an already computed, exact-context ordinary lane; it cannot invent
hidden/KV, skip recurrence, select speculative finals or accept another token.
The ledger has no tensors, GPU reads, forwards or per-cycle file writes.
"""
from collections import Counter


def matching_successors(parent, token, rows):
    expected = tuple(parent.context) + (int(token),)
    return tuple(row for row in rows if row.parent_branch == parent.branch
        and row.index == parent.index + 1 and row.token == int(token)
        and tuple(row.context) == expected)


def state_consumer_allowed(lane, *, policy, committed_index, committed_context,
                           second_stage):
    """FINAL root is authoritative; q2 is merely a restricted work admission."""
    if policy not in ('all', 'final', 'q2_final'):
        raise ValueError('q1 state consumers must be all/final/q2_final')
    if policy == 'all':
        return True
    if lane.index == committed_index and tuple(lane.context) == tuple(committed_context):
        return True
    return policy == 'q2_final' and second_stage is not None and lane.origin_stage == second_stage


class OuroFinalCritical:
    def __init__(self, *, stages, step_size, mode='audit', keep_records=False, limit=256):
        if mode not in ('audit', 'progress') or min(stages, step_size, limit) < 1 or stages % step_size:
            raise ValueError('invalid Ouro FINAL critical-path policy')
        self.stages, self.step, self.mode = stages, step_size, mode
        self.records = [] if keep_records else None
        self.limit, self.counts, self.hist = limit, Counter(), Counter()
        self.pending = {}

    def choose(self, parent, token, default, rows, final_ready, valid):
        if self.mode != 'progress':
            return default
        matches = matching_successors(parent, token, rows)
        best = default
        # Preserve the default's deterministic precedence on equal progress.
        def progress(row):
            return self.stages if row.branch in final_ready else row.stage
        for row in matches:
            if row is best or best is not None and progress(row) <= progress(best):
                continue
            if not valid(row, parent, row.branch in final_ready):
                self.counts['candidate_role_fallbacks'] += 1
                continue
            best = row
        if best is not None and best is not default:
            self.counts['progress_selections'] += 1
            self.counts['preserved_steps'] += progress(best) - (progress(default) if default is not None else 0)
        return best

    def selected(self, parent, result, selected, rows, *, final_ready, cycle, cache=None):
        if (selected.parent_branch != parent.branch or selected.index != parent.index + 1
                or selected.context != parent.context + (int(result.prediction),)
                or selected.token != int(result.prediction)):
            raise RuntimeError('FINAL critical successor identity differs from ordered parent prediction')
        ready = selected.branch in final_ready
        stage = self.stages if ready else selected.stage
        if not 0 <= stage <= self.stages or stage % self.step:
            raise RuntimeError('FINAL critical successor stage is outside the schedule')
        first = parent.first_token
        kind = ('q1' if first == result.prediction else
                'q2' if parent.second_token == result.prediction else 'fallback')
        parent_topk = tuple(getattr(parent, 'q1_topk', ()))
        q1_rank = parent_topk.index(result.prediction) + 1 if result.prediction in parent_topk else 0
        if parent_topk:
            self.hist[kind + '_parent_q1_rank_' + str(q1_rank)] += 1
            if stage == 0:
                self.hist['cold_parent_q1_rank_' + str(q1_rank)] += 1
        matches = matching_successors(parent, result.prediction, rows)
        best_stage = max((self.stages if r.branch in final_ready else r.stage for r in matches), default=stage)
        entry = None if cache is None else cache.entries.get(tuple(selected.context))
        cached = bool(entry is not None and entry.input_index == selected.index)
        self.counts['selections'] += 1
        self.counts[kind + '_selections'] += 1
        self.counts['final_ready'] += ready
        self.counts['cold_selections'] += stage == 0
        self.counts[kind + '_cold'] += stage == 0
        self.counts['same_context_candidates'] += len(matches)
        self.counts['higher_progress_opportunities'] += best_stage > stage
        self.counts['cache_present'] += cached
        self.counts['cache_present_cold'] += cached and stage == 0
        self.hist['selected_stage_' + str(stage)] += 1
        sample = dict(branch=selected.branch, index=selected.index, kind=kind,
            selected_cycle=cycle, selected_stage=stage, estimated_wait=(self.stages-stage)//self.step,
            higher_stage=best_stage, same_context_candidates=len(matches),
            parent_q1_rank=q1_rank if parent_topk else None,
            cache_present=cached, child_q1=selected.first_token, child_q2=selected.second_token,
            final_cycle=None, actual_wait=None)
        # Full context is retained only for the active, immutable receipt.
        self.pending[selected.branch] = (selected.index, tuple(selected.context), sample)
        if self.records is not None and len(self.records) < self.limit:
            self.records.append(sample)

    def committed(self, lane, *, cycle):
        receipt = self.pending.pop(lane.branch, None)
        if receipt is None:
            return
        index, context, sample = receipt
        if (lane.index, tuple(lane.context)) != (index, context):
            raise RuntimeError('FINAL critical root changed its complete input identity')
        wait = cycle - sample['selected_cycle']
        if wait < 0:
            raise RuntimeError('FINAL critical root committed before selection')
        sample.update(final_cycle=cycle, actual_wait=wait)
        self.counts['completed_roots'] += 1
        self.counts['wait_cycles'] += wait
        self.counts[sample['kind'] + '_wait_cycles'] += wait
        self.counts['estimated_wait_cycles'] += sample['estimated_wait']
        self.hist['actual_wait_' + str(wait)] += 1

    def retain(self, lanes):
        alive = {row.branch for row in lanes}
        for branch in tuple(self.pending):
            if branch not in alive:
                del self.pending[branch]
                self.counts['censored_roots'] += 1

    def metrics(self):
        names = ('selections', 'q1_selections', 'q2_selections', 'fallback_selections',
            'final_ready', 'cold_selections', 'q1_cold', 'q2_cold', 'fallback_cold',
            'same_context_candidates', 'higher_progress_opportunities', 'cache_present',
            'cache_present_cold', 'progress_selections', 'preserved_steps',
            'candidate_role_fallbacks', 'completed_roots', 'wait_cycles',
            'q1_wait_cycles', 'q2_wait_cycles', 'fallback_wait_cycles',
            'estimated_wait_cycles', 'censored_roots')
        result = {'ouro_final_critical_' + name:self.counts[name] for name in names}
        result['ouro_final_critical_unsettled'] = len(self.pending)
        result['ouro_final_critical_histogram'] = dict(self.hist)
        if self.records is not None:
            result['ouro_final_critical_records'] = self.records
        return result
