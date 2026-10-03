"""CPU-only census of final results already returned by ordinary DECODE.

No forward calls, tensor reads, lane mutation, KV publication or token
authorization. The normal pipeline already drains the selected ready ancestry.
This measures whether another result cache could remove any additional wait.
"""
import json
from collections import Counter
from pathlib import Path
from uuid import uuid4


def ready_final_window(finals, following, index, context):
    """Mirror ordinary deterministic child selection, with full identity checks.

    Following rows take precedence just as in pipeline.py. Do not choose a
    completed sibling instead of that selected live row to inflate opportunities.
    Results have already passed the executor's ordinary readback/verification.
    """
    pending = sorted(finals, key=lambda item: item[0].index)
    roots = [item for item in pending if item[0].index == index and item[0].context == context]
    if not roots:
        return (), None
    lane, result = roots[0]
    ready = []
    while True:
        ready.append(lane.branch)
        pending = [item for item in pending if item[0] is not lane]
        expected = lane.context + (result.prediction,)
        # Preserve normal selection order, then validate its entire identity.
        selected = next((child for child in (*following, *(item[0] for item in pending))
                         if child.parent_branch == lane.branch
                         and child.token == result.prediction
                         and child.origin_stage == result.accepted_stage), None)
        if (selected is None or selected.index != lane.index + 1
                or selected.context != expected):
            return tuple(ready), None
        final = next((item for item in pending if item[0] is selected), None)
        if final is None:
            return tuple(ready), selected
        lane, result = final


class OrdinaryFinalReuseAudit:
    """Bounded per-request ledger; output only after generation, never per cycle."""
    def __init__(self, stages, stride, directory=None, sample_limit=128):
        if stages <= 0 or stride <= 0 or stages % stride:
            raise ValueError("invalid ordinary final audit schedule")
        self.stages, self.stride = stages, stride
        self.directory, self.sample_limit = directory, sample_limit
        self.counts = Counter()
        self.widths, self.gaps, self.samples = Counter(), Counter(), []
        self.current = None
        self.saved = False

    def observe(self, cycle, finals, following, held, index, context):
        ready, successor = ready_final_window(finals, following, index, context)
        self.counts['cycles'] += 1
        self.counts['final_cycles'] += bool(finals)
        self.counts['final_rows'] += len(finals)
        self.counts['ready_tokens'] += len(ready)
        self.counts['multi_ready_cycles'] += len(ready) > 1
        self.counts['held_final_rows'] += sum(lane.stage == self.stages - self.stride for lane in held)
        self.widths[len(ready)] += 1
        if successor is not None:
            remaining = (self.stages - successor.stage + self.stride - 1) // self.stride
            self.gaps[remaining] += 1
            self.counts['next_wait_cycles'] += remaining
            self.counts['next_wait_samples'] += 1
        self.current = {'cycle': cycle, 'index': index, 'final_rows': len(finals),
                        'ready_branches': list(ready), 'committed': 0,
                        'next_index': None if successor is None else successor.index,
                        'next_stage': None if successor is None else successor.stage}
        if finals and len(self.samples) < self.sample_limit:
            self.samples.append(self.current)

    def committed(self):
        self.counts['committed_tokens'] += 1
        if self.current is not None:
            self.counts['extra_committed_tokens'] += self.current['committed'] > 0
            self.current['committed'] += 1

    def metrics(self, output_tokens):
        if self.directory and not self.saved:
            directory = Path(self.directory)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / (uuid4().hex + '.json')).write_text(json.dumps({
                'output_tokens': output_tokens, 'stages': self.stages, 'stride': self.stride,
                'counts': dict(self.counts), 'ready_widths': dict(self.widths),
                'next_wait_cycles': dict(self.gaps), 'samples': self.samples,
            }, indent=2) + '\n')
            self.saved = True
        names = ('cycles', 'final_cycles', 'final_rows', 'ready_tokens', 'multi_ready_cycles',
                 'held_final_rows', 'next_wait_cycles', 'next_wait_samples',
                 'committed_tokens', 'extra_committed_tokens')
        return {'raven_ordinary_final_' + name: self.counts[name] for name in names}
