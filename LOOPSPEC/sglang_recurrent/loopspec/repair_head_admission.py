"""Input-specific repair lead and measured marginal *core* cost.

All predictions here are scheduling estimates. Only ordered FINAL and the
normal role/KV checks authorize tokens. Admission may defer UNSTARTED extra
repair leaves; it never parks a row with computed hidden/KV or the main path.
Cost profiles are collected separately, not by synchronizing the hot path.
"""
from collections import Counter, deque
from dataclasses import dataclass
from math import ceil, isfinite

from .tree_cost_admission import context_bucket


@dataclass(frozen=True)
class HeadLead:
    lead: int
    warm: int
    cold: int
    barrier: int
    protected: bool
    reason: str


def specific_head_lead(parent, plan, rows, *, stages, step, committed, q2_tokens):
    """Compare this complete input with its earliest ordinary substitute.

    Parent/ancestor FINAL is a submission barrier, NOT extra credit. A q2
    agreement anywhere upstream is not a FINAL proof. Protection is limited
    to the current exposed head or a q2-confirmed, complete-prefix boundary;
    all other heads continue using the FINAL-settled class calibration.
    """
    if (stages < step or step < 1 or stages % step or parent.index < committed
            or not parent.context or parent.context[-1] != parent.token):
        raise ValueError('invalid specific repair head/schedule')
    by_branch = {row.branch: row for row in rows}
    # A second exact copy cannot provide irreplaceable leading progress.
    matches = [r for r in rows if r.parent_branch == parent.branch
        and r.index == parent.index + 1 and r.token == plan.token
        and tuple(r.context) == tuple(parent.context) + (plan.token,)]
    if matches:
        best = max(matches, key=lambda r: r.stage)
        wait = ceil(max(0, stages - best.stage) / step)
        return HeadLead(0, wait, wait, 0, False, 'exact_substitute')
    current, seen, barrier, confirmed = parent, set(), 0, True
    while current is not None:
        if current.branch in seen:
            raise RuntimeError('cyclic specific repair ancestry')
        seen.add(current.branch)
        if not 0 <= current.stage <= stages:
            raise ValueError('specific repair stage exceeds target schedule')
        barrier = max(barrier, ceil((stages-current.stage)/step))
        owner = by_branch.get(current.parent_branch)
        if owner is None:
            if current.index != committed:
                return HeadLead(0, barrier, barrier, barrier, False, 'frontier_missing')
            break
        if (current.index != owner.index + 1
                or tuple(current.context) != tuple(owner.context) + (current.token,)):
            raise RuntimeError('specific repair ancestor full prefix changed')
        confirmed = confirmed and q2_tokens.get(owner.branch) == current.token
        current = owner
    warm = max(plan.warm_cycles, barrier)
    cold = max(plan.cold_cycles, barrier)
    lead = max(0, cold-warm)
    exposed = parent.index == committed and not parent.q1_repair_dormant
    q2_boundary = confirmed and q2_tokens.get(parent.branch) == plan.token
    # A tail has a conditional head-selection barrier. Only protect a tail
    # if that entire ancestor chain already has matching own-context q2.
    conditional_tail = parent.q1_repair_dormant and confirmed
    protected = lead >= 1 and (exposed or q2_boundary or conditional_tail)
    reason = ('ancestor_barrier' if not lead else 'exposed_unique' if exposed
              else 'q2_unique' if q2_boundary else 'conditional_tail_unique'
              if conditional_tail else 'unconfirmed_ancestors')
    return HeadLead(lead, warm, cold, barrier, protected, reason)


class RepairMarginalCosts:
    """Exact layout lookup; unseen widths/buckets never use interpolation."""
    def __init__(self, profile, *, identity):
        if profile.get('schema') != 'repair_marginal_core_v1':
            raise ValueError('unknown repair marginal cost schema')
        for key, value in identity.items():
            if profile.get('identity', {}).get(key) != value:
                raise ValueError('repair marginal cost identity mismatch: ' + key)
        self.table = {}
        for row in profile['costs']:
            key = row['kind'], row['normal_without'], row['tree'], row['prefix_upper']
            if (key in self.table or key[0] not in ('ordinary', 'joint')
                    or any(type(v) is not int or v < 0 for v in key[1:])
                    or key[1] < 1 or context_bucket(key[3]) != key[3]
                    or (key[0] == 'ordinary') != (key[2] == 0)
                    or not row.get('live_state_restored_exact') or row.get('rounds', 0) < 3
                    or not row.get('private_full_matches_native')
                    or row.get('samples_per_round', 0) < 3):
                raise ValueError('invalid/duplicate/unrestored marginal cost cell')
            small, full = row['without_ms'], row['with_ms']
            if (len(small) != row['rounds'] or len(full) != row['rounds']
                    or any(not isfinite(v) or v <= 0 for v in [*small, *full])):
                raise ValueError('finite positive paired marginal GPU costs required')
            self.table[key] = (min(small), max(0., max(b-a for a,b in zip(small,full))))

    def lookup(self, *, normal, tree, prefix):
        return self.table.get(('joint' if tree else 'ordinary', normal-1, tree, context_bucket(prefix)))


class RepairHeadAdmission:
    def __init__(self, *, mode, stages, step, costs=None, margin=.10, probe_interval=8, keep_records=False):
        if (mode not in ('audit', 'lead', 'net') or step < 1 or stages <= step
                or stages % step or not isfinite(margin) or margin < 0
                or type(probe_interval) is not int or probe_interval < 1
                or (mode == 'net' and costs is None)):
            raise ValueError('invalid specific repair head admission')
        self.mode, self.S, self.K, self.costs = mode, stages, step, costs
        self.margin, self.interval = margin, probe_interval
        self.counts, self.probes, self.inputs = Counter(), {}, {}
        self.selected_inputs = {}
        self.records = deque(maxlen=256) if keep_records else None

    def evaluate(self, parent, plan, rows, *, committed, q2_tokens):
        lead = specific_head_lead(parent, plan, rows, stages=self.S, step=self.K,
            committed=committed, q2_tokens=q2_tokens)
        self.counts['checked'] += 1
        self.counts[lead.reason] += 1
        self.counts['protected'] += lead.protected
        return lead

    def born(self, lane, lead):
        self.inputs[lane.branch] = (lane.index, lane.token, tuple(lane.context), lane.parent_branch, lead)

    def defer(self, lane, *, lead, score, group, gain, normal, tree, prefix, supported):
        old = self.inputs.get(lane.branch)
        if old is None:
            return False
        if old[:4] != (lane.index, lane.token, tuple(lane.context), lane.parent_branch):
            raise RuntimeError('specific repair receipt changed its complete input')
        self.counts['batch_checks'] += 1
        if not supported:
            self.counts['unsupported_layout'] += 1
            return False
        measured = None if self.costs is None else self.costs.lookup(normal=normal,tree=tree,prefix=prefix)
        if measured is None:
            self.counts['unknown_cost'] += 1
            return False
        self.counts['measured_cost'] += 1
        base_ms, delta_ms = measured
        # Remaining paid roles are a conservative scheduling cost, not an
        # observed wall-time counterfactual. CPU staging/pre/post are excluded.
        paid = (group['paid_core_steps']/self.K if group['settled'] else 0)
        paid_cycles = (paid + gain.prior*(self.S//self.K))/(group['settled'] + gain.prior)
        cost = delta_ms * max(1., paid_cycles)
        benefit = max(0., score) * base_ms
        self.counts['benefit_us'] += round(1000*benefit)
        self.counts['marginal_cost_us'] += round(1000*cost)
        if benefit > (1+self.margin)*cost:
            self.counts['net_positive'] += 1
            return False
        self.counts['would_defer'] += 1
        key = lane.branch
        if key not in self.probes:
            self.counts['negative_inputs'] += 1
            self.probes[key] = self.counts['negative_inputs'] % self.interval == 0
        if self.probes[key]:
            self.counts['probe'] += 1
            return False
        self.counts['deferred' if self.mode == 'net' else 'audit_only'] += 1
        return self.mode == 'net'

    def retain(self, rows):
        alive = {r.branch for r in rows}
        self.inputs = {b:v for b,v in self.inputs.items() if b in alive}
        self.probes = {b:v for b,v in self.probes.items() if b in alive}
        self.selected_inputs = {b:v for b,v in self.selected_inputs.items() if b in alive}

    def selected(self,parent,lane,*,cycle):
        old = self.inputs.get(lane.branch)
        if old is None:
            return
        if old[:4] != (lane.index,lane.token,tuple(lane.context),lane.parent_branch):
            raise RuntimeError('specific repair selected a different full input')
        rejection = parent.first_token is not None and lane.token != parent.first_token
        self.counts['selected'] += 1
        self.counts['ordered_rejection_head_selected'] += rejection
        self.counts['protected_selected'] += old[4].protected
        self.selected_inputs[lane.branch] = dict(parent_index=parent.index,
            parent_context=list(parent.context) if self.records is not None else None,
            selected_cycle=cycle,ordered_rejection=bool(rejection),selected_stage=lane.stage)

    def finalized(self,lane,receipt,*,cycle):
        old = self.inputs.get(lane.branch)
        chosen = self.selected_inputs.pop(lane.branch,None)
        if old is None or chosen is None or receipt is None or receipt.baseline_wait is None:
            return
        wait = cycle-chosen['selected_cycle']
        saved = max(0,receipt.baseline_wait-wait)
        self.counts['final_used'] += 1
        self.counts['protected_final_used'] += old[4].protected
        self.counts['protected_saved_cycles_proxy'] += saved*old[4].protected
        self.counts['actual_wait_cycles'] += wait
        if self.records is not None:
            self.records.append(dict(branch=lane.branch,index=lane.index,token=lane.token,
                protection_reason=old[4].reason,protected=old[4].protected,
                estimated_lead=old[4].lead,baseline_wait=receipt.baseline_wait,
                actual_wait=wait,saved_cycles_proxy=saved,final_cycle=cycle,**chosen))

    def metrics(self):
        result = {'ordinary_repair_head_'+k:v for k,v in self.counts.items()}
        if self.records is not None:
            result['ordinary_repair_head_records'] = list(self.records)
        return result
