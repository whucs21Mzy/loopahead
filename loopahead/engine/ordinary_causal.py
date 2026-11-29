"""Same-stage ordinary DECODE chains; no TARGET_VERIFY or private state."""
from types import SimpleNamespace
import os


def configure_ouro_causal_defaults(config, args):
    """Resolve the supported Ouro tree default before any graph is captured.

    Explicit WIDE=0 retains the old scheduler. Native LoopAhead, Raven and
    independent block/q2-tree experiments must not inherit the new default.
    Stochastic trees require explicit opt-in and owned proposal distributions.
    """
    if (getattr(config, 'model_type', None) == 'ouro'
            and getattr(args, 'draft_q1_tree_nodes', 0)
            and getattr(args, 'recurrent_step_size', None) == 1
            and not getattr(args, 'shallow_verify_consume', False)
            and not getattr(args, 'shallow_verify_size', 0)
            and not getattr(args, 'draft_q2_tree_prefetch', False)
            and os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_CAUSAL_WIDE', '0') != '1'):
        os.environ.setdefault('LOOPAHEAD_OURO_ORDINARY_CAUSAL_WIDE', '1')
        if os.environ['LOOPAHEAD_OURO_ORDINARY_CAUSAL_WIDE'] == '1':
            os.environ.setdefault('LOOPAHEAD_OURO_ORDINARY_CAUSAL_START', 'always')
            os.environ.setdefault('LOOPAHEAD_OURO_ORDINARY_CAUSAL_BIRTHS', 'full')


def ordinary_causal_enabled():
    return (os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_CAUSAL_WIDE', '0') == '1'
            or os.environ.get('LOOPAHEAD_OURO_ORDINARY_CAUSAL_WIDE', '0') == '1')


def ordinary_causal_option(name, default):
    family = 'OURO' if os.environ.get('LOOPAHEAD_OURO_ORDINARY_CAUSAL_WIDE', '0') == '1' else 'RAVEN'
    return os.environ.get(f'LOOPAHEAD_{family}_ORDINARY_CAUSAL_{name}', default)


def configure_block_pipeline_runtime(executor, *, tree, cache_only, sampling,
                                     incompatible=False, value=None):
    """Ablate scheduling, not q1 verification, kernels or captured arenas.

    Call after feature validation/allocation, before the first decode cycle.
    Optional q1 caches, repair policies and cost admission retain their setup;
    the existing serial scheduler decides which of them has a live consumer.
    The off arm uses one ordinary proposal lane per position, not a new target
    path or an unverified multi-token commit. Default preserves all behavior.
    """
    value = os.environ.get('LOOPAHEAD_Q1_TREE_BLOCK_PIPELINE', '1') if value is None else value
    if value not in ('0', '1'):
        raise ValueError('q1 block pipeline ablation must be 0 or 1')
    executor.ordinary_causal_block_pipeline_enabled = value == '1'
    if value == '0':
        if (not tree or not cache_only or sampling or incompatible
                or not executor.ordinary_causal_wide or not executor.ordinary_causal_active):
            raise ValueError('block pipeline ablation requires greedy cache-only q1 trees '
                             'with always-active ordinary arenas, no target/private/rollout paths')
        executor.ordinary_causal_active = False


def validate_ouro_causal(*, family, step_size, tree, block, sampling,
                         pre_attention, post_attention, q2_tree, start, stochastic_tree=False):
    """First Ouro port: existing q1 core-0 cache, never a private block task.

    Loop count is deliberately unrestricted. The fused q1 graph still only
    covers K=1; accepting K>1 would mislabel a partial state as a q1 endpoint.
    'off' captures exactly the same wide arenas for a serial scheduling control.
    """
    if (family != 'ouro' or step_size != 1 or not tree or block or sampling and not stochastic_tree
            or pre_attention or post_attention or q2_tree or start not in ('always', 'off')):
        raise ValueError('Ouro causal wavefront requires greedy or explicitly supported stochastic K1 q1 trees, attention-free pre/post, '
                         'no independent block/q2-tree; start must be always or off')


def cached_birth_budget(value, available):
    """Full means the existing verified cache, never speculative new nodes."""
    if available < 0:
        raise ValueError('negative cached q1 node count')
    if value == 'full':
        return available
    budget = int(value)
    if budget < 1:
        raise ValueError('ordinary causal birth budget must be positive or full')
    return min(budget, available)


def equal_stage_edge(parent, child, proposal_stage):
    return (parent.stage == child.stage > proposal_stage
            and parent.state is not None and child.state is not None
            and child.parent_branch == parent.branch
            and child.index == parent.index + 1
            and child.origin_stage == proposal_stage
            and (parent.first_token == child.token
                 or getattr(child, 'q1_repair_computed_causal', False))
            and child.context == parent.context + (child.token,))


def causal_stage_ready(lane, by_branch, parents, proposal_stage, suspended=()):
    """Equal-stage chains need every ancestor in the actual ordinary batch."""
    current = lane
    ancestor = parents.get(lane.branch)
    same_path = True
    while ancestor is not None:
        parent = by_branch.get(ancestor)
        if parent is not None and parent.stage < lane.stage:
            return False
        same_path = (same_path and parent is not None and current is not None
                     and parent.branch not in suspended
                     and equal_stage_edge(parent, current, proposal_stage))
        if parent is not None and parent.stage == lane.stage and not same_path:
            return False
        current = parent
        ancestor = parents.get(ancestor)
    return True


def causal_cursor_views(manager, role, stages, branches, parents, positions):
    """Virtual prefix lengths refer only to same-role/stage batch ancestors.

    Negative upload source -(row+1) refers to an ancestor batch row. Real
    cursor parents remain physical request rows. Never change slot ownership.
    The captured mapping kernel resolves the chain from immutable base maps
    and the batch's reserved slots, without reading another CTA's writes.
    """
    width = len(branches)
    if any(len(x) != width for x in (stages, parents, positions)):
        raise ValueError('causal cursor row count mismatch')
    keys = {(stage, branch): row for row, (stage, branch) in enumerate(zip(stages, branches))}
    if len(keys) != width or len(set(branches)) != width:
        raise ValueError('duplicate causal role/stage branch')
    cursors, views, visiting = {}, {}, set()

    def visit(row):
        if row in views:
            return
        if row in visiting:
            raise ValueError('causal batch ancestry cycle')
        visiting.add(row)
        parent_row = keys.get((stages[row], parents[row]))
        if parent_row is not None:
            visit(parent_row)
            if positions[row] != positions[parent_row] + 1:
                raise ValueError('causal batch parent position mismatch')
        cursor = manager.get_or_create_cursors(role, [stages[row]], [branches[row]], [parents[row]])[0]
        expected = positions[row]
        if cursor.seq_len != expected:
            if (parent_row is None or cursor.owned_kv_slots
                    or cursor.pending_parent_req_pool_idx is None
                    or cursor.seq_len != cursors[parent_row].seq_len):
                raise RuntimeError('ordinary causal cursor has a stale/incomplete prefix')
            cursor.seq_len = expected
        cursors[row] = cursor
        views[row] = SimpleNamespace(req_pool_idx=cursor.req_pool_idx, seq_len=expected,
            pending_parent_req_pool_idx=(-(parent_row + 1) if parent_row is not None
                                         else cursor.pending_parent_req_pool_idx))
        visiting.remove(row)

    for row in range(width):
        visit(row)
    return [cursors[row] for row in range(width)], [views[row] for row in range(width)]
