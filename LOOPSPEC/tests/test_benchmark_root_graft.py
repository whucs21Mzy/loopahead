from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_raven_root_graft import arms, FLAG


def test_same_graphs_and_source_memory_only_candidate_allocation_changes():
    for timing in (True, False):
        specs = {s['name']: s for s in arms(timing_only=timing)}
        base = specs['witness_shadow']
        for name, mode in (('root_cover', 'cover'), ('root_repair', 'repair'), ('root_novel', 'novel')):
            s = specs[name]
            assert s['nodes'] == 8 and s['depth'] == 6 and s['K'] == 8
            assert {k: v for k, v in s.items() if k not in ('name', 'env')} == {
                k: v for k, v in base.items() if k not in ('name', 'env')}
            assert {k: v for k, v in s['env'].items() if k != FLAG} == {
                k: v for k, v in base['env'].items() if k != FLAG}
            assert s['env'][FLAG] == mode
            assert s['env']['LOOPSPEC_Q1_TREE_CONTEXT_WITNESS'] == 'shadow'
            assert s['env']['LOOPSPEC_Q1_TREE_FRONTIER_LEDGER'] == '0'
