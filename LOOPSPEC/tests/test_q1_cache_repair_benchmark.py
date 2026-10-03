"""Freeze all repair validation knobs; CLI dry-run must never touch GPUs."""
import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
bench = importlib.import_module('benchmark_q1_cache_repair')
shared = importlib.import_module('benchmark_q1_tail_sources')


def test_repair_arms_keep_graphs_schedule_and_candidate_structure_fixed():
    choices = bench.arms()
    assert [row['name'] for row in choices] == [
        'loopspec', 'tree_repaired', 'future_accepted', 'future_all', 'bonus_waitjoin_repaired']
    for row in choices:
        assert (row['K'], row['nodes'], row['depth'], row['gate'], row['warmup']) == (8, 16, 14, 2, 32)
    for row in choices[1:]:
        assert row['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '1,4,16'
        assert row['env']['LOOPSPEC_Q1_TREE_TAIL_BRIDGE_NODES'] == '0'
    assert all(row['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0' for row in choices[1:4])
    assert choices[-1]['env']['LOOPSPEC_Q1_TREE_BONUS_JOIN_Q2'] == 'wait'
    assert choices[-1]['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '1'


def test_repair_dryrun_uses_own_family_and_fresh_reference(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs): pytest.fail('dryrun attempted a model run')
    monkeypatch.setattr(shared, 'run_one', forbidden)
    root = tmp_path / 'repair'
    bench.main(['--root', str(root), '--gpu', '8', '--dry-run', '--reverse',
                '--arms', 'tree_repaired,future_all', '--require-idle-before-arm'])
    rows = json.loads((root / 'dry_run_commands.json').read_text())
    assert [row['name'] for row in rows] == ['loopspec', 'future_all', 'tree_repaired']
    assert all('--respect-eos' in row['command'] for row in rows)
    assert all('raven_cache_repair_K8' in ' '.join(row['command']) for row in rows)
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['fresh_same_card_reference'] and manifest['normal_eos']
    assert manifest['scope'] == 'future pruning and cached q1 root publication repair'
    assert manifest['strict_source_digest']
