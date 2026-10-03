"""Opt-in exception-only ancestry dump for bounded correctness diagnostics.

Add this directory to PYTHONPATH and set TREE_ANCESTRY_DUMP. No profiling,
tensor reads, extra forward passes, or changes to ancestry decisions.
Diagnostic timings must not be used for performance comparisons.
"""
import os

if os.environ.get('TREE_ANCESTRY_DUMP'):
    import json
    from pathlib import Path
    from sglang_recurrent.loopspec import tree_survival

    original = tree_survival.ancestor_evidence

    def diagnostic_ancestor(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except RuntimeError as error:
            tb = error.__traceback__
            while tb is not None:
                if tb.tb_frame.f_code.co_name == 'ancestor_evidence':
                    local = tb.tb_frame.f_locals
                    rows = {}
                    for label in ('root', 'child', 'parent'):
                        lane = local.get(label)
                        if lane is not None:
                            rows[label] = {key: getattr(lane, key, None) for key in
                                ('branch', 'parent_branch', 'index', 'token', 'stage', 'origin_stage',
                                 'first_token', 'second_token', 'context')}
                    rows['committed_length'] = local.get('committed_length')
                    rows['second_stage'] = local.get('second_stage')
                    rows['error'] = str(error)
                    Path(os.environ['TREE_ANCESTRY_DUMP']).write_text(json.dumps(rows, indent=2))
                    break
                tb = tb.tb_next
            raise

    tree_survival.ancestor_evidence = diagnostic_ancestor
