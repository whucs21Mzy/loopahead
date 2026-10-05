from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from raven_validated_output import validated_output


def row(ident, ids, seconds=1.):
    return dict(round=0, prompt_id=ident, output_ids=ids,
                metrics=dict(decode_tokens=len(ids), decode_seconds=seconds,
                             pipeline_cycles=len(ids), recurrent_rows=len(ids)*32,
                             ordinary_core_model_batches=len(ids)*32))


def test_primary_exclusion_is_baseline_defined_not_candidate_cherry_picking():
    cases = [dict(prompt_id=i, eos_token_ids=[99]) for i in range(3)]
    native = [row(0, [1, 2, 3]), row(1, [7]*200)]
    candidate = [row(0, [1, 2, 3], .5), row(1, list(range(200)))]
    result, _ = validated_output(dict(arm='fusion', K=4), candidate, native,
        dict(mean_recurrence=32), cases, parity_exact=True)
    assert result['prompt_ids'] == [0] and result['excluded_prompt_ids'] == [1]
    assert result['tok_s'] == 6. and result['speedup_vs_matched_loopspec'] == 2.
    result, _ = validated_output(dict(arm='fusion', K=4), candidate, native,
        dict(mean_recurrence=32), cases, parity_exact=False)
    assert not result['eligible'] and result['speedup_vs_matched_loopspec'] is None


def test_unmatched_ar_has_no_invented_speedup_and_new_periodic_candidate_fails():
    cases = [dict(prompt_id=0, eos_token_ids=[99])]
    records = [row(0, [1, 2, 3])]
    result, _ = validated_output(dict(arm='sglang', K=4), records, None,
        dict(mean_recurrence=32), cases, parity_exact=None)
    assert result['eligible'] and result['speedup_vs_matched_loopspec'] is None
    candidate = [row(0, [8]*200)]
    result, _ = validated_output(dict(arm='fusion', K=4), candidate, records,
        dict(mean_recurrence=32), cases, parity_exact=False)
    assert result['prompt_ids'] == [0] and not result['eligible']
