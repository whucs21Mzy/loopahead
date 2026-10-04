"""Fresh original/optimized LoopSpec controls, fixed-budget Ouro core/chain A/B.

Official chat, normal EOS, complete output IDs/text and separate capped/EOS
strata. RoPE is a generic speedup: do not attribute it to the tree algorithm.
"""
import argparse
import json
from pathlib import Path

from benchmark_ouro_joint_core import arms as core_arms, main as core_main
from benchmark_ouro_projection import export_outputs


def arms(root):
    choices = {s['name']:s for s in core_arms()}
    base = choices['joint_joined']
    def faster(name, *, io=False, depth=6):
        return {**base, 'name':name, 'depth':depth, 'env':{**base['env'],
            'LOOPSPEC_OURO_FUSED_ROPE':'1',
            'LOOPSPEC_OURO_JOINT_Q1_INLINE_PRE':str(int(io)),
            'LOOPSPEC_OURO_JOINT_Q1_INLINE_POST':str(int(io))}}
    return [choices['loopspec'],
        {**choices['loopspec'],'name':'loopspec_rope','env':{**choices['loopspec']['env'],
            'LOOPSPEC_OURO_FUSED_ROPE':'1'}}, base, faster('joint_rope'),
        faster('joint_rope_io',io=True), faster('joint_rope_d10',io=True,depth=10),
        faster('joint_rope_d14',io=True,depth=14),
        {**base,'name':'joint_rope_probe','env':{**base['env'],
            'LOOPSPEC_OURO_ROPE_CORE_PROBE_DIR':str(root.resolve()/'rope_probe')}}]


def finalize(root):
    export_outputs(root, require_parity=False, diagnostic_arm='joint_rope_probe')
    records=json.loads((root/'model_outputs.json').read_text())
    reports=json.loads((root/'summary.json').read_text())
    refs={arm:{(r['round'],r['prompt_id']):r for r in records if r['arm']==arm}
          for arm in ('loopspec','loopspec_rope','joint_joined','joint_rope_io')}
    rows=[]
    for report in reports:
        arm=report['name']
        values=[r for r in records if r['arm']==arm]
        parity={name:bool(reference and values) and all((r['round'],r['prompt_id']) in reference
            and r['output_ids']==reference[(r['round'],r['prompt_id'])]['output_ids']
            and r['prompt_token_ids']==reference[(r['round'],r['prompt_id'])]['prompt_token_ids']
            for r in values) for name,reference in refs.items()}
        strata={}
        for key,subset in [('all',values),('natural_eos',[r for r in values if r['finish_reason'].get('type')=='stop']),
                           ('length_limited',[r for r in values if r['finish_reason'].get('type')=='length'])]:
            tokens=sum(r['metrics']['decode_tokens'] for r in subset)
            seconds=sum(r['metrics']['decode_seconds'] for r in subset)
            strata[key]=dict(requests=len(subset),tokens=tokens,seconds=seconds,
                tok_s=tokens/seconds if seconds else None,
                cycles=sum(r['metrics']['pipeline_cycles'] for r in subset))
        rows.append(dict(name=arm,diagnostic_only=arm=='joint_rope_probe',strata=strata,
            exact_ids=parity,work=report.get('work'),joint_core=report.get('joint_core'),
            actual_core_batches=report.get('actual_core_model_batches')))
        # These interventions are intended to preserve the current trajectory;
        # depth changes are separate algorithmic arms, never an exactness claim.
        if arm=='loopspec_rope' and refs['loopspec'] and not parity['loopspec']:
            raise RuntimeError('fused RoPE changed native LoopSpec IDs')
        if arm in ('joint_rope','joint_rope_io','joint_rope_probe') and refs['joint_joined'] and not parity['joint_joined']:
            raise RuntimeError('RoPE/inline IO changed joined IDs')
        if arm=='loopspec_rope_kv' and refs['loopspec_rope'] and not parity['loopspec_rope']:
            raise RuntimeError('fused KV store changed LoopSpec IDs')
        if arm=='joint_rope_kv' and refs['joint_rope_io'] and not parity['joint_rope_io']:
            raise RuntimeError('fused KV store changed joined IDs')
    (root/'core_gain_summary.json').write_text(json.dumps(rows,indent=2))


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    args,_=parser.parse_known_args()
    try: core_main(arm_builder=lambda:arms(args.root))
    finally:
        if (args.root/'summary.json').exists(): finalize(args.root)


if __name__=='__main__': main()
