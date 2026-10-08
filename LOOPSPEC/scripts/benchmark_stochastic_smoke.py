"""Short actual-model T1 smoke using the previous benchmark's frozen prompts."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil

from benchmark_eight_model_tasks import REPO, stochastic_arm, write_json
from benchmark_chat_exploration import run_one, source_digest
from run_q1_coverage_when_idle import assert_gpu_idle


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--benchmark',default='gsm8k-cot')
    p.add_argument('--gpu',type=int,choices=(7,8,9),required=True)
    p.add_argument('--length',type=int,default=96)
    p.add_argument('--prompts',type=int,default=2)
    p.add_argument('--fusion-only',action='store_true')
    args = p.parse_args()
    source = args.source.resolve()/args.model/args.benchmark
    root = args.root.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError('smoke output must be new')
    root.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((source/'manifest.json').read_text())
    config = manifest['config']
    stem = 'ouro' if config['family'] == 'ouro' else 'raven'
    shutil.copy2(source/f'{stem}_prompts.json',root/f'{stem}_prompts.json')
    arms = [stochastic_arm(spec) for spec in config['arms']]
    if args.fusion_only:
        arms = [spec for spec in arms if spec['arm'] == 'fusion']
    write_json(root/'manifest.json',dict(source=str(source),config=config,
        arms=arms,length=args.length,temperature=1.0,prompts=args.prompts,
        source_digest=source_digest()))
    outputs, statuses = {}, []
    with (REPO/'results'/f'.benchmark_gpu{args.gpu}.lock').open('a') as handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        for spec in arms:
            assert_gpu_idle(args.gpu,allowed_gpus=(7,8,9))
            status, rows = run_one(root,args.gpu,config['family'],spec,'smoke',1,
                list(range(args.prompts)),args.length)
            statuses.append(status)
            outputs[spec['name']] = rows
            write_json(root/f'{spec["name"]}_outputs.json',rows)
            if status['state'] != 'complete' or not status['records_complete']:
                raise RuntimeError(f'{spec["name"]} smoke failed; inspect server log')
    write_json(root/'summary.json',dict(statuses=statuses,outputs=outputs,
        note='T1 independent samples; same-seed ID equality not required'))


if __name__ == '__main__':
    main()
