"""Opt-in complete Raven q1-tree/q2/final pipeline with strict block admission.

    .venv/bin/python scripts/serve_raven_cost_pipeline.py --gpu 6 --profile wide --dry-run

Select one schedule at server startup; no unsafe per-request/midstream switching.
"""
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sglang_recurrent.loopspec.raven_cost_profile import raven_cost_schedule


def launch_configuration(model: Path, gpu: int, profile: str, port: int):
    config = json.loads((model / 'config.json').read_text())
    if config.get('model_type') != 'huginn_raven':
        raise ValueError('cost pipeline launcher requires a local Raven checkpoint')
    stages = int(config['mean_recurrence'])
    stride, second = raven_cost_schedule(stages, profile)
    command = [str(REPO / '.venv/bin/python'), '-m', 'sglang_recurrent.server',
        '--model-path', str(model), '--loopspec', '--first', str(stride),
        '--port', str(port), '--host', '127.0.0.1', '--random-seed', '0',
        '--attention-backend', 'triton',
        '--dtype', 'bfloat16', '--trust-remote-code', '--mem-fraction-static', '0.55',
        '--echo-ngram', '4', '--echo-max-breadth', '4',
        '--echo-q1-tree-nodes', '16', '--echo-q1-tree-depth', '6',
        '--echo-raven-parallel-tree', '--echo-q1-tree-min-mean-accepted', '2',
        '--echo-q1-tree-min-history-support', '1', '--echo-q1-block-consume',
        '--echo-q1-block-commit', '--echo-q1-block-min-tokens', '5',
        '--echo-q1-block-min-acceptance-ratio', '0.75']
    if second is not None:
        command += ['--second', str(second)]
    settings = {
        'CUDA_VISIBLE_DEVICES': str(gpu),
        'FLASHINFER_WORKSPACE_BASE': '/tmp/echo-loopspec-flashinfer',
        'LOOPSPEC_FORCE_NATIVE_ROPE': '1', 'LOOPSPEC_DISABLE_JIT_KVCACHE': '1',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'LOOPSPEC_ECHO_Q1_HISTORY_SPAN': '8', 'LOOPSPEC_ECHO_Q1_HISTORY_CHAIN': '1',
        'LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY': '1',
        'LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE': '1',
        'LOOPSPEC_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL': '0',
        'LOOPSPEC_RAVEN_ORDINARY_CORE_K': '0',
        'LOOPSPEC_RAVEN_ORDINARY_K_PROBE': '0',
        'LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE': '0',
        'LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT': '0',
        'LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES': '0',
        'LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS': '0',
        'LOOPSPEC_RAVEN_BLOCK_CORE_GROUP': '0',
        'LOOPSPEC_RAVEN_CONTINUOUS_WINDOW': 'off',
    }
    return command, settings, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', required=True, type=int)
    parser.add_argument('--profile', required=True, choices=('wide', 'short'))
    parser.add_argument('--model', type=Path, default=REPO / 'models/huginn-0125')
    parser.add_argument('--port', type=int, default=30000)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.gpu < 0 or not 1 <= args.port <= 65535:
        parser.error('invalid GPU index or port')
    try:
        command, settings, stages = launch_configuration(
            args.model.resolve(), args.gpu, args.profile, args.port)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({'target_stages': stages, 'profile': args.profile,
                      'command': command, 'environment_overrides': settings}, indent=2), flush=True)
    if args.dry_run:
        return
    environment = os.environ.copy()
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy',
                'https_proxy', 'all_proxy', 'LOOPSPEC_ORDINARY_DECODE_PROFILE',
                'LOOPSPEC_Q1_BLOCK_LEDGER_DIR'):
        environment.pop(key, None)
    environment.update(settings)
    os.chdir(REPO)
    os.execvpe(command[0], command, environment)


if __name__ == '__main__':
    main()
