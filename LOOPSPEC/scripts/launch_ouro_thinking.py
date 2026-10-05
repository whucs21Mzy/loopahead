"""Explicit full-path Ouro Thinking server profiles, not global CLI defaults.

Use --dry-run to inspect the actual server argv/environment without any GPU
query. Normal startup requires an idle selected device and never stops others.
Checkpoint-owned template/EOS and complete target recurrence stay unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from benchmark_ouro_thinking import specs
from run_matched_raven_ouro_3k import REPO, clean_env
from sglang_recurrent.modeling.ouro_chat import ouro_metadata


def prepare_launch(model, *, gpu, port=30000, host='127.0.0.1', preset=None,
                   context_length=4096, mem_fraction=.55, arm=None):
    model = Path(model).resolve()
    config, thinking = ouro_metadata(model)
    if not thinking or gpu not in tuple(i for i in range(10) if i != 6):
        raise ValueError('select a Thinking checkpoint and a permitted GPU other than 6')
    if not 1 <= port <= 65535 or not 0 < mem_fraction < 1:
        raise ValueError('valid port and 0 < memory fraction < 1 required')
    if not 128 <= context_length <= config['max_position_embeddings']:
        raise ValueError('serving capacity must be within target positions and at least 128')
    if preset is None:
        if config['num_hidden_layers'] not in (24, 48):
            raise ValueError('only released 24/48-layer Thinking geometries have a profile')
        size = '14b' if config['num_hidden_layers'] == 24 else '26b'
        preset = REPO / f'configs/ouro_{size}_thinking.json'
    profile = json.loads(Path(preset).read_text())
    if profile.get('schema') != 'ouro_thinking_serving_v1':
        raise ValueError('not an Ouro Thinking serving profile')
    for key, expected in profile['model_geometry'].items():
        if config.get(key) != expected:
            raise ValueError('profile has a different target geometry: ' + key)
    selected = arm or profile['benchmark_arm']
    available = specs(model, context_length=context_length, mem_fraction=mem_fraction)
    spec = next((s for s in available if s['name'] == selected and s['arm'] == 'fusion'), None)
    if spec is None:
        raise ValueError('unknown Thinking fusion arm: ' + selected)
    env = clean_env()
    env.update(spec['env'])
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), LOOPSPEC_TREE_DECODE_ATTENTION='1',
        LOOPSPEC_ECHO_UPDATE_LEVELS=spec['updates'], LOOPSPEC_ECHO_Q1_HISTORY_SPAN='8',
        LOOPSPEC_ECHO_Q1_HISTORY_CHAIN='1', LOOPSPEC_Q1_TREE_REBALANCE16='0',
        LOOPSPEC_Q1_TREE_SPINE_RESERVE=str(spec['reserve']), LOOPSPEC_Q1_TREE_LAYOUT=spec['layout'],
        LOOPSPEC_Q1_TREE_SHAPE_STATS='1')
    command = [sys.executable, '-m', 'sglang_recurrent.server', '--model', str(model),
        '--host', host, '--port', str(port), '--dtype', 'bfloat16', '--random-seed', '0',
        '--loopspec', '--first', str(spec['K']), '--second', str(spec['second']),
        '--context-length', str(context_length), '--mem-fraction-static', str(mem_fraction),
        '--triton-attention-num-kv-splits', str(spec['triton_kv_splits']),
        '--echo-ngram', '4', '--echo-max-breadth', '4',
        '--echo-q1-tree-nodes', str(spec['nodes']), '--echo-q1-tree-depth', str(spec['depth']),
        '--echo-q1-tree-min-history-support', str(spec['history_support']),
        '--echo-q1-tree-min-mean-accepted', str(spec['gate']),
        '--echo-q1-tree-warmup-tokens', str(spec['warmup'])]
    return command, env, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--port', type=int, default=30000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--preset', type=Path)
    parser.add_argument('--arm', help='explicit optional experimental Thinking fusion arm')
    parser.add_argument('--context-length', type=int, default=4096)
    parser.add_argument('--mem-fraction', type=float, default=.55)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        command, env, spec = prepare_launch(args.model, gpu=args.gpu, port=args.port,
            host=args.host, preset=args.preset, context_length=args.context_length,
            mem_fraction=args.mem_fraction, arm=args.arm)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(dict(command=command, arm=spec['name'], environment={k: v for k, v in env.items()
        if k.startswith('LOOPSPEC_') or k in ('CUDA_VISIBLE_DEVICES', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}),
        ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    from run_q1_coverage_when_idle import assert_gpu_idle
    assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
    os.chdir(REPO)
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()
