"""Frozen shared/model-specific Raven profiles and actual core-work accounting.

Only the scheduling/kernel policy is shared. The model builder still selects
Huginn, Llama or OLMo math from checkpoint keys. No weights, chat template,
recurrence count or role count are transplanted from Huginn.
"""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PRESET = REPO / 'configs/raven_huginn_best.json'


def load_preset(preset=PRESET):
    """One-level model-specific overlay; fingerprint BOTH source profiles.

    The default single-file fingerprint remains unchanged. Overrides may use
    only a sibling JSON base, not an arbitrary path or recursive include.
    """
    path = Path(preset).resolve()
    data = path.read_bytes()
    profile = json.loads(data)
    parent_name = profile.get('extends')
    if parent_name is None:
        return profile, hashlib.sha256(data).hexdigest(), (path,)
    if (not isinstance(parent_name, str) or Path(parent_name).name != parent_name
            or Path(parent_name).suffix != '.json'):
        raise ValueError('preset extends must name a sibling JSON profile')
    parent = path.with_name(parent_name).resolve()
    if parent == path or parent.parent != path.parent:
        raise ValueError('preset extends cannot self-reference or leave its directory')
    parent_data = parent.read_bytes()
    base = json.loads(parent_data)
    if 'extends' in base:
        raise ValueError('only one-level preset inheritance is supported')
    merged = {**base, **profile}
    for key in ('spec', 'common_env', 'fusion_env'):
        merged[key] = {**base[key], **profile.get(key, {})}
    digest = hashlib.sha256(b'raven-preset-v1\0' + parent_name.encode()
                            + b'\0' + parent_data + b'\0' + data).hexdigest()
    return merged, digest, (parent, path)


def best_specs(model, *, preset=PRESET):
    model = Path(model)
    config = json.loads((model / 'config.json').read_text())
    profile, digest, _ = load_preset(preset)
    if (config.get('model_type') != 'huginn_raven'
            or config.get('mean_recurrence') != profile['total_loops']):
        raise ValueError('selected Raven preset requires matching target recurrence; do not override target loops')
    required_layout = profile.get('supported_block_layout')
    required_geometry = profile.get('supported_geometry')
    if required_layout is not None or required_geometry is not None:
        from sglang_recurrent.integrations.huggingface import RavenConfig
        from sglang_recurrent.modeling.contracts import build_recurrent_spec
        cfg = RavenConfig(**config)
        cfg._name_or_path = str(model)
        if required_layout is not None and build_recurrent_spec(cfg).block_layout != required_layout:
            raise ValueError('selected model-specific preset requires ' + required_layout)
        if required_geometry is not None:
            for field, expected in required_geometry.items():
                actual = getattr(cfg, field, None)
                if actual != expected:
                    raise ValueError(f'selected model-specific preset requires {field}={expected}, got {actual}')
    spec = profile['spec']
    common = profile['common_env']
    identity = dict(preset_name=profile['name'],
                    preset_sha256=digest,
                    model_path=str(model))
    # Plain scheduling controls use exactly the same numerical kernels. Never
    # silently enable repairs, causal tree submission or overlays in LoopSpec.
    native = dict(spec, **identity, name='loopspec_kernels', arm='loopspec', mode='native',
        updates='', env={**common, 'LOOPSPEC_RAVEN_ORDINARY_REPAIR': 'off',
                        'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION': 'off',
                        'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS': 'off',
                        'LOOPSPEC_Q1_TREE_COMPUTED_LOGITS': 'off',
                        'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE': '0',
                        'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX': 'off',
                        'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CAPTURE': '0'})
    fusion = dict(spec, **identity, name='fusion_off',
                  env={**common, **profile['fusion_env']})
    return native, fusion


def core_work(metrics, *, K, autoregressive=False, total_loops=32):
    """Count valid rows and actual calls once, including independent q1 work.

    Joined graph launches save calls, not the mathematical rows they execute.
    Cache-avoided rows are gross local counters, never subtracted a second time
    from measured ordinary work. Logical row work is not padded GPU FLOPs.
    """
    if autoregressive:
        rows = batches = metrics.get('decode_tokens', 0) * total_loops
    else:
        target_rows = metrics.get('q1_total_target_rows', metrics.get('q1_tree_target_rows', 0))
        rows = metrics.get('recurrent_rows', 0) + K * target_rows
        batches = (metrics.get('ordinary_core_model_batches', 0)
                   + K * metrics.get('q1_total_forward_passes', 0)
                   - metrics.get('joint_core_model_batches_saved', 0))
        if rows < 0 or batches < 0:
            raise ValueError('invalid core-work counters')
    runtime_keys = (
        'ordinary_core_model_batches', 'ordinary_core_graph_launches', 'ordinary_core_fused_cycles',
        'joint_core_calls', 'joint_core_k_cycles', 'joint_core_model_batches_saved',
        'joint_core_normal_rows', 'joint_core_tree_rows',
        'joint_post_graph_launches', 'joint_post_model_batches_saved',
        'q1_tree_calls', 'q1_tree_reused_rows', 'q1_sibling_cache_reused',
        'q1_sibling_cache_avoided_q1_core_rows',
        'ordinary_repair_computed_q1_avoided_rows', 'ordinary_repair_final_used',
        'q1_tree_continuous_grouped_extra_tokens', 'q1_tree_continuous_no_commit_cycles',
    )
    return dict(actual_core_batches=batches, actual_core_row_iterations=rows,
                runtime={key: metrics.get(key, 0) for key in runtime_keys},
                scope='valid core row-iterations, not padded GEMM FLOPs; avoided cache rows already excluded')
