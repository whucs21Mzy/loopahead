"""CPU checks for Thinking protocol, trained weights and full-path execution."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from sglang_recurrent.modeling.ouro import map_ouro_weight
from sglang_recurrent.modeling.ouro_chat import (
    ouro_metadata, ouro_stop_ids, render_ouro_chat, thinking_output, decode_ouro_output,
)
from sglang_recurrent.modeling.serving import RecurrentServingModel

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
family = importlib.import_module('benchmark_ouro_family')
screen = importlib.import_module('benchmark_ouro_thinking')


@pytest.mark.parametrize('name,layers', [('Ouro-1.4B-Thinking', 24), ('Ouro-2.6B-Thinking', 48)])
def test_actual_released_geometry_and_complete_weight_mapping(name, layers):
    from safetensors import safe_open
    path = REPO / 'models' / name
    if not path.is_dir():
        pytest.skip('local checkpoint absent')
    config, thinking = ouro_metadata(path)
    assert thinking and config['total_ut_steps'] == 4
    assert (config['num_hidden_layers'], config['hidden_size']) == (layers, 2048)
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        keys = list(json.loads(index.read_text())['weight_map'])
    else:
        with safe_open(path / 'model.safetensors', framework='pt', device='cpu') as weights:
            keys = list(weights.keys())
    assert not [key for key in keys if map_ouro_weight(key)[0] is None]
    assert {'model.norm.weight', 'model.embed_tokens.weight', 'lm_head.weight',
            'model.early_exit_gate.weight', 'model.early_exit_gate.bias'} <= set(keys)
    for layer in range(layers):
        prefix = f'model.layers.{layer}.'
        assert all(prefix + name + '.weight' in keys for name in (
            'input_layernorm', 'input_layernorm_2', 'post_attention_layernorm',
            'post_attention_layernorm_2', 'self_attn.q_proj', 'self_attn.k_proj',
            'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'))


def test_renaming_checkpoint_does_not_disable_thinking(tmp_path):
    source = REPO / 'models' / 'Ouro-1.4B-Thinking'
    if not source.is_dir():
        pytest.skip('local checkpoint absent')
    for name in ('config.json', 'tokenizer_config.json'):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    config, thinking = ouro_metadata(tmp_path)
    assert thinking and config['num_hidden_layers'] == 24
    assert family.model_config(tmp_path)['total_ut_steps'] == 4


@pytest.mark.parametrize('change', [dict(total_ut_steps=0), dict(total_ut_steps=True),
    dict(early_exit_step=1), dict(early_exit_threshold=.5), dict(model_type='llama')])
def test_protocol_rejects_silent_target_changes(tmp_path, change):
    (tmp_path / 'config.json').write_text(json.dumps(dict(model_type='ouro', total_ut_steps=4, **change)
        if 'model_type' not in change and 'total_ut_steps' not in change else
        {**dict(model_type='ouro', total_ut_steps=4), **change}))
    (tmp_path / 'tokenizer_config.json').write_text(json.dumps(dict(chat_template='chat')))
    with pytest.raises(ValueError):
        ouro_metadata(tmp_path)


def test_template_and_eos_are_model_owned_and_not_think_end():
    from transformers import AutoTokenizer
    model = REPO / 'models' / 'Ouro-1.4B-Thinking'
    if not model.is_dir():
        pytest.skip('local checkpoint absent')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    messages = [dict(role='user', content='What is 17 * 23?')]
    row = render_ouro_chat(model, tokenizer, messages)
    assert row['text'].rstrip().endswith('<think>')
    assert row['text'] == tokenizer.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    assert row['input_ids'] == tokenizer.encode(row['text'], add_special_tokens=False)
    assert row['eos_token_ids'] == [2]
    plain = render_ouro_chat(model, tokenizer, messages, enable_thinking=False)
    assert not plain['text'].rstrip().endswith('<think>')


@pytest.mark.parametrize('text,closed,answer', [
    ('reasoning\n</think>\nFinal answer: 391', True, 'Final answer: 391'),
    ('<think>reasoning</think>42', True, '42'),
    ('Final answer: 391 (still reasoning)', False, None),
])
def test_thought_truncation_is_not_a_successful_answer(text, closed, answer):
    result = thinking_output(text, entered_thinking=True)
    assert result['reasoning_closed'] == closed and result['answer'] == answer
    assert thinking_output(text, entered_thinking=False)['answer'] == text


def test_nonempty_stop_ids_must_be_inside_target_vocab():
    tokenizer = NS(convert_tokens_to_ids=lambda _: 2, unk_token_id=99)
    with pytest.raises(ValueError, match='vocabulary'):
        ouro_stop_ids(REPO, tokenizer, dict(eos_token_id=100, vocab_size=10))


@pytest.mark.parametrize('eos', [[2, None], [2, '3'], [True], [2.0], []])
def test_invalid_eos_metadata_fails_closed_instead_of_type_error(eos):
    tokenizer = NS(convert_tokens_to_ids=lambda _: 2, unk_token_id=99)
    with pytest.raises(ValueError):
        ouro_stop_ids(REPO, tokenizer, dict(eos_token_id=eos, vocab_size=10))


def tiny_packed_model():
    model = RecurrentServingModel.__new__(RecurrentServingModel)
    nn.Module.__init__(model)
    model.config, model.spec = NS(), NS(family='ouro')
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = nn.Linear(2, 6, bias=False)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(2, 4, bias=False)
    model.recurrent_executor = nn.Module()
    model.recurrent_executor.blocks = nn.ModuleList([layer])
    def qkv_loader(parameter, value, shard):
        start = {'q': 0, 'k': 2, 'v': 4}[shard]
        parameter.data[start:start + 2].copy_(value)
    def gate_loader(parameter, value, shard):
        parameter.data[2 * shard:2 * shard + 2].copy_(value)
    layer.self_attn.qkv_proj.weight.weight_loader = qkv_loader
    layer.mlp.gate_up_proj.weight.weight_loader = gate_loader
    sources = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
               'mlp.gate_proj', 'mlp.up_proj']
    return model, [(f'model.layers.0.{source}.weight', torch.full((2, 2), float(i + 1)))
                   for i, source in enumerate(sources)]


@pytest.mark.parametrize('missing', range(5))
def test_loading_one_packed_shard_cannot_hide_other_missing_weights(missing):
    model, weights = tiny_packed_model()
    with pytest.raises(ValueError, match='incomplete recurrent packed shards'):
        model.load_weights([row for i, row in enumerate(weights) if i != missing])


def test_full_packed_load_and_unknown_tensor_rejection():
    model, weights = tiny_packed_model()
    model.load_weights(weights)
    assert model.recurrent_executor.blocks[0].self_attn.qkv_proj.weight[:, 0].tolist() == [1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError, match='not matched'):
        model.load_weights([*weights, ('unknown.weight', torch.ones(1))])
    model.load_weights([*weights, ('model.rotary_emb.inv_freq', torch.ones(1))])


@pytest.mark.parametrize('name', ('Ouro-1.4B-Thinking', 'Ouro-2.6B-Thinking'))
def test_every_thinking_arm_retains_graph_joined_core_remaining_loops_and_eos(name, tmp_path):
    model = REPO / 'models' / name
    if not model.is_dir():
        pytest.skip('local checkpoint absent')
    (tmp_path / 'ouro_prompts.json').write_text(json.dumps([dict(eos_token_ids=[2])]))
    arms = screen.specs(model)
    assert {s['name'] for s in arms} >= {'fusion_previous', 'fusion_final_yield', 'fusion_anchor', 'fusion_tile'}
    for spec in arms:
        command, _, _, _ = family.build_command(tmp_path, tmp_path / spec['name'], 9, 'ouro',
            spec, rounds=1, ids=[0], cap=1024)
        assert '--respect-eos' in command and '--model-total-ut-steps' not in command
        if spec['arm'] != 'fusion':
            continue
        env = spec['env']
        assert env['LOOPSPEC_OURO_JOINT_Q1_CAPTURE'] == '1'
        assert env['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
        assert env['LOOPSPEC_OURO_ORDINARY_CAUSAL_START'] == 'always'
        assert env['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        assert env['LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH'] == '0'
        assert spec['nodes'] == 8 and spec['K'] == 1 and spec['second'] == 2
    assert next(s for s in arms if s['name'] == 'fusion_tile')['env']['LOOPSPEC_OURO_JOINT_Q1_TILE_BUDGET'] == 'cap'


def test_report_uses_real_final_counts_and_does_not_score_unclosed_reasoning():
    prompts = [dict(name='math', suite='arithmetic', expected=[391], enable_thinking=True, eos_token_ids=[2])]
    row = dict(round=0, prompt_id=0, output_ids=[8, 9, 2], prompt_token_ids=[3],
        text='Final answer: 391', finish_reason=dict(type='length'), metrics=dict(
        decode_tokens=2, decode_seconds=.1, pipeline_cycles=4, q1_tree_calls=2,
        q1_tree_survival_final_nonroot_nodes=1, q1_tree_survival_ancestor_lost=1,
        committed_q1_compared=4, committed_q1_matched=3))
    totals = family.totals([row])
    assert totals['tree_final_nonroot_per_call'] == .5
    assert totals['tree_ancestor_loss_fraction'] == .5 and totals['q1_final_agreement'] == .75
    result = family.summarize(dict(name='fusion', arm='fusion'), [row], [row], prompts)
    assert result['request_checks'][0]['answer']['answer_status'] != 'correct'


def test_independent_hf_cache_mask_adapts_signature_not_causal_length():
    audit = importlib.import_module('audit_ouro_chat_reference')
    cache = NS(get_seq_length=lambda layer: (10, 20, 30, 40)[layer])
    assert audit.hf_cache_mask_sizes(cache, 1, 2) == (31, 0)
    assert audit.hf_cache_mask_sizes(cache, torch.tensor([10]), 2) == (31, 0)
    assert audit.hf_cache_mask_sizes(cache, 7, 0) == (17, 0)


def test_special_think_end_removed_from_display_text_is_still_an_answer_boundary():
    from transformers import AutoTokenizer
    model = REPO / 'models' / 'Ouro-1.4B-Thinking'
    if not model.is_dir():
        pytest.skip('local checkpoint absent')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    ids = tokenizer.encode('reasoning</think>Final answer: 391<|im_end|>', add_special_tokens=False)
    assert '</think>' not in tokenizer.decode(ids, skip_special_tokens=True)
    parsed = decode_ouro_output(tokenizer, ids, entered_thinking=True)
    assert '</think>' in parsed['raw_text']
    assert parsed['thinking'] == dict(reasoning='reasoning', answer='Final answer: 391', reasoning_closed=True)


def test_direct_thinking_entrypoint_has_working_cpu_help():
    import subprocess
    result = subprocess.run([sys.executable, str(REPO / 'scripts/benchmark_ouro_thinking.py'), '--help'],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--model' in result.stdout and '--arms' in result.stdout


@pytest.mark.parametrize('name', ('Ouro-1.4B-Thinking', 'Ouro-2.6B-Thinking'))
def test_thinking_chat_frontend_defaults_preserve_explicit_controls(name):
    from transformers import AutoTokenizer
    from sglang_recurrent.integrations.sglang import use_ouro_chat_defaults
    model = REPO / 'models' / name
    if not model.is_dir():
        pytest.skip('local checkpoint absent')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    messages = [dict(role='user', content='What is 17 * 23?')]
    reference = tokenizer.apply_chat_template
    enabled = reference(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    disabled = reference(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    template = tokenizer.chat_template
    use_ouro_chat_defaults(NS(hf_config=NS(model_type='ouro')), tokenizer)
    use_ouro_chat_defaults(NS(hf_config=NS(model_type='ouro')), tokenizer)
    assert tokenizer.chat_template == template
    assert tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) == enabled
    assert tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False) == disabled
    assert tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=None) == reference(messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=None)
    custom = '{% if enable_thinking %}enabled{% else %}disabled{% endif %}'
    assert tokenizer.apply_chat_template(messages, tokenize=False, chat_template=custom) == 'disabled'
    assert tokenizer.apply_chat_template(messages, None, None, custom, tokenize=False) == 'disabled'


def test_chat_defaults_do_not_change_plain_ouro_or_other_families():
    from sglang_recurrent.integrations.sglang import use_ouro_chat_defaults
    for model_type, template in [('ouro', 'ordinary chat'), ('huginn_raven', 'enable_thinking <think>')]:
        original = lambda *args, **kwargs: kwargs
        tokenizer = NS(chat_template=template, apply_chat_template=original)
        use_ouro_chat_defaults(NS(model_type=model_type), tokenizer)
        assert tokenizer.apply_chat_template is original
    use_ouro_chat_defaults(NS(model_type='ouro'), None)


def test_frontend_factory_owns_ouro_template_and_preserves_factory_return(monkeypatch):
    from types import ModuleType
    from transformers import AutoTokenizer
    from sglang_recurrent.integrations.sglang import init_recurrent_tokenizer_manager
    model = REPO / 'models' / 'Ouro-1.4B-Thinking'
    if not model.is_dir():
        pytest.skip('local checkpoint absent')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    manager = NS(model_config=NS(hf_config=NS(model_type='ouro')), tokenizer=tokenizer)
    template_manager, manager_class, calls = object(), object(), []
    module = ModuleType('sglang.srt.entrypoints.engine')
    def initialize(server_args, port_args, TokenizerManagerClass=None):
        calls.append((server_args, port_args, TokenizerManagerClass))
        return manager, template_manager
    module.init_tokenizer_manager = initialize
    monkeypatch.setitem(sys.modules, module.__name__, module)
    result = init_recurrent_tokenizer_manager('args', 'ports', TokenizerManagerClass=manager_class)
    assert result == (manager, template_manager)
    assert calls == [('args', 'ports', manager_class)]
    assert tokenizer.apply_chat_template([dict(role='user', content='Hi')],
        tokenize=False, add_generation_prompt=True).rstrip().endswith('<think>')
    ids = tokenizer.encode('reasoning</think>answer', add_special_tokens=False)
    assert '</think>' in tokenizer.decode(ids, skip_special_tokens=True)


def test_measured_profile_cannot_be_silently_applied_to_the_other_thinking_geometry(tmp_path):
    model = REPO / 'models' / 'Ouro-1.4B-Thinking'
    if not model.is_dir():
        pytest.skip('local checkpoint absent')
    config, _ = ouro_metadata(model)
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(model_config={**config, 'num_hidden_layers': 48})))
    with pytest.raises(ValueError, match='different target geometry'):
        screen.selected_specs(model, tmp_path)


@pytest.mark.parametrize('name', ('Ouro-1.4B-Thinking', 'Ouro-2.6B-Thinking'))
def test_explicit_serving_profiles_are_applied_without_shortening_target(name):
    launcher = importlib.import_module('launch_ouro_thinking')
    model = REPO / 'models' / name
    if not model.is_dir():
        pytest.skip('local checkpoint absent')
    command, env, spec = launcher.prepare_launch(model, gpu=9)
    assert spec['name'] == 'fusion_previous' and spec['nodes'] == 8
    assert '--json-model-override-args' not in command and '--disable-decode-cuda-graph' not in command
    assert '--echo-q1-block-commit' not in command
    assert command[command.index('--echo-q1-tree-depth') + 1] == '6'
    assert env['CUDA_VISIBLE_DEVICES'] == '9'
    assert env['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
    assert env['LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE'] == '1'
    assert env['LOOPSPEC_TREE_DECODE_ATTENTION'] == '1'
    assert env['LOOPSPEC_ECHO_Q1_HISTORY_SPAN'] == '8'
    assert not any(k.lower() in ('http_proxy', 'https_proxy', 'all_proxy') for k in env)
    other = REPO / 'configs' / ('ouro_26b_thinking.json' if '1.4B' in name else 'ouro_14b_thinking.json')
    with pytest.raises(ValueError, match='different target geometry'):
        launcher.prepare_launch(model, gpu=9, preset=other)
    with pytest.raises(ValueError, match='other than 6'):
        launcher.prepare_launch(model, gpu=6)
