"""Regression tests for released Huginn math and checkpoint structure selection."""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

from sglang_recurrent.modeling.contracts import build_recurrent_spec
from sglang_recurrent.modeling.raven import RavenSandwichDecoderLayer, map_raven_weight, _raven_decoder_config
from sglang_recurrent.modeling.raven_ops import HuginnRotaryEmbedding
from sglang_recurrent.modeling.components import PostExecutor, PreExecutor
from sglang_recurrent.modeling.serving import RecurrentServingModel
import pytest


def test_actual_checkpoint_layouts_not_head_dimension():
    root = Path(__file__).resolve().parents[1] / "models"
    for checkpoint, expected in (("huginn-0125", "raven_sandwich"),
                                 ("Raven-Llama-3.2", "raven_pre")):
        cfg = SimpleNamespace(model_type="huginn_raven", head_dim=128,
                              _name_or_path=str(root / checkpoint))
        assert build_recurrent_spec(cfg).block_layout == expected


def test_plain_rope_metadata_is_not_mistaken_for_scaling():
    cfg = SimpleNamespace(norm_eps=1e-6, bias=False, injection_type="linear",
                          rope_scaling={"rope_type": "default", "rope_theta": 50000},
                          rope_parameters={"rope_type": "default", "rope_theta": 50000})
    assert _raven_decoder_config(cfg, "raven_sandwich").rope_is_neox_style is False
    cfg.rope_parameters["factor"] = 2
    with pytest.raises(ValueError, match="unscaled"):
        _raven_decoder_config(cfg, "raven_sandwich")


def test_position_initial_states_reuse_across_batch_shapes_and_global_rng():
    embedding = nn.Embedding(10, 8)
    embedding.embedding_dim = 8
    pre = PreExecutor(embedding, nn.ModuleList(), init_std=.02, embed_scale=2,
                      initial_state_seed=9, initial_state_max_positions=20)
    def draw(pos):
        return pre.make_initial_hidden(len(pos), device="cpu", dtype=torch.float32,
                                       positions=torch.tensor(pos))
    a = draw([0, 5, 7, 5])
    torch.manual_seed(937)
    torch.randn(93)
    b = draw([7, 0])
    torch.testing.assert_close(a[[2, 0]], b, rtol=0, atol=0)
    torch.testing.assert_close(a[1], a[3], rtol=0, atol=0)
    other = PreExecutor(embedding, nn.ModuleList(), init_std=.02, embed_scale=2,
                        initial_state_seed=9, initial_state_max_positions=20)
    torch.testing.assert_close(pre.initial_hidden_by_position, other.initial_hidden_by_position, rtol=0, atol=0)
    assert "initial_hidden_by_position" not in pre.state_dict()
    with pytest.raises(ValueError, match="absolute position"):
        pre.make_initial_hidden(1, device="cpu", dtype=torch.float32)


def test_all_huginn_trained_keys_map_including_four_norms_and_qk_bias():
    for role, target in (("prelude", "pre_executor"), ("core_block", "recurrent_executor"),
                         ("coda", "post_executor")):
        for norm in range(1, 5):
            assert map_raven_weight(f"transformer.{role}.0.norm_{norm}.weight", "raven_sandwich") == (
                f"{target}.blocks.0.norm_{norm}.weight", None)
        assert map_raven_weight(f"transformer.{role}.0.attn.qk_bias", "raven_sandwich") == (
            f"{target}.blocks.0.self_attn.qk_bias", None)


def test_strict_raven_loader_rejects_missing_and_unknown_trained_weights():
    model = RecurrentServingModel.__new__(RecurrentServingModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.spec = SimpleNamespace(family="raven", block_layout="raven_sandwich")
    model.pre_executor = nn.Module()
    model.pre_executor.embed_tokens = nn.Embedding(4, 2)
    weight = torch.ones(4, 2)
    with pytest.raises(ValueError, match="missing recurrent"):
        model.load_weights([])
    with pytest.raises(ValueError, match="not matched"):
        model.load_weights([("transformer.wte.weight", weight), ("unknown.weight", weight)])
    model.load_weights([("transformer.wte.weight", weight), ("freqs_cis", weight)])
    assert model.pre_executor.embed_tokens.weight.eq(1).all()


def test_adjacent_rope_fp32_matches_complex_reference_and_preserves_cache():
    torch.manual_seed(4)
    rope = HuginnRotaryEmbedding(96, 20, 50000).to(dtype=torch.bfloat16)
    assert rope.cos_sin_cache.dtype == torch.float32
    positions = torch.tensor([0, 7, 19])
    q, k = [torch.randn(3, 2 * 96).bfloat16() for _ in range(2)]
    cos, sin = rope.cos_sin_cache[positions].chunk(2, -1)
    freq = torch.complex(cos, sin)[:, None, :]
    for actual, value in zip(rope(positions, q, k), (q, k)):
        paired = torch.view_as_complex(value.reshape(3, 2, 48, 2).float().contiguous())
        expected = torch.view_as_real(paired * freq).flatten(-2).reshape(value.shape).bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rope_loads_saved_fp32_frequencies_without_recomputing():
    rope = HuginnRotaryEmbedding(4, 10, 50000).to(dtype=torch.bfloat16)
    saved = torch.randn(1, 10, 1, 2, 2, dtype=torch.float32)
    rope.load_released_frequencies(saved)
    expected = torch.cat((saved[0, :, 0, :, 0], saved[0, :, 0, :, 1]), -1)
    torch.testing.assert_close(rope.cos_sin_cache, expected, rtol=0, atol=0)
    rope.to(dtype=torch.float16)
    torch.testing.assert_close(rope.cos_sin_cache, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="frequency table shape"):
        rope.load_released_frequencies(saved[:, :9])


def test_strict_loader_restores_released_rope_table_in_each_block():
    model = RecurrentServingModel.__new__(RecurrentServingModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.spec = SimpleNamespace(family="raven", block_layout="raven_sandwich")
    model.pre_executor = nn.Module()
    model.pre_executor.embed_tokens = nn.Embedding(4, 2)
    model.rotary_tables = nn.ModuleList([HuginnRotaryEmbedding(4, 10, 50000) for _ in range(2)])
    saved = torch.randn(1, 10, 1, 2, 2)
    model.load_weights([("transformer.wte.weight", torch.ones(4, 2)), ("freqs_cis", saved)])
    expected = torch.cat((saved[0, :, 0, :, 0], saved[0, :, 0, :, 1]), -1)
    for rope in model.rotary_tables:
        torch.testing.assert_close(rope.cos_sin_cache, expected, rtol=0, atol=0)


class _Linear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight)
    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


class _Attention(nn.Module):
    tp_q_head_num = tp_k_head_num = tp_v_head_num = 1
    head_dim = v_head_dim = 4
    def forward(self, q, k, v, batch):
        return q + k + v


def test_sandwich_forward_has_four_norms_bias_and_correct_residual_order():
    torch.manual_seed(3)
    block = RavenSandwichDecoderLayer.__new__(RavenSandwichDecoderLayer)
    nn.Module.__init__(block)
    for i in range(1, 5):
        setattr(block, f"norm_{i}", nn.LayerNorm(4))
    attn = nn.Module()
    attn.q_size = attn.kv_size = 4
    attn.qkv_proj = _Linear(torch.randn(12, 4))
    attn.o_proj = _Linear(torch.randn(4, 4))
    attn.qk_bias = nn.Parameter(torch.randn(2, 1, 1, 4))
    attn.rotary_emb = HuginnRotaryEmbedding(4, 10, 50000)
    attn.attn = _Attention()
    block.self_attn = attn
    block.mlp = nn.Linear(4, 4)
    x = torch.randn(2, 4)
    positions = torch.tensor([0, 1])
    q, k, v = attn.qkv_proj(block.norm_1(x))[0].chunk(3, -1)
    q, k = attn.rotary_emb(positions, q + attn.qk_bias[0].reshape(1, -1),
                           k + attn.qk_bias[1].reshape(1, -1))
    y = block.norm_2(x + attn.o_proj(q + k + v)[0])
    expected = block.norm_4(y + block.mlp(block.norm_3(y)))
    torch.testing.assert_close(block(positions, x, None), expected, rtol=0, atol=0)
    from sglang_recurrent.loopspec.cuda_graph import _allocate_q1_layer_trace, _install_q1_layer_trace_hooks
    model = nn.Module()
    model.config = SimpleNamespace(hidden_size=4)
    model.recurrent_executor = nn.Module()
    model.recurrent_executor.blocks = nn.ModuleList([block])
    trace = _allocate_q1_layer_trace(model, 2)
    batch = SimpleNamespace(loopspec_layer_trace=trace)
    handles = _install_q1_layer_trace_hooks(model)
    block(positions, x, batch)
    torch.testing.assert_close(trace["attention_input"][0], block.norm_1(x))
    torch.testing.assert_close(trace["qkv_pre_rope"][0], attn.qkv_proj(block.norm_1(x))[0])
    torch.testing.assert_close(trace["post_feedforward_norm"][0], expected)
    for handle in handles:
        handle.remove()


def test_pre_coda_norm_does_not_change_state_hidden():
    # Check pre-coda and final calls without invoking the logits processor.
    block = PostExecutor.__new__(PostExecutor)
    nn.Module.__init__(block)
    block.normalize_before_blocks = True
    calls = []
    class Norm(nn.Module):
        def forward(self, x):
            calls.append("norm")
            return x + 1
    class Coda(nn.Module):
        def forward(self, positions, x, batch):
            calls.append("coda")
            return x * 2
    block.final_norm = Norm()
    block.blocks = nn.ModuleList([Coda()])
    block.lm_head = nn.Identity()
    block.logits_processor = lambda ids, hidden, head, batch: hidden
    state = SimpleNamespace(hidden=torch.zeros(1, 4), positions=torch.tensor([0]))
    out = block(state, torch.tensor([1]), SimpleNamespace())
    assert calls == ["norm", "coda", "norm"]
    assert out.eq(3).all() and state.hidden.eq(0).all()
