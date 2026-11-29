"""Ouro DECODE-only RoPE/KV producer fusion, with native attention unchanged."""
import os
from types import MethodType

from .ouro_rope import ouro_neox_rope, supported


def fused_rope_kv_forward(module, original):
    def forward(self, positions, hidden_states, forward_batch):
        from sglang.srt.model_executor.forward_context import has_forward_context, get_attn_backend
        if not has_forward_context() or not forward_batch.forward_mode.is_decode():
            return original(positions,hidden_states,forward_batch)
        backend = get_attn_backend()
        pool = backend.token_to_kv_pool
        rope, layer = self.rotary_emb, self.attn
        if (type(backend).__name__ != 'TritonAttnBackend'
                or type(pool).__name__ != 'MHATokenToKVPool'
                or pool.kv_cache_layout != 'nhd' or pool.dtype != pool.store_dtype
                or layer.k_scale is not None or layer.v_scale is not None
                or layer.sliding_window_size not in (None,-1,0)
                or not rope.is_neox_style or rope.rotary_dim != rope.head_size
                or hasattr(rope,'sin_cos_cache')):
            return original(positions,hidden_states,forward_batch)
        # All shape/dtype guards precede any state mutation. Unsupported
        # layouts take the original full forward, including its cache writer.
        if (hidden_states.dtype != pool.dtype or hidden_states.ndim != 2
                or not hidden_states.is_cuda):
            return original(positions,hidden_states,forward_batch)
        qkv,_ = self.qkv_proj(hidden_states)
        q,k,v = qkv.split((self.q_size,self.kv_size,self.kv_size),-1)
        cache = rope.cos_sin_cache
        if not supported(positions,q,k,cache,rope.head_size):
            # Inputs already projected, but no hidden/KV state was changed.
            q,k = rope(positions,q,k)
            out = self.attn(q,k,v,forward_batch)
        else:
            key_cache,value_cache = pool.get_kv_buffer(layer.layer_id)
            q,k = ouro_neox_rope(positions,q,k,cache,rope.head_size,
                kv=(v,forward_batch.out_cache_loc,key_cache,value_cache))
            # This producer writes every layer's full-batch KV BEFORE normal
            # attention. The native consumer uses identical causal indices,
            # split count and role timeline, without a duplicate store.
            out = self.attn(q,k,v,forward_batch,save_kv_cache=False)
        return self.o_proj(out)[0]
    return MethodType(forward,module)


def install_ouro_rope_kv(module):
    flag = os.environ.get('LOOPAHEAD_OURO_FUSED_ROPE_KV','0')
    if flag not in ('0','1'): raise ValueError('Ouro fused RoPE/KV flag must be 0/1')
    if flag == '0': return module
    if (os.environ.get('LOOPAHEAD_FORCE_NATIVE_ROPE') != '1'
            or os.environ.get('LOOPAHEAD_OURO_FUSED_ROPE') != '1'):
        raise ValueError('Ouro fused RoPE/KV requires native-compatible fused RoPE')
    module.forward = fused_rope_kv_forward(module,module.forward)
    return module
