from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang_recurrent.loopspec.raven_private_decode import private_triton_backend


def source_backend():
    source = TritonAttnBackend.__new__(TritonAttnBackend)
    source.cuda_graph_num_kv_splits = torch.zeros(64, dtype=torch.int32)
    source.kv_indptr = torch.ones(65, dtype=torch.int32)
    source.forward_metadata = object()
    source.max_kv_splits, source.max_context_len = 512, 131072
    source.req_to_token = torch.ones(1, 4, dtype=torch.int32)
    return source


@pytest.mark.parametrize('rows', (1, 9, 16, 24, 64, None))
def test_exact_private_capacity_keeps_context_split_math_and_isolated_staging(rows):
    source = source_backend()
    calls = []
    def allocate(backend, bs, tokens):
        calls.append((bs, tokens))
        backend.cuda_graph_num_kv_splits = torch.zeros(tokens, dtype=torch.int32)
    with patch.object(TritonAttnBackend, 'init_cuda_graph_state', allocate):
        backend = private_triton_backend(source, max_rows=rows)
    assert calls == [(64, 64) if rows is None else (rows, rows)]
    assert backend.max_kv_splits == 512 and backend.max_context_len == 131072
    assert backend.req_to_token is source.req_to_token
    assert backend.forward_metadata is None
    assert backend.kv_indptr.data_ptr() != source.kv_indptr.data_ptr()
    assert backend.cuda_graph_num_kv_splits.data_ptr() != source.cuda_graph_num_kv_splits.data_ptr()
    assert not backend.kv_indptr.any() and source.kv_indptr.all()


@pytest.mark.parametrize('rows', (0, -1, 65, True, 3.5))
def test_invalid_private_shape_fails_before_allocating_or_mutating(rows):
    source = source_backend()
    with patch.object(TritonAttnBackend, 'init_cuda_graph_state') as allocate:
        with pytest.raises(ValueError, match='capacity'):
            private_triton_backend(source, max_rows=rows)
        allocate.assert_not_called()
    assert source.kv_indptr.all()
