"""Diagnostic actual ordinary K batch with/without one independent repair leaf.

Private inputs, model-input buffers and attention scratch; all shared live
hidden/KV/mappings/ring are restored before every replay and on exit. Never
use this diagnostic request as a TPS result. Profiles cover GPU core only.
"""
from copy import copy
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics

import torch

from .metadata import MetadataRow, payload_size, payload_views
from .ouro_core_probe import tensor_digest
from .raven_private_decode import private_triton_backend
from .raven_tree_cost_probe import cost_identity
from .tree_cost_admission import context_bucket


def marginal_identity(graph, stride):
    identity = cost_identity(graph,stride)
    identity.update(context_length=graph.model_runner.server_args.context_length,
        dtype=str(graph.recurrent_hidden_bank.dtype), backend=type(graph.attn_backend).__name__)
    # Policy-only changes do not invalidate a core timing, kernel changes do.
    root = Path(__file__).resolve().parents[1]
    files = ('loopahead/ordinary_core_k.py','loopahead/cuda_graph.py','loopahead/graph_ops.py',
        'loopahead/metadata.py','loopahead/raven_private_decode.py','modeling/raven.py',
        'modeling/components.py','modeling/contracts.py','modeling/serving.py',
        'modeling/invariant_gemm.py','modeling/raven_norm.py','modeling/raven_ops.py',
        'modeling/raven_rope.py','modeling/two_source_adapter.py')
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        digest.update((root/name).read_bytes())
    identity.update(core_source_sha256=digest.hexdigest(),
        packages={name:version(name) for name in ('torch','triton','sglang')})
    return identity


def subset_metadata(values, original, keep):
    """Remap virtual parents; removing a producer is forbidden, not padded."""
    if (not keep or len(set(keep)) != len(keep) or sorted(keep) != list(keep)
            or keep[0] < 0 or keep[-1] >= values.shape[1]):
        raise ValueError('invalid real-row marginal subset')
    result = values[:,keep].clone()
    remap = {old:new for new,old in enumerate(keep)}
    for column in range(len(keep)):
        source = int(result[MetadataRow.PARENT_REQUEST,column])
        if source < 0:
            owner = -source-1
            if owner not in remap:
                raise ValueError('marginal subset removed a required causal producer')
            result[MetadataRow.PARENT_REQUEST,column] = -(remap[owner]+1)
    return result,original[list(keep)].clone()


def private_ordinary_cycle(source):
    """Use the SAME production K runner with independent writable scratch."""
    graph = copy(source.graph)
    for name in ('input_ids','positions','req_pool_indices','seq_lens','out_cache_loc',
                 'mapping_parent_req_pool_indices','mapping_copy_lens','state_input_slots','state_output_slots'):
        setattr(graph,name,getattr(graph,name).clone())
    graph.attn_backend = private_triton_backend(source.graph.attn_backend)
    if getattr(graph,'causal_group_attn_backend',None) is not None:
        raise ValueError('repair marginal probe currently requires native ungrouped DECODE')
    graph.recurrent_metadata_banks = {k:v.clone() for k,v in graph.recurrent_metadata_banks.items()}
    graph.recurrent_metadata_initialized = set(graph.recurrent_metadata_initialized)
    graph.model_runner = copy(graph.model_runner)
    graph.model_runner.model = copy(graph.model_runner.model)
    inputs = {}
    for width in source.shapes:
        bank = graph.recurrent_hidden_bank
        hidden = torch.zeros((width,*bank.shape[1:]),device=bank.device,dtype=bank.dtype)
        inputs[width] = hidden, None if graph.recurrent_injected_bank is None else torch.zeros_like(hidden)
    graph.model_runner.model.cuda_graph_inputs = lambda width: inputs[width]
    # Construct explicitly to avoid recursively enabling this diagnostic.
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    target = object.__new__(type(source))
    target.graph,target.stride,target.causal,target.carry = graph,source.stride,source.causal,source.carry
    target.probe,target.shapes,target.backend = False,{},FullCudaGraphBackend(graph)
    for width in source.shapes:
        target._capture(width)
    return target


class FixedOrdinaryState:
    def __init__(self, cycle, prepared, slots):
        graph = self.graph = cycle.graph
        self.source,self.width,self.K = prepared.shape,len(slots),cycle.stride
        device = self.source.payload.device
        self.state_ids = torch.tensor(slots,device=device,dtype=torch.long)
        self.kv_ids = torch.tensor(prepared.reserved,device=device,dtype=torch.long)
        if len(set(slots)) != self.width or len(set(prepared.reserved)) != self.width*self.K:
            raise ValueError('marginal replay requires distinct full K slots')
        self.row_ids = torch.tensor(sorted({v.req_pool_idx for views in prepared.views for v in views}),
                                    device=device,dtype=torch.long)
        self.mapping = graph.model_runner.req_to_token_pool.req_to_token
        self.rows = self.mapping.index_select(0,self.row_ids).clone()
        self.ring = graph.decode_slots.allocation_cursor.clone()
        self.banks = [(getattr(graph,name),getattr(graph,name).index_select(0,self.state_ids).clone())
            for name in ('recurrent_hidden_bank','recurrent_token_bank','recurrent_position_bank',
                         'recurrent_injected_bank') if getattr(graph,name) is not None]
        pool = graph.model_runner.token_to_kv_pool
        self.kv = [(b,b.index_select(0,self.kv_ids).clone())
            for layer in graph.model_runner.model.attention_layers['recurrent']
            for b in (pool.get_key_buffer(layer.layer_id),pool.get_value_buffer(layer.layer_id))]
        self.cpu_owner = self.ownership()
        self.source_inputs = [self.source.payload,*graph.model_runner.model.cuda_graph_inputs(self.width)]
        self.source_inputs = [v for v in self.source_inputs if v is not None]
        # Metadata is read once in this explicitly synchronous diagnostic.
        self.host = self.source.payload.cpu()

    def ownership(self):
        slots = self.graph.decode_slots
        return slots.next,slots.ring_head,frozenset(slots.live),tuple(sorted(getattr(slots,'shared_refs',{}).items()))

    def restore(self):
        self.mapping.index_copy_(0,self.row_ids,self.rows)
        self.graph.decode_slots.allocation_cursor.copy_(self.ring)
        for bank,value in self.banks:
            bank.index_copy_(0,self.state_ids,value)
        for buffer,value in self.kv:
            buffer.index_copy_(0,self.kv_ids,value)
        if self.cpu_owner != self.ownership():
            raise RuntimeError('repair marginal probe changed CPU KV ownership')

    def digest(self):
        return tensor_digest([self.mapping.index_select(0,self.row_ids),
            self.graph.decode_slots.allocation_cursor,*self.source_inputs,
            *(b.index_select(0,self.state_ids) for b,_ in self.banks),
            *(b.index_select(0,self.kv_ids) for b,_ in self.kv)])

    def prepare(self, target, keep):
        self.restore()
        # No second reservation; every smaller write fits the full batch's
        # already reserved slots. No live cursor/CPU owner is advanced here.
        host = torch.zeros(target.payload.numel(),dtype=torch.uint8)
        for offset in range(self.K):
            source = self.host[offset*self.source.metadata_stride:offset*self.source.metadata_stride+payload_size(self.width)]
            rows,original = payload_views(source,self.width)
            small,small_original = subset_metadata(rows,original,keep)
            dest = host[offset*target.metadata_stride:offset*target.metadata_stride+payload_size(len(keep))]
            values,lengths = payload_views(dest,len(keep))
            values.copy_(small)
            lengths.copy_(small_original)
        target.payload.copy_(host)

    def compare_native(self, cycle, expected_banks, expected_kv):
        """A full private replay must be numerically the production K graph.

        First detect any private overwrite of production inputs. Only then
        run a separate native control, with its scratch explicitly restored.
        This control is untimed and never advances any CPU cursor.
        """
        scratch = [getattr(self.graph,name) for name in (
            'input_ids','positions','req_pool_indices','seq_lens','out_cache_loc',
            'mapping_parent_req_pool_indices','mapping_copy_lens','state_input_slots','state_output_slots')]
        scratch += [v for v in self.graph.model_runner.model.cuda_graph_inputs(self.width) if v is not None]
        attn = self.graph.attn_backend
        scratch += [getattr(attn,name) for name in (
            'kv_indptr','qo_indptr','mask_indptr','window_kv_indptr','cuda_graph_kv_indices',
            'cuda_graph_num_kv_splits','attn_logits','attn_lse') if isinstance(getattr(attn,name,None),torch.Tensor)]
        snapshots = [v.clone() for v in scratch]
        try:
            self.restore()
            cycle.backend.replay(self.source.key,self.source.batches[-1])
            hidden_error = max(float((b.index_select(0,self.state_ids).float()-v.float()).abs().max())
                for (b,_),v in zip(self.banks,expected_banks,strict=True))
            kv_error = max(float((b.index_select(0,self.kv_ids).float()-v.float()).abs().max())
                for (b,_),v in zip(self.kv,expected_kv,strict=True))
        finally:
            self.restore()
            for value,snapshot in zip(scratch,snapshots,strict=True):
                value.copy_(snapshot)
        if hidden_error or kv_error:
            raise RuntimeError(f'private marginal K differs from production: hidden={hidden_error}, KV={kv_error}')
        return hidden_error,kv_error


class RepairMarginalProbe:
    def __init__(self, cycle, directory):
        if cycle.probe or not cycle.carry or not cycle.causal:
            raise ValueError('marginal probe requires production causal K carry and other CHECK=0')
        self.cycle,self.root = cycle,Path(directory)
        self.root.mkdir(parents=True,exist_ok=True)
        self.identity = marginal_identity(cycle.graph,cycle.stride)
        self.private = private_ordinary_cycle(cycle)
        self.cells,self.observations = [],{}
        self.limit = int(os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_MARGIN_LIMIT','32'))
        self.repeats = int(os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_MARGIN_REPEATS','3'))
        if not 1 <= self.limit <= 64 or not 3 <= self.repeats <= 20:
            raise ValueError('bounded marginal diagnostic limits required')

    @torch.inference_mode()
    def run(self,request,prepared,slots,branches,stages):
        n = len(slots)
        candidates = getattr(request,'_repair_margin_branches',set())
        if n < 2 or n-1 not in self.private.shapes or not candidates:
            return
        # Only an actual repair leaf may disappear. Never remove a producer
        # named by another same-role virtual parent in the REAL metadata.
        removable = [i for i,b in enumerate(branches) if b in candidates
            and not any(v.pending_parent_req_pool_idx == -(i+1) for vs in prepared.views for v in vs)]
        if not removable:
            return
        prefix = max(v.seq_len for vs in prepared.views for v in vs)
        key = 'ordinary',n-1,0,context_bucket(prefix)
        self.observations[key] = self.observations.get(key,0)+1
        if len(self.cells) >= self.limit or any(tuple(r['signature']) == key for r in self.cells):
            return
        torch.cuda.synchronize()
        saved = FixedOrdinaryState(self.cycle,prepared,slots)
        before = saved.digest()
        removed = removable[-1]
        measurements = {'without':[],'with':[]}
        expected_banks,expected_kv = None,None
        try:
            for round_id in range(3):
                for mode in ('without','with') if round_id%2 == 0 else ('with','without'):
                    keep = [i for i in range(n) if mode == 'with' or i != removed]
                    target = self.private.shapes[len(keep)]
                    samples = []
                    for sample in range(self.repeats+1):
                        saved.prepare(target,keep)
                        torch.cuda.synchronize()
                        start,done = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        torch.cuda._sleep(8_000_000)
                        start.record()
                        self.private.backend.replay(target.key,target.batches[-1])
                        done.record()
                        done.synchronize()
                        if sample:
                            samples.append(start.elapsed_time(done))
                    if not all(bool(bank.index_select(0,saved.state_ids).isfinite().all()) for bank,_ in saved.banks):
                        raise RuntimeError('nonfinite marginal replay state')
                    measurements[mode].append(statistics.median(samples))
                    if mode == 'with':
                        expected_banks = [b.index_select(0,saved.state_ids).clone() for b,_ in saved.banks]
                        expected_kv = [b.index_select(0,saved.kv_ids).clone() for b,_ in saved.kv]
            saved.restore()
            torch.cuda.synchronize()
            if saved.digest() != before:
                raise RuntimeError('private marginal replay overwrote production inputs')
            hidden_error,kv_error = saved.compare_native(self.cycle,expected_banks,expected_kv)
        finally:
            saved.restore()
            torch.cuda.synchronize()
            if saved.digest() != before:
                raise RuntimeError('marginal core probe did not restore live hidden/KV/input/mapping')
        self.cells.append(dict(signature=list(key),kind='ordinary',normal_without=n-1,tree=0,
            prefix_upper=key[-1],prefix=prefix,removed_branch=branches[removed],
            removed_row=removed,start_stages=list(stages),live_state_restored_exact=True,
            private_full_matches_native=True,native_hidden_max_error=hidden_error,native_KV_max_error=kv_error,
            live_input_sha256=before,without_ms=measurements['without'],with_ms=measurements['with'],
            rounds=3,samples_per_round=self.repeats))
        self.flush()

    def flush(self):
        (self.root/'marginal_core.json').write_text(json.dumps(dict(schema='repair_marginal_core_v1',
            diagnostic_only=True,timing_eligible=False,identity=self.identity,costs=self.cells,
            protocol='Actual ordinary K batch, minus ONE unreferenced repair leaf; no padding. '
                'Native K runner, private inputs/model inputs/attention scratch, three alternating rounds. '
                'Live state restored exactly. Core GPU only; excludes pre/post/CPU staging/critical-path overlap.',
            observations=[dict(signature=list(key),calls=value) for key,value in self.observations.items()]),indent=2))
