"""Native CuTe RMSNorm reduction with Ouro's post-norm consumers fused.

Copyright (c) 2025 by FlashInfer team.
Copyright (c) 2026 ECHO-LoopSpec contributors.
Licensed under the Apache License, Version 2.0; see
https://www.apache.org/licenses/LICENSE-2.0 .

Derived from FlashInfer RMSNormKernel/FusedAddRMSNormKernel. Keep their thread-
value layout, row reduction and narrow rounding boundary. D2048 only; no CUDA
source compiler, standalone norm scratch or changes to loaded parameters.
"""
from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import (
    get_cutlass_dtype, get_sm_version, _torch_dtype_to_str,
    row_reduce_sum_multirow, predicate_k,
)


class OuroNormConsumer(RMSNormKernel):
    def __init__(self, dtype, second, sm_version):
        super().__init__(dtype, 2048, sm_version=sm_version)
        self.second = second
        if self.cluster_n != 1 or self.threads_per_row != 32:
            raise ValueError('Ouro norm requires the native D2048 single-warp row layout')

    @cute.jit
    def __call__(self, mX: cute.Tensor, mR: cute.Tensor, mW: cute.Tensor,
                 mNext: cute.Tensor, mY: cute.Tensor, M: Int32, eps: Float32,
                 next_eps: Float32, stream):
        shape, stride = self._make_tv_layout(self.threads_per_row, self.rows_per_block,
                                             self.vec_size, self.num_vec_blocks)
        tv = cute.make_layout(shape, stride=stride)
        tile = (self.rows_per_block, self.cols_per_tile)
        self.kernel(mX, mR, mW, mNext, mY, M, eps, next_eps, tv, tile).launch(
            grid=[cute.ceil_div(M, self.rows_per_block), 1, 1],
            block=[self.num_threads, 1, 1], smem=self._smem_size_in_bytes(),
            stream=stream, use_pdl=False)

    @cute.kernel
    def kernel(self, mX: cute.Tensor, mR: cute.Tensor, mW: cute.Tensor,
               mNext: cute.Tensor, mY: cute.Tensor, M: Int32, eps: Float32,
               next_eps: Float32, tv: cute.Layout, tile: cute.Shape):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_async_copy):
            sX = smem.allocate_tensor(mX.element_type,
                cute.make_ordered_layout(tile, order=(1, 0)), byte_alignment=16)
        reduction = smem.allocate_tensor(Float32,
            cute.make_layout((self.rows_per_block, self.warps_per_row)), byte_alignment=4)
        identity = cute.make_identity_tensor(mX.shape)
        gX = cute.local_tile(mX, tile, (block, 0))
        gR = cute.local_tile(mR, tile, (block, 0))
        gY = cute.local_tile(mY, tile, (block, 0))
        coords = cute.local_tile(identity, tile, (block, 0))
        w_layout = cute.prepend(mW.layout, cute.make_layout((tile[0],), stride=(0,)))
        gW = cute.local_tile(cute.make_tensor(mW.iterator, w_layout), tile, (0, 0))
        next_layout = cute.prepend(mNext.layout, cute.make_layout((tile[0],), stride=(0,)))
        gNext = cute.local_tile(cute.make_tensor(mNext.iterator, next_layout), tile, (0, 0))
        sync = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),
                                   mX.element_type, num_bits_per_copy=self.copy_bits)
        if cutlass.const_expr(self.use_async_copy):
            asynchronous = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(),
                mX.element_type, num_bits_per_copy=self.copy_bits)
            load_copy = cute.make_tiled_copy(asynchronous, tv, tile)
        else:
            load_copy = cute.make_tiled_copy(sync, tv, tile)
        copy = cute.make_tiled_copy(sync, tv, tile)
        load_thread, thread = load_copy.get_slice(tid), copy.get_slice(tid)
        tX = load_thread.partition_S(gX)
        tCoords = load_thread.partition_S(coords)
        rX = cute.make_fragment_like(tX)
        if cutlass.const_expr(self.use_async_copy):
            tShared = load_thread.partition_D(sX)
        tW = thread.partition_S(gW)
        rW = cute.make_fragment_like(tW)
        rWAligned = load_thread.retile(rW)
        tR = thread.partition_S(gR)
        rR = cute.make_fragment_like(tR)
        rRAligned = load_thread.retile(rR)
        tY = thread.partition_D(gY)
        rY = cute.make_fragment_like(tY)
        valid_x = predicate_k(tCoords, limit=self.H)
        valid_w = predicate_k(thread.partition_S(coords), limit=self.H)
        row = tCoords[(0, 0), 0, 0][0]
        rR.store(cute.zeros_like(rR, dtype=mR.element_type))
        if row < M:
            cute.copy(sync, tR, rR, pred=valid_w)
        if cutlass.const_expr(self.use_async_copy):
            if row < M:
                cute.copy(asynchronous, tX, tShared, pred=valid_x)
            cute.arch.cp_async_commit_group()
            cute.copy(sync, tW, rW, pred=valid_w)
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(tShared, rX)
        else:
            rX.store(cute.zeros_like(rX, dtype=mX.element_type))
            if row < M:
                cute.copy(sync, tX, rX, pred=valid_x)
            cute.copy(sync, tW, rW, pred=valid_w)
        x = rX.load().to(Float32)
        square = x * x
        sum_sq = row_reduce_sum_multirow(square, self.threads_per_row, reduction, None, 1)
        inverse = cute.math.rsqrt(sum_sq / Float32(self.H) + eps, fastmath=True)
        cute.arch.barrier()
        if cutlass.const_expr(self.use_async_copy):
            cute.autovec_copy(tShared, rX)
            x = rX.load().to(Float32)
        w = rWAligned.load().to(Float32)
        normalized = (x * inverse * (w + Float32(0.))).to(mX.element_type).to(Float32)
        added = normalized + rRAligned.load().to(Float32)
        if cutlass.const_expr(self.second):
            # Keep the native residual update separate from its full FP32
            # sum used by the second norm (no premature residual cast).
            rY.store(added.to(mR.element_type))
            if row < M:
                cute.copy(sync, rY, thread.partition_D(gR), pred=valid_w)
            sum_sq = row_reduce_sum_multirow(added * added, self.threads_per_row,
                                             reduction, None, 1)
            inverse = cute.math.rsqrt(sum_sq / Float32(self.H) + next_eps, fastmath=True)
            cute.arch.barrier()
            tNext = thread.partition_S(gNext)
            rNext = cute.make_fragment_like(tNext)
            cute.copy(sync, tNext, rNext, pred=valid_w)
            wn = load_thread.retile(rNext).load().to(Float32)
            result = added * inverse * (wn + Float32(0.))
        else:
            result = added
        rY.store(result.to(mY.element_type))
        if row < M:
            cute.copy(sync, rY, tY, pred=valid_x)


@lru_cache(maxsize=16)
def compiled_norm(dtype_str, second, sm_version):
    dtype = get_cutlass_dtype(dtype_str)
    kernel = OuroNormConsumer(dtype, second, sm_version)
    m = cute.sym_int()
    x = cute.runtime.make_fake_compact_tensor(dtype, (m, 2048),
        stride_order=(1, 0), assumed_align=128)
    weight = cute.runtime.make_fake_compact_tensor(dtype, (2048,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(kernel, x, x, weight, weight, x, Int32(1),
        Float32(1e-6), Float32(1e-6), stream, options='--enable-tvm-ffi')


def launch_norm(x, residual, weight, next_weight, out, eps, next_eps, second):
    kernel = compiled_norm(_torch_dtype_to_str(x.dtype), second, get_sm_version(x.device))
    kernel(x, residual, weight, next_weight, out, x.shape[0], eps, next_eps)
