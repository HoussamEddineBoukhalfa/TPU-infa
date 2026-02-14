# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused KV cache update + MLA Ragged Paged Attention kernel for TPU.

This kernel fuses the KV cache update and attention computation into a single
Pallas kernel, eliminating the redundant HBM round-trip for new KV tokens.

In the unfused version:
  1. update_kv_cache() writes new tokens to HBM cache
  2. Attention kernel reads those same tokens back from HBM

In this fused version:
  1. New KV tokens are kept in VMEM and used directly for attention
  2. New KV tokens are written to cache pages AFTER attention computation
  3. Old KV tokens are still fetched from HBM cache as before

This saves one full HBM read for every new token, which is especially
beneficial during prefill when many new tokens are processed.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.ragged_paged_attention.v3.util import (
    align_to, cdiv, get_dtype_packing)

# Reuse shared utilities from the unfused kernel.
from tpu_inference.kernels.mla.v1.kernel import (
    DEFAULT_MASK_VALUE,
    DEFAULT_VMEM_LIMIT_BYTES,
    get_kv_cache_shape,
    static_validate_inputs,
    dynamic_validate_inputs,
    prepare_q_inputs,
    prepare_kv_inputs,
    prepare_outputs,
)


def _mla_fused_ragged_paged_attention_kernel(
    # Prefetch (scalar prefetch - stored in SMEM)
    kv_lens_ref,            # [max_num_seqs]
    page_indices_ref,       # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,          # [max_num_seqs + 1]
    distribution_ref,       # [3] (decode_end, prefill_end, mixed_end)
    sem_ids_ref,            # [4] (bq_sem_idx, bkv_sem_idx, bo_sem_idx, bkv_update_sem_idx)
    bo_ids_ref,             # [4] (bo_sem_0_seq_idx, bo_sem_1_seq_idx, bo_sem_0_bo_idx, bo_sem_1_bo_idx)
    bkv_update_ids_ref,     # [6] (bkv_sem_0_seq_idx, bkv_sem_1_seq_idx, bkv_sem_0_offset, bkv_sem_1_offset, bkv_sem_0_sz, bkv_sem_1_sz)
    # Input (HBM references)
    ql_nope_hbm_ref,        # [max_num_tokens, num_q_heads_per_q_packing, q_packing, lkv_dim]
    q_pe_hbm_ref,           # [max_num_tokens, num_q_heads_per_q_packing, q_packing, r_dim]
    new_kv_c_hbm_ref,       # [max_num_tokens_per_kv_packing, kv_packing, lkv_dim]
    new_k_pe_hbm_ref,       # [max_num_tokens_per_kv_packing, kv_packing, r_dim]
    cache_kv_hbm_ref,       # [total_num_pages, page_size_per_kv_packing, kv_packing, lkv_dim + r_dim]
    # Output (HBM references)
    o_hbm_ref,              # [max_num_tokens, num_q_heads_per_q_packing, q_packing, lkv_dim]
    updated_cache_kv_hbm_ref,  # [total_num_pages, page_size_per_kv_packing, kv_packing, lkv_dim + r_dim]
    # Scratch (VMEM buffers)
    bkvc_x2_ref,            # [2, bkv_sz_per_kv_packing, kv_packing, lkv_dim]
    bkpe_x2_ref,            # [2, bkv_sz_per_kv_packing, kv_packing, r_dim]
    bq_nope_x2_ref,         # [2, bq_sz, num_q_heads_per_q_packing, q_packing, lkv_dim]
    bq_rope_x2_ref,         # [2, bq_sz, num_q_heads_per_q_packing, q_packing, r_dim]
    bo_x2_ref,              # [2, bq_sz, num_q_heads_per_q_packing, q_packing, lkv_dim]
    # VMEM buffer for new KV tokens (used for fused attention + cache update)
    new_kvc_vmem_ref,       # [bq_sz_per_kv_packing, kv_packing, lkv_dim]
    new_kpe_vmem_ref,       # [bq_sz_per_kv_packing, kv_packing, r_dim]
    sems,                   # [5, 2] - added 1 extra pair for new KV DMA
    l_ref,                  # [bq_sz * num_q_heads, 128]
    m_ref,                  # [bq_sz * num_q_heads, 128]
    acc_ref,                # [bq_sz * num_q_heads, lkv_dim]
    *,
    sm_scale: float,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    mask_value: float = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    bkv_p,
    bq_sz,
    debug_mode: bool = False,
):
    """Fused MLA RPA kernel: KV cache update + attention in one pass.

    Key difference from unfused kernel:
    - New KV tokens are fetched once from HBM into VMEM
    - Used directly in attention (no cache round-trip)
    - Written to cache pages after attention is done for each sequence
    """
    assert ql_nope_hbm_ref.shape == o_hbm_ref.shape
    nope_dim = ql_nope_hbm_ref.shape[-1]
    pe_dim = q_pe_hbm_ref.shape[-1]
    assert nope_dim + pe_dim == cache_kv_hbm_ref.shape[-1]

    _, num_q_heads_per_q_packing, q_packing, lkv_dim = ql_nope_hbm_ref.shape
    r_dim = q_pe_hbm_ref.shape[-1]
    num_q_heads = num_q_heads_per_q_packing * q_packing
    total_num_pages, page_size_per_kv_packing, kv_packing, _ = (
        cache_kv_hbm_ref.shape)
    max_num_seqs = kv_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]

    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    q_dtype = ql_nope_hbm_ref.dtype
    kv_dtype = cache_kv_hbm_ref.dtype
    assert q_pe_hbm_ref.dtype == q_dtype
    assert o_hbm_ref.dtype == q_dtype
    assert get_dtype_packing(q_dtype) == q_packing
    assert get_dtype_packing(kv_dtype) == kv_packing
    assert lkv_dim % 128 == 0
    assert r_dim % 128 == 0
    bkv_sz_per_kv_packing = bkv_p * page_size_per_kv_packing
    bkv_sz = bkv_sz_per_kv_packing * kv_packing
    page_size = page_size_per_kv_packing * kv_packing
    seq_idx = pl.program_id(0)
    num_seqs = pl.num_programs(0)
    decode_end = distribution_ref[0]
    prefill_end = distribution_ref[1]
    mixed_end = distribution_ref[2]

    q_start = cu_q_lens_ref[seq_idx]
    q_end = cu_q_lens_ref[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq_idx]

    # The index of the first new (uncached) token in the KV sequence.
    # Tokens [0, first_new_token_idx) are OLD (in cache).
    # Tokens [first_new_token_idx, kv_len) are NEW (from new_kv_c/new_k_pe).
    first_new_token_idx = kv_len - q_len

    def debug_print(msg, *args):
        if debug_mode:
            pl.debug_print(msg, *args)

    debug_print("[Fused RPA debug] ======= seq_idx={}", seq_idx)
    debug_print("[Fused RPA debug] q_start={}, q_end={}, q_len={}", q_start, q_end, q_len)
    debug_print("[Fused RPA debug] kv_len={}, first_new_token_idx={}", kv_len, first_new_token_idx)

    # =========================================================================
    # Helper: Flash Attention (same as unfused kernel)
    # =========================================================================
    def flash_attention(
        ql_nope,  # [actual_bq_sz * num_q_heads, lkv_dim]
        q_pe,     # [actual_bq_sz * num_q_heads, r_dim]
        kv_c,     # [bkv_sz, lkv_dim]
        k_pe,     # [bkv_sz, r_dim]
        *,
        bq_idx,
        bkv_idx,
    ):
        assert len(ql_nope.shape) == 2
        assert len(q_pe.shape) == 2
        assert len(kv_c.shape) == 2
        assert len(k_pe.shape) == 2
        assert ql_nope.shape[0] % num_q_heads == 0
        assert ql_nope.shape[0] == q_pe.shape[0]
        assert q_pe.shape[0] % bq_sz == 0
        assert ql_nope.shape[1] == lkv_dim
        assert q_pe.shape[1] == r_dim
        assert kv_c.shape == (bkv_sz, lkv_dim)
        assert k_pe.shape == (bkv_sz, r_dim)
        head_l_ref = l_ref.at[:ql_nope.shape[0]]
        head_m_ref = m_ref.at[:ql_nope.shape[0]]
        head_acc_ref = acc_ref.at[:ql_nope.shape[0]]

        def load_with_init(ref, init_val):
            return jnp.where(bkv_idx == 0, jnp.full_like(ref, init_val),
                             ref[...])

        # FlashAttention-2 forward pass.
        s_nope = jnp.einsum("nd,md->nm",
                            ql_nope,
                            kv_c,
                            preferred_element_type=jnp.float32)
        s_pe = jnp.einsum("nd,md->nm",
                          q_pe,
                          k_pe,
                          preferred_element_type=jnp.float32)
        s = s_nope + s_pe
        s *= sm_scale
        if k_scale is not None:
            s *= k_scale
        if q_scale is not None:
            s *= q_scale

        q_span = (kv_len - q_len + bq_idx * bq_sz +
                  lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads)
        k_span = bkv_idx * bkv_sz + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        mask = q_span < k_span
        if sliding_window is not None:
            mask = jnp.logical_or(mask, q_span - sliding_window >= k_span)

        if soft_cap is not None:
            s = soft_cap * jnp.tanh(s / soft_cap)
        s = jnp.where(mask, mask_value, s)
        s_rowmax = jnp.max(s, axis=1, keepdims=True)
        m_prev = load_with_init(head_m_ref, -jnp.inf)
        m_curr = jnp.maximum(m_prev, s_rowmax)
        head_m_ref[...] = m_curr
        p = jnp.exp(s - broadcast_minor(m_curr, s.shape))

        pv = jnp.einsum("nm,md->nd",
                        p,
                        kv_c,
                        preferred_element_type=jnp.float32)
        if v_scale is not None:
            pv *= v_scale

        p_rowsum = jnp.sum(p, axis=1, keepdims=True)
        exp_m_diff = jnp.exp(m_prev - m_curr)
        l_prev = load_with_init(head_l_ref, 0.0)
        l_curr = exp_m_diff * l_prev + p_rowsum
        head_l_ref[...] = l_curr
        o_prev = load_with_init(head_acc_ref, 0.0)
        o_curr = broadcast_minor(exp_m_diff, o_prev.shape) * o_prev + pv
        head_acc_ref[...] = o_curr

    # =========================================================================
    # Helper: Async copy wrapper
    # =========================================================================
    def _async_copy(src, dst, sem, wait):
        if debug_mode:
            return
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    # =========================================================================
    # Helper: Fetch KV block from cache (OLD tokens only)
    # =========================================================================
    def _fetch_bkv_from_cache(seq_idx, bkv_idx, bkv_sem_idx, *, wait=False):
        """Fetch a block of OLD KV tokens from the paged cache in HBM."""
        sem = sems.at[0, bkv_sem_idx]
        bkvc_vmem_ref = bkvc_x2_ref.at[bkv_sem_idx]
        bkvpe_vmem_ref = bkpe_x2_ref.at[bkv_sem_idx]
        reshaped_cache_hbm_ref = cache_kv_hbm_ref.reshape(
            total_num_pages * page_size_per_kv_packing,
            *cache_kv_hbm_ref.shape[2:],
        )
        kv_len = kv_lens_ref[seq_idx]
        kv_len_start = bkv_idx * bkv_sz
        kv_p_start = bkv_idx * bkv_p

        kv_left = kv_len - kv_len_start
        kv_left_per_kv_packing = cdiv(kv_left, kv_packing)
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        debug_print(
            "[Fused RPA debug]"
            f" -----------{'wait' if wait else 'start'}_fetch_bkv_from_cache-----------")
        debug_print("[Fused RPA debug] seq_idx={}, bkv_idx={}", seq_idx, bkv_idx)

        def loop_body(i, _):
            sz_per_kv_packing = jnp.minimum(
                page_size_per_kv_packing,
                kv_left_per_kv_packing - i * page_size_per_kv_packing,
            )
            _async_copy(
                reshaped_cache_hbm_ref.at[pl.ds(
                    page_indices_ref[page_indices_offset + i] *
                    page_size_per_kv_packing,
                    sz_per_kv_packing,
                ), ..., :nope_dim],
                bkvc_vmem_ref.at[pl.ds(i * page_size_per_kv_packing,
                                       sz_per_kv_packing)],
                sem,
                wait,
            )
            _async_copy(
                reshaped_cache_hbm_ref.at[pl.ds(
                    page_indices_ref[page_indices_offset + i] *
                    page_size_per_kv_packing,
                    sz_per_kv_packing,
                ), ..., nope_dim:],
                bkvpe_vmem_ref.at[pl.ds(i * page_size_per_kv_packing,
                                        sz_per_kv_packing)],
                sem,
                wait,
            )

        actual_bkv_p = jnp.minimum(cdiv(kv_left, page_size), bkv_p)
        lax.fori_loop(0, actual_bkv_p, loop_body, None, unroll=False)

    # =========================================================================
    # Helper: Fetch NEW KV tokens from input HBM buffers into VMEM
    # =========================================================================
    def _fetch_new_kv(seq_idx, *, wait=False):
        """Fetch new KV tokens from new_kv_c_hbm_ref / new_k_pe_hbm_ref into
        the dedicated new_kvc_vmem_ref / new_kpe_vmem_ref VMEM buffers.

        These are the tokens that the unfused kernel would write to cache first
        and then read back. We skip that round-trip.
        """
        sem = sems.at[3, 0]
        q_start_kv = cu_q_lens_ref[seq_idx]
        q_end_kv = cu_q_lens_ref[seq_idx + 1]
        q_len_kv = q_end_kv - q_start_kv
        # new_kv_c_hbm_ref is packed: [max_num_tokens_per_kv_packing, kv_packing, lkv_dim]
        # Each row of kv_packing covers kv_packing tokens.
        sz_per_kv_packing = cdiv(q_len_kv, kv_packing)

        debug_print(
            "[Fused RPA debug]"
            f" -----------{'wait' if wait else 'start'}_fetch_new_kv-----------")
        debug_print("[Fused RPA debug] seq_idx={}, q_start_kv={}, sz={}", seq_idx, q_start_kv, sz_per_kv_packing)

        _async_copy(
            new_kv_c_hbm_ref.at[pl.ds(q_start_kv // kv_packing, sz_per_kv_packing)],
            new_kvc_vmem_ref.at[pl.ds(0, sz_per_kv_packing)],
            sem,
            wait,
        )
        _async_copy(
            new_k_pe_hbm_ref.at[pl.ds(q_start_kv // kv_packing, sz_per_kv_packing)],
            new_kpe_vmem_ref.at[pl.ds(0, sz_per_kv_packing)],
            sem,
            wait,
        )

    # =========================================================================
    # Helper: Write new KV tokens from VMEM to their cache pages in HBM
    # =========================================================================
    def _write_new_kv_to_cache(seq_idx, *, wait=False):
        """After attention is computed, write new tokens to the KV cache for
        future use by subsequent decoding steps.

        This performs the same operation as update_kv_cache() but inside the
        kernel, writing from VMEM buffers instead of from HBM inputs.
        """
        sem = sems.at[4, 0]
        kv_len_i = kv_lens_ref[seq_idx]
        q_start_i = cu_q_lens_ref[seq_idx]
        q_end_i = cu_q_lens_ref[seq_idx + 1]
        q_len_i = q_end_i - q_start_i
        first_new = kv_len_i - q_len_i

        reshaped_updated_cache_ref = updated_cache_kv_hbm_ref.reshape(
            total_num_pages * page_size_per_kv_packing,
            *updated_cache_kv_hbm_ref.shape[2:],
        )

        debug_print(
            "[Fused RPA debug]"
            f" -----------{'wait' if wait else 'start'}_write_new_kv_to_cache-----------")
        debug_print("[Fused RPA debug] seq_idx={}, first_new={}, q_len={}", seq_idx, first_new, q_len_i)

        # Write token by token (in kv_packing granularity).
        # For each new token, compute its target page and position.
        num_new_per_kv_packing = cdiv(q_len_i, kv_packing)

        def write_loop_body(j, _):
            # Token index in the kv sequence
            token_idx = first_new + j * kv_packing
            page_num_in_seq = token_idx // page_size
            page_indices_offset = seq_idx * pages_per_seq
            page_idx = page_indices_ref[page_indices_offset + page_num_in_seq]
            row_in_page = (token_idx % page_size) // kv_packing

            # Size to copy (might be less than 1 for last partial row)
            sz = jnp.minimum(1, num_new_per_kv_packing - j)

            # Write kv_c part (nope dimensions)
            _async_copy(
                new_kvc_vmem_ref.at[pl.ds(j, sz)],
                reshaped_updated_cache_ref.at[pl.ds(
                    page_idx * page_size_per_kv_packing + row_in_page,
                    sz,
                ), ..., :nope_dim],
                sem,
                wait,
            )
            # Write k_pe part (rope dimensions)
            _async_copy(
                new_kpe_vmem_ref.at[pl.ds(j, sz)],
                reshaped_updated_cache_ref.at[pl.ds(
                    page_idx * page_size_per_kv_packing + row_in_page,
                    sz,
                ), ..., nope_dim:],
                sem,
                wait,
            )

        lax.fori_loop(0, num_new_per_kv_packing, write_loop_body, None, unroll=False)

    # =========================================================================
    # Helper: Fetch Q block (same as unfused)
    # =========================================================================
    def _fetch_bq(seq_idx, bq_idx, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        bq_nope_vmem_ref = bq_nope_x2_ref.at[bq_sem_idx]
        bq_rope_vmem_ref = bq_rope_x2_ref.at[bq_sem_idx]

        q_len_start = cu_q_lens_ref[seq_idx] + bq_idx * bq_sz
        q_end_val = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end_val - q_len_start)

        _async_copy(
            ql_nope_hbm_ref.at[pl.ds(q_len_start, sz)],
            bq_nope_vmem_ref.at[pl.ds(0, sz)],
            sem,
            wait,
        )
        _async_copy(
            q_pe_hbm_ref.at[pl.ds(q_len_start, sz)],
            bq_rope_vmem_ref.at[pl.ds(0, sz)],
            sem,
            wait,
        )

    # =========================================================================
    # Helper: Send output block (same as unfused)
    # =========================================================================
    def _send_bo(seq_idx, bo_idx, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bo_idx * bq_sz
        q_end_val = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end_val - q_len_start)

        _async_copy(
            vmem_ref.at[pl.ds(0, sz)],
            o_hbm_ref.at[pl.ds(q_len_start, sz)],
            sem,
            wait,
        )

    # =========================================================================
    # Convenience wrappers
    # =========================================================================
    def start_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv_from_cache(seq_idx, bkv_idx, bkv_sem_idx)

    def wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv_from_cache(seq_idx, bkv_idx, bkv_sem_idx, wait=True)

    def start_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx)

    def wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx, wait=True)

    def start_send_bo(seq_idx, bo_idx, bo_sem_idx):
        bo_ids_ref[bo_sem_idx] = seq_idx
        bo_ids_ref[bo_sem_idx + 2] = bo_idx
        _send_bo(seq_idx, bo_idx, bo_sem_idx)

    def wait_send_bo(bo_sem_idx):
        old_seq_idx = bo_ids_ref[bo_sem_idx]
        old_bo_idx = bo_ids_ref[bo_sem_idx + 2]

        @pl.when(jnp.logical_and(0 <= old_seq_idx, old_seq_idx <= seq_idx))
        def _():
            _send_bo(old_seq_idx, old_bo_idx, bo_sem_idx, wait=True)

    # =========================================================================
    # Helper: Load Q/KV from VMEM scratch into vectors for compute
    # =========================================================================
    def load_bq(bq_sem_idx, *, actual_bq_sz=bq_sz):
        q_nope_ref = (bq_nope_x2_ref.bitcast(
            jnp.uint32).at[bq_sem_idx].reshape(
                bq_sz * num_q_heads_per_q_packing, lkv_dim))
        q_nope_vec = pltpu.bitcast(
            q_nope_ref[:actual_bq_sz * num_q_heads_per_q_packing],
            q_dtype,
        )
        q_rope_ref = (bq_rope_x2_ref.bitcast(
            jnp.uint32).at[bq_sem_idx].reshape(
                bq_sz * num_q_heads_per_q_packing, r_dim))
        q_rope_vec = pltpu.bitcast(
            q_rope_ref[:actual_bq_sz * num_q_heads_per_q_packing],
            q_dtype,
        )
        return q_nope_vec, q_rope_vec

    def load_bkv(bkv_sem_idx, *, bkvc_mask, bkpe_mask):
        bkvc_ref = (bkvc_x2_ref.bitcast(jnp.uint32).at[bkv_sem_idx].reshape(
            bkv_sz_per_kv_packing, lkv_dim))
        bkvc_vec = pltpu.bitcast(bkvc_ref[...], kv_dtype)
        bkvc_vec = lax.select(bkvc_mask, bkvc_vec, jnp.zeros_like(bkvc_vec))

        bkpe_ref = (bkpe_x2_ref.bitcast(jnp.uint32).at[bkv_sem_idx].reshape(
            bkv_sz_per_kv_packing, r_dim))
        bkpe_vec = pltpu.bitcast(bkpe_ref[...], kv_dtype)
        bkpe_vec = lax.select(bkpe_mask, bkpe_vec, jnp.zeros_like(bkpe_vec))

        return bkvc_vec, bkpe_vec

    def broadcast_minor(src, shape):
        if src.shape == shape:
            return src
        assert src.shape[:-1] == shape[:-1]
        assert src.shape[-1] % 128 == 0
        target_minor = align_to(shape[-1], src.shape[-1])
        return jnp.concatenate(
            [src for _ in range(target_minor // src.shape[-1])],
            axis=-1)[..., :shape[-1]]

    # =========================================================================
    # Helper: Load new KV tokens from VMEM into the bkv double buffer
    #
    # This is the CORE FUSION LOGIC. When a bkv block overlaps with new tokens,
    # we fill the overlapping portion from new_kvc_vmem_ref / new_kpe_vmem_ref
    # instead of fetching from the cache.
    # =========================================================================
    def _overlay_new_kv_into_bkv(bkv_sem_idx, bkv_idx):
        """Overlay new KV tokens into the bkv double buffer.

        For a given bkv block [bkv_start, bkv_end), if any token positions
        fall in [first_new_token_idx, kv_len), those tokens are NEW and should
        be sourced from new_kvc_vmem_ref / new_kpe_vmem_ref instead of from
        cache.

        This function writes the new tokens directly into the bkv double buffer
        after the cache fetch has populated the old tokens.
        """
        bkv_start = bkv_idx * bkv_sz
        bkv_end = bkv_start + bkv_sz

        # Determine overlap between [bkv_start, bkv_end) and [first_new_token_idx, kv_len)
        overlap_start = jnp.maximum(bkv_start, first_new_token_idx)
        overlap_end = jnp.minimum(bkv_end, kv_len)
        has_overlap = overlap_start < overlap_end

        @pl.when(has_overlap)
        def _():
            # Position within the bkv block where new tokens start
            dst_offset_in_bkv = (overlap_start - bkv_start) // kv_packing
            # Position within new_kvc_vmem_ref where these tokens are
            src_offset_in_new = (overlap_start - first_new_token_idx) // kv_packing
            num_rows = cdiv(overlap_end - overlap_start, kv_packing)

            bkvc_vmem_ref = bkvc_x2_ref.at[bkv_sem_idx]
            bkpe_vmem_ref = bkpe_x2_ref.at[bkv_sem_idx]

            # Copy from new KV VMEM buffers into the bkv double buffer
            # This is a VMEM-to-VMEM copy (very fast, no HBM round-trip!)
            bkvc_vmem_ref.at[pl.ds(dst_offset_in_bkv, num_rows)][...] = (
                new_kvc_vmem_ref.at[pl.ds(src_offset_in_new, num_rows)][...])
            bkpe_vmem_ref.at[pl.ds(dst_offset_in_bkv, num_rows)][...] = (
                new_kpe_vmem_ref.at[pl.ds(src_offset_in_new, num_rows)][...])

    # =========================================================================
    # Process: Main attention loop (fused version)
    # =========================================================================
    def process(static_q_len=None):
        num_bkv = cdiv(kv_len, bkv_sz)
        if static_q_len is None:
            actual_bq_sz = bq_sz
            num_bq = cdiv(q_len, actual_bq_sz)
        else:
            actual_bq_sz = min(bq_sz, static_q_len)
            num_bq = cdiv(static_q_len, actual_bq_sz)

        def get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx):
            next_bq_idx = bq_idx + 1
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + 1, seq_idx)
            next_bq_sem_idx = lax.select(bq_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bq_sem_idx

        def get_next_bkv_ids(seq_idx, bq_idx, bkv_idx, bkv_sem_idx):
            next_bkv_idx = bkv_idx + 1
            is_last_bkv = next_bkv_idx == num_bkv
            next_bkv_idx = lax.select(is_last_bkv, 0, next_bkv_idx)
            next_bq_idx = lax.select(is_last_bkv, bq_idx + 1, bq_idx)
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + 1, seq_idx)
            next_bkv_sem_idx = lax.select(bkv_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bkv_idx, next_bkv_sem_idx

        def compute_with_bq(bq_idx, _):
            bq_sem_idx = sem_ids_ref[0]
            next_seq_idx, next_bq_idx, next_bq_sem_idx = get_next_bq_ids(
                seq_idx, bq_idx, bq_sem_idx)

            # Prefetch next bq
            @pl.when(next_seq_idx < num_seqs)
            def prefetch_next_bq():
                sem_ids_ref[0] = next_bq_sem_idx
                start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            def compute_with_bkv(bkv_idx, _):
                # Create bitmask for KV.
                assert bkv_sz % kv_packing == 0
                actual_bkv_sz = jnp.minimum(bkv_sz, kv_len - bkv_idx * bkv_sz)
                bkvc_shape = (bkv_sz, lkv_dim)
                bkvc_mask = (lax.broadcasted_iota(jnp.int32, bkvc_shape, 0)
                             < actual_bkv_sz)
                bkpe_shape = (bkv_sz, r_dim)
                bkpe_mask = (lax.broadcasted_iota(jnp.int32, bkpe_shape, 0)
                             < actual_bkv_sz)

                # Get next bkv ids.
                bkv_sem_idx = sem_ids_ref[1]
                next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                    seq_idx, bq_idx, bkv_idx, bkv_sem_idx)

                # Prefetch next bkv
                @pl.when(next_seq_idx < num_seqs)
                def prefetch_next_bkv():
                    sem_ids_ref[1] = next_bkv_sem_idx
                    start_fetch_bkv(next_seq_idx, next_bkv_idx,
                                    next_bkv_sem_idx)

                # Wait for cur bq if not ready yet
                @pl.when(bkv_idx == 0)
                def wait_cur_bq():
                    wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)

                # Wait for cur bkv (old tokens from cache)
                wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

                # === FUSION POINT ===
                # After loading old KV from cache, overlay new KV tokens
                # from VMEM. This replaces the need to read new tokens
                # from cache (since they were never written there yet).
                _overlay_new_kv_into_bkv(bkv_sem_idx, bkv_idx)

                debug_print(
                    "[Fused RPA debug] -----------flash attention-----------")
                debug_print("[Fused RPA debug] seq_idx={}, bq_idx={}, bkv_idx={}",
                            seq_idx, bq_idx, bkv_idx)
                if debug_mode:
                    return

                # Flash attention with fused KV data
                bkvc, bkpe = load_bkv(bkv_sem_idx,
                                      bkvc_mask=bkvc_mask,
                                      bkpe_mask=bkpe_mask)
                bq_nope_vec, bq_pe_vec = load_bq(bq_sem_idx,
                                                 actual_bq_sz=actual_bq_sz)
                flash_attention(
                    bq_nope_vec,
                    bq_pe_vec,
                    bkvc,
                    bkpe,
                    bq_idx=bq_idx,
                    bkv_idx=bkv_idx,
                )

            lax.fori_loop(0, num_bkv, compute_with_bkv, None, unroll=False)

            # Load acc and calculate final output.
            acc = acc_ref[...]
            l = broadcast_minor(l_ref[...], acc.shape)  # noqa
            out = (lax.div(acc, l) if q_dtype == jnp.float32 else
                   (acc * pl.reciprocal(l, approx=True)).astype(q_dtype))

            # Wait for previous bo to be fully sent before storing new bo.
            bo_sem_idx = sem_ids_ref[2]
            sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)
            wait_send_bo(bo_sem_idx)

            # Store output from acc to bo.
            bo_x2_ref.at[bo_sem_idx].bitcast(jnp.int32).reshape(
                bq_sz * num_q_heads_per_q_packing,
                lkv_dim,
            )[...] = pltpu.bitcast(out, jnp.int32)

            # Send cur bo
            start_send_bo(seq_idx, bq_idx, bo_sem_idx)

        lax.fori_loop(0, num_bq, compute_with_bq, None, unroll=False)

        # === FUSED CACHE UPDATE ===
        # After attention is done for this sequence, write the new KV tokens
        # from VMEM to their cache pages so future sequences can use them.
        _write_new_kv_to_cache(seq_idx)

    ### ------- Kernel start ------- ###

    @pl.when(seq_idx == 0)
    def prologue():
        start_fetch_bq(0, 0, 0)
        start_fetch_bkv(0, 0, 0)
        # Prefetch new KV for the first sequence
        _fetch_new_kv(0)

    # Wait for new KV to arrive before processing
    _fetch_new_kv(seq_idx, wait=True)

    @pl.when(seq_idx < decode_end)
    def process_decode():
        process(static_q_len=1)

    @pl.when(jnp.logical_and(decode_end <= seq_idx, seq_idx < prefill_end))
    def process_prefill():
        process(static_q_len=chunk_prefill_size)

    @pl.when(jnp.logical_and(prefill_end <= seq_idx, seq_idx < mixed_end))
    def process_mixed():
        process()

    # After processing this sequence, start prefetching new KV for next sequence
    @pl.when(seq_idx + 1 < num_seqs)
    def prefetch_next_new_kv():
        _fetch_new_kv(seq_idx + 1)

    # Wait for the cache update DMA to finish before moving on
    @pl.when(seq_idx < num_seqs)
    def wait_cache_update():
        _write_new_kv_to_cache(seq_idx, wait=True)

    @pl.when(seq_idx == num_seqs - 1)
    def epilogue():
        for i in range(2):
            wait_send_bo(i)

    ### ------- Kernel end ------- ###


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "sliding_window",
        "soft_cap",
        "mask_value",
        "q_scale",
        "k_scale",
        "v_scale",
        "chunk_prefill_size",
        "num_kv_pages_per_block",
        "num_queries_per_block",
        "vmem_limit_bytes",
        "debug_mode",
    ),
    donate_argnames=("cache_kv"),
)
def mla_fused_ragged_paged_attention(
    ql_nope: jax.Array,   # [max_num_tokens, actual_num_q_heads, actual_lkv_dim]
    q_pe: jax.Array,      # [max_num_tokens, actual_num_q_heads, actual_r_dim]
    new_kv_c: jax.Array,  # [max_num_tokens, actual_lkv_dim]
    new_k_pe: jax.Array,  # [max_num_tokens, actual_r_dim]
    cache_kv: jax.Array,  # [total_num_pages, page_size_per_kv_packing, kv_packing, lkv_dim + r_dim]
    kv_lens: jax.Array,   # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,     # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    mask_value: float | None = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    debug_mode: bool = False,
) -> tuple[
        jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_lkv_dim]
        jax.Array,  # [total_num_pages, page_size_per_kv_packing, kv_packing, lkv_dim + r_dim]
]:
    """Fused MLA ragged paged attention: KV cache update + attention in one kernel.

    This is a drop-in replacement for mla_ragged_paged_attention() that fuses
    the KV cache update into the attention kernel, eliminating redundant HBM
    traffic for new KV tokens.

    Args:
      ql_nope: concatenated query content (no position encoding) for all seqs.
      q_pe: concatenated query position encoding for all sequences.
      new_kv_c: concatenated new KV content for all sequences.
      new_k_pe: concatenated new K position encoding for all sequences.
      cache_kv: the paged KV cache (NOT yet updated with new tokens).
      kv_lens: the FINAL length of each sequence (including new tokens).
      page_indices: flattened page index lookup table by (seq_id, page_id).
      cu_q_lens: cumulative sum of effective query lengths.
      distribution: (decode_end, prefill_end, mixed_end) sequence type boundaries.
      sm_scale: softmax scale applied to Q@K^T.
      sliding_window: sliding window size for attention.
      soft_cap: logit soft cap for attention.
      mask_value: mask value for causal mask.
      q_scale: scale for queries.
      k_scale: scale for keys.
      v_scale: scale for values.
      chunk_prefill_size: chunk size for prefill sequences.
      num_kv_pages_per_block: number of KV pages per flash attention block.
      num_queries_per_block: number of queries per flash attention block.
      vmem_limit_bytes: VMEM limit for the Pallas kernel.
      debug_mode: enable debug printing (no DMAs or compute).

    Returns:
      Tuple of (attention_output, updated_cache_kv).
    """
    if num_kv_pages_per_block is None or num_queries_per_block is None:
        raise ValueError(
            "num_kv_pages_per_block and num_queries_per_block must be specified."
        )
    static_validate_inputs(
        ql_nope,
        q_pe,
        new_kv_c,
        new_k_pe,
        cache_kv,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=vmem_limit_bytes,
        debug_mode=debug_mode,
    )

    # NOTE: No separate update_kv_cache() call! This is the key difference.
    # The cache update happens inside the Pallas kernel.

    _, actual_num_q_heads, actual_lkv_dim = ql_nope.shape

    ql_nope = prepare_q_inputs(ql_nope)
    q_pe = prepare_q_inputs(q_pe)
    new_kv_c = prepare_kv_inputs(new_kv_c)
    new_k_pe = prepare_kv_inputs(new_k_pe)
    lkv_dim = new_kv_c.shape[-1]
    r_dim = new_k_pe.shape[-1]

    _, page_size_per_kv_packing, kv_packing, _ = cache_kv.shape
    page_size = page_size_per_kv_packing * kv_packing
    _, num_q_heads_per_q_packing, q_packing, _ = ql_nope.shape
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    num_q_heads = num_q_heads_per_q_packing * q_packing

    bkv_p = num_kv_pages_per_block
    bq_sz = num_queries_per_block
    bkv_sz_per_kv_packing = bkv_p * page_size_per_kv_packing
    grid = (distribution[2],)

    in_specs = [
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]

    out_specs = [
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]

    # Double buffers (same as unfused)
    bkvc_double_buf = pltpu.VMEM(
        (2, bkv_sz_per_kv_packing, kv_packing, lkv_dim),
        cache_kv.dtype,
    )
    bkpe_double_buf = pltpu.VMEM(
        (2, bkv_sz_per_kv_packing, kv_packing, r_dim),
        cache_kv.dtype,
    )
    bq_nope_double_buf = pltpu.VMEM(
        (2, bq_sz, num_q_heads_per_q_packing, q_packing, lkv_dim),
        ql_nope.dtype,
    )
    bq_rope_double_buf = pltpu.VMEM(
        (2, bq_sz, num_q_heads_per_q_packing, q_packing, r_dim),
        q_pe.dtype,
    )
    bo_double_buf = bq_nope_double_buf

    # NEW: VMEM buffers for new KV tokens (single buffer per sequence)
    # Size = bq_sz because max new tokens per sequence = q_len <= bq_sz for decode,
    # or up to chunk_prefill_size for prefill.
    # We use max_num_tokens // kv_packing as upper bound.
    max_new_tokens_per_kv_packing = ql_nope.shape[0] // kv_packing
    new_kvc_vmem_buf = pltpu.VMEM(
        (max_new_tokens_per_kv_packing, kv_packing, lkv_dim),
        cache_kv.dtype,
    )
    new_kpe_vmem_buf = pltpu.VMEM(
        (max_new_tokens_per_kv_packing, kv_packing, r_dim),
        cache_kv.dtype,
    )

    l_scratch = pltpu.VMEM(
        (bq_sz * num_q_heads, 128),
        jnp.float32,
    )
    m_scratch = l_scratch
    acc_scratch = pltpu.VMEM(
        (bq_sz * num_q_heads, lkv_dim),
        jnp.float32,
    )

    scratch_shapes = [
        bkvc_double_buf,
        bkpe_double_buf,
        bq_nope_double_buf,
        bq_rope_double_buf,
        bo_double_buf,
        # New KV VMEM buffers (the fusion buffers)
        new_kvc_vmem_buf,
        new_kpe_vmem_buf,
        # Semaphores: 5 pairs (bkv, bq, bo, new_kv_fetch, new_kv_writeback)
        pltpu.SemaphoreType.DMA((5, 2)),
        # Intermediate buffers for flash attention
        l_scratch,
        m_scratch,
        acc_scratch,
    ]

    scalar_prefetches = (
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        # (bq_sem_idx, bkv_sem_idx, bo_sem_idx, bkv_update_sem_idx)
        jnp.zeros((4,), jnp.int32),
        # (bo_sem_0_seq_idx, bo_sem_1_seq_idx, bo_sem_0_bo_idx, bo_sem_1_bo_idx)
        jnp.full((4,), -1, jnp.int32),
        # (bkv_sem_0_seq_idx, bkv_sem_1_seq_idx, bkv_sem_0_offset, bkv_sem_1_offset, bkv_sem_0_sz, bkv_sem_1_sz)
        jnp.full((6,), -1, jnp.int32),
    )

    scope_name = f"MLA-FUSED-RPA-bq_{bq_sz}-bkvp_{bkv_p}-p_{page_size}"
    kernel = jax.named_scope(scope_name)(
        pl.pallas_call(
            functools.partial(
                _mla_fused_ragged_paged_attention_kernel,
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                soft_cap=soft_cap,
                mask_value=mask_value,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                chunk_prefill_size=chunk_prefill_size,
                bq_sz=bq_sz,
                bkv_p=bkv_p,
                debug_mode=debug_mode,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_prefetches),
                in_specs=in_specs,
                out_specs=out_specs,
                grid=grid,
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
            ),
            out_shape=[
                jax.ShapeDtypeStruct(shape=ql_nope.shape, dtype=ql_nope.dtype),
                jax.ShapeDtypeStruct(shape=cache_kv.shape, dtype=cache_kv.dtype),
            ],
            input_output_aliases={
                7: 0,   # ql_nope -> output
                11: 1,  # cache_kv -> updated_cache_kv
            },
            name=scope_name,
        ))

    output, updated_kv = kernel(
        *scalar_prefetches,
        ql_nope,
        q_pe,
        new_kv_c,
        new_k_pe,
        cache_kv,
    )
    output = prepare_outputs(output, actual_num_q_heads, actual_lkv_dim)

    return output, updated_kv
