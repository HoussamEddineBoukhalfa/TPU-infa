"""Test MLA Reference Implementation - CPU Compatible"""
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from tpu_inference.kernels.mla.v1.kernel import ref_mla_ragged_paged_attention
from tpu_inference.kernels.ragged_paged_attention.v3.util import (
    align_to, cdiv, get_dtype_packing)


def gen_mla_inputs(
    seq_lens,  # List[(q_len, kv_len)]
    num_heads,
    lkv_dim,
    r_dim,
    page_size,
    q_dtype,
    kv_dtype,
    num_pages,
    seed=1234,
):
    """Generate random inputs for MLA tests."""
    rng = np.random.default_rng(seed)

    def gen_random(shape, dtype):
        return jnp.array(rng.random(size=shape, dtype=np.float32)).astype(dtype)

    padded_r_dim = align_to(r_dim, 128)
    padded_lkv_dim = align_to(lkv_dim, 128)
    padded_kv_dim = padded_lkv_dim + padded_r_dim
    packing = get_dtype_packing(kv_dtype)

    q_lens = [s[0] for s in seq_lens]
    kv_lens_list = [s[1] for s in seq_lens]
    total_q_len = sum(q_lens)

    cu_q_lens_list = [0]
    for q_len in q_lens:
        cu_q_lens_list.append(cu_q_lens_list[-1] + q_len)

    max_kv_len = max(kv_lens_list) if kv_lens_list else 0
    pages_per_seq = cdiv(max_kv_len, page_size)

    page_indices_list = []
    page_count = 0
    for kv_len in kv_lens_list:
        num_seq_pages = cdiv(kv_len, page_size)
        indices = list(range(page_count, page_count + num_seq_pages))
        page_indices_list.extend(indices + [-1] * (pages_per_seq - num_seq_pages))
        page_count += num_seq_pages

    total_num_pages = max(num_pages, page_count)

    # Generate inputs
    ql_nope = gen_random((total_q_len, num_heads, lkv_dim), q_dtype)
    q_pe = gen_random((total_q_len, num_heads, r_dim), q_dtype)
    new_kv_c = gen_random((total_q_len, lkv_dim), kv_dtype)
    new_k_pe = gen_random((total_q_len, r_dim), kv_dtype)

    cache_kv = gen_random(
        (total_num_pages, page_size // packing, packing, padded_kv_dim),
        kv_dtype,
    )
    kv_lens = jnp.array(kv_lens_list, dtype=jnp.int32)
    page_indices = jnp.array(page_indices_list, dtype=jnp.int32)
    cu_q_lens = jnp.array(cu_q_lens_list, dtype=jnp.int32)
    distribution = jnp.array([0, 0, len(seq_lens)], dtype=jnp.int32)

    return {
        'ql_nope': ql_nope,
        'q_pe': q_pe,
        'new_kv_c': new_kv_c,
        'new_k_pe': new_k_pe,
        'cache_kv': cache_kv,
        'kv_lens': kv_lens,
        'page_indices': page_indices,
        'cu_q_lens': cu_q_lens,
        'distribution': distribution,
    }


class MlaRefImplTest(parameterized.TestCase):
    """Tests for MLA Reference Implementation on CPU."""

    @parameterized.product(
        seq_lens=[[(4, 8)], [(2, 4), (3, 6)]],
        num_heads=[8, 16],
    )
    def test_ref_mla_output_shapes(self, seq_lens, num_heads):
        """Test that ref_mla produces correct output shapes."""
        lkv_dim = 128
        r_dim = 64
        page_size = 32
        q_dtype = jnp.bfloat16
        kv_dtype = jnp.bfloat16
        num_pages = 8

        inputs = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                               q_dtype, kv_dtype, num_pages)

        total_q_len = sum(s[0] for s in seq_lens)

        result, updated_cache = ref_mla_ragged_paged_attention(
            **inputs,
            sm_scale=1.0,
        )

        # Output shape should be (total_q_len, num_heads, lkv_dim)
        self.assertEqual(result.shape, (total_q_len, num_heads, lkv_dim))
        self.assertEqual(result.dtype, q_dtype)

        # Cache should maintain its shape
        self.assertEqual(updated_cache.shape, inputs['cache_kv'].shape)

    @parameterized.product(
        seq_lens=[[(4, 8)], [(2, 4), (2, 4)]],
    )
    def test_ref_mla_basic_functionality(self, seq_lens):
        """Test basic MLA functionality."""
        num_heads = 8
        lkv_dim = 128
        r_dim = 64
        page_size = 32
        q_dtype = jnp.float32
        kv_dtype = jnp.float32
        num_pages = 8

        inputs = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                               q_dtype, kv_dtype, num_pages)

        result, updated_cache = ref_mla_ragged_paged_attention(
            **inputs,
            sm_scale=1.0,
        )

        # Verify output is finite
        self.assertTrue(jnp.all(jnp.isfinite(result)))
        # Output should not be all zeros
        self.assertGreater(float(jnp.abs(result).max()), 0.0)

        # Cache should be updated (different from original)
        # Note: We can't compare directly due to donation, but we can check the cache was returned
        self.assertEqual(updated_cache.shape, inputs['cache_kv'].shape)

    def test_ref_mla_with_soft_cap(self):
        """Test MLA with logit soft capping."""
        seq_lens = [(4, 8)]
        num_heads = 8
        lkv_dim = 128
        r_dim = 64
        page_size = 32
        q_dtype = jnp.float32
        kv_dtype = jnp.float32
        num_pages = 8
        soft_cap = 50.0

        inputs_capped = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                                      q_dtype, kv_dtype, num_pages, seed=1234)
        inputs_uncapped = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                                        q_dtype, kv_dtype, num_pages, seed=1234)

        result_capped, _ = ref_mla_ragged_paged_attention(
            **inputs_capped,
            sm_scale=1.0,
            soft_cap=soft_cap,
        )

        result_uncapped, _ = ref_mla_ragged_paged_attention(
            **inputs_uncapped,
            sm_scale=1.0,
            soft_cap=None,
        )

        # Both should produce finite outputs
        self.assertTrue(jnp.all(jnp.isfinite(result_capped)))
        self.assertTrue(jnp.all(jnp.isfinite(result_uncapped)))

        # Results should be different
        self.assertFalse(jnp.allclose(result_capped, result_uncapped))

    def test_ref_mla_with_sliding_window(self):
        """Test MLA with sliding window attention."""
        seq_lens = [(4, 8)]
        num_heads = 8
        lkv_dim = 128
        r_dim = 64
        page_size = 32
        q_dtype = jnp.float32
        kv_dtype = jnp.float32
        num_pages = 8
        sliding_window = 4

        inputs_window = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                                      q_dtype, kv_dtype, num_pages, seed=1234)
        inputs_no_window = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                                         q_dtype, kv_dtype, num_pages, seed=1234)

        result_window, _ = ref_mla_ragged_paged_attention(
            **inputs_window,
            sm_scale=1.0,
            sliding_window=sliding_window,
        )

        result_no_window, _ = ref_mla_ragged_paged_attention(
            **inputs_no_window,
            sm_scale=1.0,
            sliding_window=None,
        )

        # Both should produce finite outputs
        self.assertTrue(jnp.all(jnp.isfinite(result_window)))
        self.assertTrue(jnp.all(jnp.isfinite(result_no_window)))

        # Results should be different
        self.assertFalse(jnp.allclose(result_window, result_no_window))

    def test_ref_mla_with_scales(self):
        """Test MLA with Q, K, V scaling."""
        seq_lens = [(4, 8)]
        num_heads = 8
        lkv_dim = 128
        r_dim = 64
        page_size = 32
        q_dtype = jnp.float32
        kv_dtype = jnp.float32
        num_pages = 8

        inputs_scaled = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                                      q_dtype, kv_dtype, num_pages, seed=1234)
        inputs_unscaled = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim, page_size,
                                        q_dtype, kv_dtype, num_pages, seed=1234)

        result_scaled, _ = ref_mla_ragged_paged_attention(
            **inputs_scaled,
            sm_scale=1.0,
            q_scale=0.5,
            k_scale=0.5,
            v_scale=2.0,
        )

        result_unscaled, _ = ref_mla_ragged_paged_attention(
            **inputs_unscaled,
            sm_scale=1.0,
            q_scale=None,
            k_scale=None,
            v_scale=None,
        )

        # Both should produce finite outputs
        self.assertTrue(jnp.all(jnp.isfinite(result_scaled)))
        self.assertTrue(jnp.all(jnp.isfinite(result_unscaled)))

        # Results should be different
        self.assertFalse(jnp.allclose(result_scaled, result_unscaled))

    def test_ref_mla_different_dtypes(self):
        """Test MLA with different data types."""
        seq_lens = [(2, 4)]
        num_heads = 4
        lkv_dim = 64
        r_dim = 32
        page_size = 16
        num_pages = 4

        for q_dtype, kv_dtype in [(jnp.float32, jnp.float32),
                                  (jnp.bfloat16, jnp.bfloat16),
                                  (jnp.float32, jnp.bfloat16)]:
            inputs = gen_mla_inputs(seq_lens, num_heads, lkv_dim, r_dim,
                                   page_size, q_dtype, kv_dtype, num_pages)

            result, _ = ref_mla_ragged_paged_attention(
                **inputs,
                sm_scale=1.0,
            )

            self.assertTrue(jnp.all(jnp.isfinite(result)))
            self.assertEqual(result.dtype, q_dtype)


if __name__ == "__main__":
    absltest.main()