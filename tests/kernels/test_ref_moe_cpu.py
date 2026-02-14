"""Test MoE Reference Implementation - CPU Compatible"""
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from tpu_inference.kernels.fused_moe.v1.kernel import ref_moe


def gen_moe_inputs(dtype, top_k, num_experts, hidden_size, intermediate_size,
                   num_tokens, seed=1234):
    """Generate random inputs for MoE tests."""
    key = jax.random.key(seed)
    k0, k1, k2, k3 = jax.random.split(key, 4)

    tokens = jax.random.normal(k0, (num_tokens, hidden_size), dtype=dtype) * 0.1
    w1 = jax.random.normal(k1, (num_experts, 2, hidden_size, intermediate_size),
                           dtype=dtype) * 0.1
    w2 = jax.random.normal(k2, (num_experts, intermediate_size, hidden_size),
                           dtype=dtype) * 0.1
    gating_output = jax.random.normal(k3, (num_tokens, num_experts),
                                      dtype=dtype) * 0.1

    return tokens, w1, w2, gating_output


class MoERefImplTest(parameterized.TestCase):
    """Tests for MoE Reference Implementation on CPU."""

    @parameterized.product(
        act_fn=["silu", "gelu", "swigluoai"],
        top_k=[2, 4],
        num_tokens=[4, 8],
    )
    def test_ref_moe_output_shapes(self, act_fn, top_k, num_tokens):
        """Test that ref_moe produces correct output shapes."""
        dtype = jnp.float32
        num_experts = 8
        hidden_size = 128
        intermediate_size = 256

        tokens, w1, w2, gating_output = gen_moe_inputs(
            dtype, top_k, num_experts, hidden_size, intermediate_size,
            num_tokens)

        result = ref_moe(
            tokens=tokens,
            w1=w1,
            w2=w2,
            gating_output=gating_output,
            top_k=top_k,
            act_fn=act_fn,
            renormalize_topk_logits=False)

        # Output shape should be (num_tokens, hidden_size)
        self.assertEqual(result.shape, (num_tokens, hidden_size))
        self.assertEqual(result.dtype, jnp.float32)

    @parameterized.product(
        act_fn=["silu", "gelu", "swigluoai"],
    )
    def test_ref_moe_activations(self, act_fn):
        """Test different activation functions work correctly."""
        dtype = jnp.bfloat16
        num_tokens = 8
        num_experts = 16
        hidden_size = 256
        intermediate_size = 512
        top_k = 4

        tokens, w1, w2, gating_output = gen_moe_inputs(
            dtype, top_k, num_experts, hidden_size, intermediate_size,
            num_tokens)

        result = ref_moe(
            tokens=tokens,
            w1=w1,
            w2=w2,
            gating_output=gating_output,
            top_k=top_k,
            act_fn=act_fn,
            renormalize_topk_logits=True)

        # Verify output is finite
        self.assertTrue(jnp.all(jnp.isfinite(result)))
        # Output should not be all zeros
        self.assertGreater(float(jnp.abs(result).max()), 0.0)

    def test_ref_moe_renormalize(self):
        """Test renormalize_topk_logits parameter."""
        dtype = jnp.float32
        num_tokens = 4
        num_experts = 8
        hidden_size = 128
        intermediate_size = 256
        top_k = 2

        tokens, w1, w2, gating_output = gen_moe_inputs(
            dtype, top_k, num_experts, hidden_size, intermediate_size,
            num_tokens)

        result_normalized = ref_moe(
            tokens=tokens,
            w1=w1,
            w2=w2,
            gating_output=gating_output,
            top_k=top_k,
            act_fn="silu",
            renormalize_topk_logits=True)

        result_unnormalized = ref_moe(
            tokens=tokens,
            w1=w1,
            w2=w2,
            gating_output=gating_output,
            top_k=top_k,
            act_fn="silu",
            renormalize_topk_logits=False)

        # Both should produce finite outputs
        self.assertTrue(jnp.all(jnp.isfinite(result_normalized)))
        self.assertTrue(jnp.all(jnp.isfinite(result_unnormalized)))

    def test_ref_moe_different_topk(self):
        """Test that different top_k values work."""
        dtype = jnp.float32
        num_tokens = 8
        num_experts = 32
        hidden_size = 256
        intermediate_size = 512

        tokens, w1, w2, gating_output = gen_moe_inputs(
            dtype, 4, num_experts, hidden_size, intermediate_size, num_tokens)

        for top_k in [1, 2, 4, 8]:
            if top_k > num_experts:
                continue

            result = ref_moe(
                tokens=tokens,
                w1=w1,
                w2=w2,
                gating_output=gating_output,
                top_k=top_k,
                act_fn="silu",
                renormalize_topk_logits=False)

            self.assertEqual(result.shape, (num_tokens, hidden_size))
            self.assertTrue(jnp.all(jnp.isfinite(result)))


if __name__ == "__main__":
    absltest.main()