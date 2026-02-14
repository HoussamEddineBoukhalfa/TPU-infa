"""Data generation utilities for MoE vs GMM performance comparison."""
import jax
import jax.numpy as jnp


def generate_moe_data(dtype=jnp.bfloat16, num_tokens=1024, num_experts=32,
                      hidden_size=4096, intermediate_size=11008, top_k=6,
                      seed=42):
    """Generate test data for MoE kernel.

    Args:
        dtype: Data type for tensors
        num_tokens: Number of input tokens
        num_experts: Number of experts
        hidden_size: Hidden dimension
        intermediate_size: Intermediate dimension for MLP
        top_k: Number of experts to select per token
        seed: Random seed

    Returns:
        tokens: Input tokens (num_tokens, hidden_size)
        w1: Expert weights for first layer (num_experts, 2, hidden_size, intermediate_size)
        w2: Expert weights for second layer (num_experts, intermediate_size, hidden_size)
        gating_output: Gating logits (num_tokens, num_experts)
    """
    key = jax.random.key(seed)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    tokens = jax.random.normal(k1, (num_tokens, hidden_size), dtype=dtype) * 0.1
    w1 = jax.random.normal(k2, (num_experts, 2, hidden_size, intermediate_size),
                           dtype=dtype) * 0.1
    w2 = jax.random.normal(k3, (num_experts, intermediate_size, hidden_size),
                           dtype=dtype) * 0.1
    gating_output = jax.random.normal(k4, (num_tokens, num_experts),
                                      dtype=dtype) * 0.1

    return tokens, w1, w2, gating_output


def generate_gmm_data(dtype=jnp.bfloat16, batch_size=1024, in_size=4096,
                      out_size=4096, num_groups=32, seed=42):
    """Generate test data for GMM kernel.

    Args:
        dtype: Data type for tensors
        batch_size: Total batch size (sum of all group sizes)
        in_size: Input feature dimension
        out_size: Output feature dimension
        num_groups: Number of groups
        seed: Random seed

    Returns:
        lhs: Left-hand side matrix (batch_size, in_size)
        rhs: Right-hand side matrices (num_groups, out_size, in_size)
        group_sizes: Size of each group (num_groups,)
    """
    key = jax.random.key(seed)
    k1, k2, k3 = jax.random.split(key, 3)

    lhs = jax.random.normal(k1, (batch_size, in_size), dtype=dtype) * 0.1
    rhs = jax.random.normal(k2, (num_groups, out_size, in_size), dtype=dtype) * 0.1
    group_sizes = jax.random.randint(k3, (num_groups,), 1, batch_size // num_groups + 1,
                                     dtype=jnp.int32)

    # Ensure group_sizes sum to batch_size
    total = jnp.sum(group_sizes)
    if total > batch_size:
        group_sizes = group_sizes * batch_size // total
        remainder = batch_size - jnp.sum(group_sizes)
        group_sizes = group_sizes.at[0].add(remainder)
    elif total < batch_size:
        group_sizes = group_sizes.at[0].add(batch_size - total)

    return lhs, rhs, group_sizes


def generate_moe_equivalent_gmm_data(dtype=jnp.bfloat16, num_tokens=1024,
                                     num_experts=32, hidden_size=4096,
                                     intermediate_size=11008, top_k=6, seed=42):
    """Generate GMM data that simulates MoE computation.

    This creates GMM inputs that would perform the same computation as MoE
    when experts are selected and routed.

    Args:
        Same as generate_moe_data

    Returns:
        lhs: Input tokens (num_tokens, hidden_size)
        rhs_w1: W1 weights for all experts (num_experts, intermediate_size*2, hidden_size)
        rhs_w2: W2 weights for all experts (num_experts, hidden_size, intermediate_size)
        group_sizes: Expert selection counts (num_experts,)
        expert_indices: Which tokens go to which experts (num_tokens,)
    """
    tokens, w1, w2, gating_output = generate_moe_data(
        dtype, num_tokens, num_experts, hidden_size, intermediate_size, top_k, seed)

    # For simplicity, simulate random expert assignment
    # In real MoE, this would be based on top-k gating
    key = jax.random.key(seed + 1000)
    expert_indices = jax.random.randint(key, (num_tokens,), 0, num_experts, dtype=jnp.int32)

    # Count tokens per expert
    group_sizes = jnp.zeros(num_experts, dtype=jnp.int32)
    for i in range(num_experts):
        group_sizes = group_sizes.at[i].set(jnp.sum(expert_indices == i))

    # Reorder tokens by expert
    sorted_indices = jnp.argsort(expert_indices)
    lhs = tokens[sorted_indices]

    # Reshape weights for GMM format
    # w1 is (num_experts, 2, hidden_size, intermediate_size)
    # For GMM, we want (num_experts, intermediate_size*2, hidden_size)
    rhs_w1 = w1.reshape(num_experts, 2 * intermediate_size, hidden_size)

    # w2 is (num_experts, intermediate_size, hidden_size)
    # For GMM, we want (num_experts, hidden_size, intermediate_size)
    rhs_w2 = w2.transpose(0, 2, 1)  # (num_experts, hidden_size, intermediate_size)

    return lhs, rhs_w1, rhs_w2, group_sizes, expert_indices, sorted_indices