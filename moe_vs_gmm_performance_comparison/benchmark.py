"""Performance benchmarking script for MoE vs GMM kernels."""
import argparse
import time
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# Import kernels
from fused_moe.v1.kernel import ref_moe
from megablox.gmm import gmm

# Import data generation
from data_generation import (generate_gmm_data, generate_moe_data,
                             generate_moe_equivalent_gmm_data)


def time_function(func, *args, num_runs=10, warmup_runs=3) -> Tuple[float, float]:
    """Time a function execution.

    Args:
        func: Function to time
        *args: Arguments to pass to function
        num_runs: Number of timing runs
        warmup_runs: Number of warmup runs

    Returns:
        mean_time: Mean execution time in seconds
        std_time: Standard deviation of execution time
    """
    # Warmup runs
    for _ in range(warmup_runs):
        _ = func(*args)
        jax.block_until_ready(_)

    # Timing runs
    times = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        result = func(*args)
        jax.block_until_ready(result)
        end_time = time.perf_counter()
        times.append(end_time - start_time)

    mean_time = np.mean(times)
    std_time = np.std(times)
    return mean_time, std_time


def benchmark_moe_kernel(dtype=jnp.bfloat16, num_tokens=1024, num_experts=32,
                        hidden_size=4096, intermediate_size=11008, top_k=6,
                        act_fn="swigluoai", num_runs=10) -> Dict[str, float]:
    """Benchmark the MoE kernel.

    Returns:
        Dictionary with timing results
    """
    print(f"Benchmarking MoE kernel: {num_tokens} tokens, {num_experts} experts, "
          f"{hidden_size} hidden, {intermediate_size} intermediate, top_k={top_k}")

    # Generate data
    tokens, w1, w2, gating_output = generate_moe_data(
        dtype, num_tokens, num_experts, hidden_size, intermediate_size, top_k)

    # Define MoE function
    def moe_func():
        return ref_moe(
            tokens=tokens,
            w1=w1,
            w2=w2,
            gating_output=gating_output,
            top_k=top_k,
            act_fn=act_fn,
            renormalize_topk_logits=True
        )

    # Time execution
    mean_time, std_time = time_function(moe_func, num_runs=num_runs)

    # Calculate throughput
    tokens_per_sec = num_tokens / mean_time

    results = {
        'mean_time': mean_time,
        'std_time': std_time,
        'tokens_per_sec': tokens_per_sec,
        'num_tokens': num_tokens,
        'num_experts': num_experts,
        'hidden_size': hidden_size,
        'intermediate_size': intermediate_size,
        'top_k': top_k,
        'kernel_type': 'moe'
    }

    print(".4f")
    return results


def benchmark_gmm_kernel(dtype=jnp.bfloat16, batch_size=1024, in_size=4096,
                        out_size=4096, num_groups=32, num_runs=10) -> Dict[str, float]:
    """Benchmark the GMM kernel.

    Returns:
        Dictionary with timing results
    """
    print(f"Benchmarking GMM kernel: {batch_size} batch_size, {in_size} in_size, "
          f"{out_size} out_size, {num_groups} groups")

    # Generate data
    lhs, rhs, group_sizes = generate_gmm_data(
        dtype, batch_size, in_size, out_size, num_groups)

    # Define GMM function
    def gmm_func():
        return gmm(
            lhs=lhs,
            rhs=rhs,
            group_sizes=group_sizes,
            transpose_rhs=True,
            preferred_element_type=dtype,
            interpret=True  # Enable CPU interpretation
        )

    # Time execution
    mean_time, std_time = time_function(gmm_func, num_runs=num_runs)

    # Calculate throughput (operations per second)
    # For GMM, throughput is in terms of total elements processed
    total_elements = batch_size * out_size
    elements_per_sec = total_elements / mean_time

    results = {
        'mean_time': mean_time,
        'std_time': std_time,
        'elements_per_sec': elements_per_sec,
        'batch_size': batch_size,
        'in_size': in_size,
        'out_size': out_size,
        'num_groups': num_groups,
        'kernel_type': 'gmm'
    }

    print(".4f")
    return results


def benchmark_moe_vs_gmm_equivalent(dtype=jnp.bfloat16, num_tokens=1024,
                                   num_experts=32, hidden_size=4096,
                                   intermediate_size=11008, top_k=6,
                                   act_fn="swigluoai", num_runs=10) -> Tuple[Dict, Dict]:
    """Benchmark MoE kernel vs equivalent GMM operations.

    This simulates the MoE computation using multiple GMM calls.
    """
    print(f"Benchmarking MoE vs GMM equivalent: {num_tokens} tokens, {num_experts} experts")

    # Generate MoE data
    tokens, w1, w2, gating_output = generate_moe_data(
        dtype, num_tokens, num_experts, hidden_size, intermediate_size, top_k)

    # Generate equivalent GMM data
    lhs, rhs_w1, rhs_w2, group_sizes, expert_indices, sorted_indices = generate_moe_equivalent_gmm_data(
        dtype, num_tokens, num_experts, hidden_size, intermediate_size, top_k)

    # MoE function
    def moe_func():
        return ref_moe(
            tokens=tokens,
            w1=w1,
            w2=w2,
            gating_output=gating_output,
            top_k=top_k,
            act_fn=act_fn,
            renormalize_topk_logits=True
        )

    # Equivalent GMM operations (simplified - would need proper routing)
    def gmm_equivalent_func():
        # This is a simplified version - real MoE routing is more complex
        # W1 computation: tokens -> intermediate
        intermediate = gmm(
            lhs=lhs,
            rhs=rhs_w1,
            group_sizes=group_sizes,
            transpose_rhs=True,
            preferred_element_type=dtype,
            interpret=True  # Enable CPU interpretation
        )
        # Apply activation (simplified)
        intermediate = jax.nn.swish(intermediate)

        # W2 computation: intermediate -> output
        output = gmm(
            lhs=intermediate,
            rhs=rhs_w2,
            group_sizes=group_sizes,
            transpose_rhs=True,
            preferred_element_type=dtype,
            interpret=True  # Enable CPU interpretation
        )
        return output

    # Time both
    moe_time, moe_std = time_function(moe_func, num_runs=num_runs)
    gmm_time, gmm_std = time_function(gmm_equivalent_func, num_runs=num_runs)

    moe_results = {
        'mean_time': moe_time,
        'std_time': moe_std,
        'tokens_per_sec': num_tokens / moe_time,
        'kernel_type': 'moe'
    }

    gmm_results = {
        'mean_time': gmm_time,
        'std_time': gmm_std,
        'tokens_per_sec': num_tokens / gmm_time,
        'kernel_type': 'gmm_equivalent'
    }

    print(".4f")
    print(".4f")
    print(".2f")

    return moe_results, gmm_results


def main():
    parser = argparse.ArgumentParser(description="Benchmark MoE vs GMM kernels")
    parser.add_argument("--num-tokens", type=int, default=1024,
                       help="Number of tokens for MoE benchmark")
    parser.add_argument("--num-experts", type=int, default=32,
                       help="Number of experts")
    parser.add_argument("--hidden-size", type=int, default=4096,
                       help="Hidden dimension")
    parser.add_argument("--intermediate-size", type=int, default=11008,
                       help="Intermediate dimension")
    parser.add_argument("--top-k", type=int, default=6,
                       help="Top-k experts to select")
    parser.add_argument("--batch-size", type=int, default=1024,
                       help="Batch size for GMM benchmark")
    parser.add_argument("--in-size", type=int, default=4096,
                       help="Input size for GMM")
    parser.add_argument("--out-size", type=int, default=4096,
                       help="Output size for GMM")
    parser.add_argument("--num-groups", type=int, default=32,
                       help="Number of groups for GMM")
    parser.add_argument("--num-runs", type=int, default=10,
                       help="Number of timing runs")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                       choices=["float32", "bfloat16"],
                       help="Data type")
    parser.add_argument("--mode", type=str, default="separate",
                       choices=["separate", "equivalent"],
                       help="Benchmark mode: separate kernels or equivalent operations")

    args = parser.parse_args()

    dtype = jnp.float32 if args.dtype == "float32" else jnp.bfloat16

    print("JAX devices:", jax.devices())
    print(f"Using dtype: {dtype}")
    print()

    if args.mode == "separate":
        # Benchmark MoE kernel
        moe_results = benchmark_moe_kernel(
            dtype=dtype,
            num_tokens=args.num_tokens,
            num_experts=args.num_experts,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            top_k=args.top_k,
            num_runs=args.num_runs
        )

        # Benchmark GMM kernel
        gmm_results = benchmark_gmm_kernel(
            dtype=dtype,
            batch_size=args.batch_size,
            in_size=args.in_size,
            out_size=args.out_size,
            num_groups=args.num_groups,
            num_runs=args.num_runs
        )

        print("\n=== Results Summary ===")
        print("MoE Kernel:")
        print(f"  Mean time: {moe_results['mean_time']:.4f}s")
        print(f"  Throughput: {moe_results['tokens_per_sec']:.1f} tokens/sec")
        print()
        print("GMM Kernel:")
        print(f"  Mean time: {gmm_results['mean_time']:.4f}s")
        print(f"  Throughput: {gmm_results['elements_per_sec']:.1f} elements/sec")

    elif args.mode == "equivalent":
        # Benchmark equivalent operations
        moe_results, gmm_results = benchmark_moe_vs_gmm_equivalent(
            dtype=dtype,
            num_tokens=args.num_tokens,
            num_experts=args.num_experts,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            top_k=args.top_k,
            num_runs=args.num_runs
        )

        print("\n=== Equivalent Operations Results ===")
        print("MoE Kernel:")
        print(f"  Mean time: {moe_results['mean_time']:.4f}s")
        print(f"  Throughput: {moe_results['tokens_per_sec']:.1f} tokens/sec")
        print()
        print("GMM Equivalent:")
        print(f"  Mean time: {gmm_results['mean_time']:.4f}s")
        print(f"  Throughput: {gmm_results['tokens_per_sec']:.1f} tokens/sec")


if __name__ == "__main__":
    main()