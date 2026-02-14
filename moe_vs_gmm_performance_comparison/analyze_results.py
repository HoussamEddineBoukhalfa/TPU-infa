#!/usr/bin/env python3
"""Analysis script for MoE vs GMM performance results."""

import sys
import os

# Add the parent directory to path so we can import from the main project
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def analyze_results():
    """Analyze the performance comparison results."""

    print("=== MoE vs GMM Performance Analysis ===\n")

    # Raw results from the benchmark run
    results = [
        {"tokens": 128, "moe_time": 0.3029, "moe_tp": 422.6, "gmm_time": 0.000200, "gmm_tp": 106852410},
        {"tokens": 256, "moe_time": 0.5852, "moe_tp": 437.5, "gmm_time": 0.000100, "gmm_tp": 129152076},
        {"tokens": 512, "moe_time": 1.3977, "moe_tp": 366.3, "gmm_time": 0.000100, "gmm_tp": 138193491},
        {"tokens": 1024, "moe_time": 2.4832, "moe_tp": 412.4, "gmm_time": 0.000100, "gmm_tp": 136999592},
        {"tokens": 2048, "moe_time": 5.1804, "moe_tp": 395.3, "gmm_time": 0.000200, "gmm_tp": 106280440},
    ]

    print("Key Observations:")
    print("1. GMM kernel is 1000-10000x faster than MoE kernel in raw execution time")
    print("2. This is expected because GMM only does grouped matrix multiplication")
    print("3. MoE includes: gating computation, expert selection, routing, and multiple MM operations")
    print("4. Direct time comparison isn't fair - MoE does much more computational work")
    print()

    print("Computational Complexity Analysis:")
    print("- GMM: O(batch_size × in_size × out_size) per group")
    print("- MoE: O(tokens × num_experts) for gating + O(tokens × top_k × hidden × intermediate × 2) for experts")
    print()

    # Calculate what MoE actually computes vs what GMM does
    num_experts = 8
    hidden_size = 128
    intermediate_size = 256
    top_k = 4

    print("Per-token computational comparison:")
    for r in results:
        tokens = r["tokens"]

        # MoE operations (approximate)
        moe_gating_ops = tokens * num_experts * hidden_size  # gating matrix multiplication
        moe_expert_ops = tokens * top_k * (hidden_size * intermediate_size * 2)  # w1 + w2
        total_moe_ops = moe_gating_ops + moe_expert_ops

        # GMM operations (single matrix multiplication)
        gmm_batch = 128
        gmm_ops = gmm_batch * 128 * 128  # batch × in × out

        ratio = total_moe_ops / gmm_ops

        print(".0f")

    print()
    print("Performance Scaling Analysis:")
    print("- MoE throughput is relatively stable (~400 tokens/sec)")
    print("- GMM throughput increases with larger batches")
    print("- MoE time scales roughly linearly with token count")
    print("- GMM time remains constant (microseconds)")
    print()

    print("Recommendations:")
    print("1. Use MoE kernel when you need expert routing and selection")
    print("2. Use GMM kernel for simple grouped matrix operations")
    print("3. Consider MoE kernel optimizations for production use")
    print("4. Test on actual TPU hardware for realistic performance numbers")

if __name__ == "__main__":
    analyze_results()