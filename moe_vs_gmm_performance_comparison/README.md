# MoE vs GMM Performance Comparison

This folder contains all the necessary files to compare the performance between the fused Mixture of Experts (MoE) kernel and the MegaBlox Grouped Matrix Multiplication (GMM) baseline kernel.

## Overview

- **MoE Kernel**: Specialized kernel for Mixture of Experts computations, optimized for expert selection and routing
- **GMM Kernel**: General-purpose grouped matrix multiplication kernel from MegaBlox, used as baseline

## Files Structure

```
moe_vs_gmm_performance_comparison/
├── fused_moe/                    # Fused MoE kernel implementation
├── megablox/                     # MegaBlox GMM kernel implementation
├── data_generation.py           # Utilities for generating test data
├── benchmark.py                 # Main benchmarking script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you're in the correct directory:
```bash
cd moe_vs_gmm_performance_comparison
```

## Usage

### Benchmark Separate Kernels

Compare the performance of MoE and GMM kernels independently:

```bash
python benchmark.py --mode separate \
    --num-tokens 1024 \
    --num-experts 32 \
    --hidden-size 4096 \
    --intermediate-size 11008 \
    --top-k 6 \
    --batch-size 1024 \
    --in-size 4096 \
    --out-size 4096 \
    --num-groups 32 \
    --num-runs 10
```

### Benchmark Equivalent Operations

Compare MoE kernel vs GMM operations that perform equivalent computations:

```bash
python benchmark.py --mode equivalent \
    --num-tokens 1024 \
    --num-experts 32 \
    --hidden-size 4096 \
    --intermediate-size 11008 \
    --top-k 6 \
    --num-runs 10
```

## Command Line Arguments

### Common Arguments
- `--dtype`: Data type (`float32` or `bfloat16`, default: `bfloat16`)
- `--num-runs`: Number of timing runs (default: 10)

### MoE-specific Arguments
- `--num-tokens`: Number of input tokens (default: 1024)
- `--num-experts`: Number of experts (default: 32)
- `--hidden-size`: Hidden dimension (default: 4096)
- `--intermediate-size`: Intermediate dimension (default: 11008)
- `--top-k`: Number of experts to select per token (default: 6)

### GMM-specific Arguments
- `--batch-size`: Total batch size (default: 1024)
- `--in-size`: Input feature dimension (default: 4096)
- `--out-size`: Output feature dimension (default: 4096)
- `--num-groups`: Number of groups (default: 32)

## Understanding the Results

The benchmark reports:
- **Mean execution time**: Average time per run in seconds
- **Tokens/elements per second**: Throughput metric
- **Performance ratio**: How much faster one kernel is compared to the other

### Separate Mode
- MoE kernel: Measures end-to-end MoE computation (gating + expert selection + computation)
- GMM kernel: Measures grouped matrix multiplication throughput

### Equivalent Mode
- Compares MoE kernel vs multiple GMM calls that perform similar operations
- Useful for understanding the specialization benefit of the MoE kernel

## Notes

- All benchmarks include warmup runs to ensure stable timing
- Results may vary depending on hardware (CPU vs TPU)
- For TPU execution, ensure proper TPU setup and use TPU-compatible kernels
- The "equivalent" mode uses simplified routing - real MoE routing is more complex

## Troubleshooting

1. **Import errors**: Make sure all dependencies are installed and you're in the correct directory
2. **JAX device errors**: Check that JAX is properly configured for your hardware
3. **Memory errors**: Reduce batch sizes or model dimensions for smaller hardware