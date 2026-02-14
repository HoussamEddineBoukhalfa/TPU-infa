#!/bin/bash
# Quick performance comparison script

echo "=== MoE vs GMM Performance Comparison ==="
echo

echo "Running separate kernel benchmarks..."
python benchmark.py --mode separate --num-runs 5

echo
echo "Running equivalent operations benchmark..."
python benchmark.py --mode equivalent --num-runs 5

echo
echo "Comparison complete!"