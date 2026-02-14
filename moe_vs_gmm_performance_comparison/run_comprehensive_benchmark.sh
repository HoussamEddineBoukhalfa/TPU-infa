#!/bin/bash
# Comprehensive benchmark script for multiple token counts

echo "=== MoE vs GMM Performance Comparison ==="
echo "Testing token counts: 128, 256, 512, 1024, 2048"
echo

# Fixed parameters
NUM_EXPERTS=128
HIDDEN_SIZE=3072
INTERMEDIATE_SIZE=3072
TOP_K=4
BATCH_SIZE=128
IN_SIZE=3072
OUT_SIZE=3072
NUM_GROUPS=4
NUM_RUNS=5

echo "Parameters:"
echo "  Experts: $NUM_EXPERTS, Hidden: $HIDDEN_SIZE, Intermediate: $INTERMEDIATE_SIZE, Top-K: $TOP_K"
echo "  GMM Batch: $BATCH_SIZE, In/Out Size: $IN_SIZE/$OUT_SIZE, Groups: $NUM_GROUPS"
echo "  Runs per benchmark: $NUM_RUNS"
echo

# Results storage
declare -a moe_times
declare -a moe_throughputs
declare -a gmm_times
declare -a gmm_throughputs
declare -a token_counts=(128 256 512 1024 2048)

echo "Running benchmarks..."
echo

for tokens in "${token_counts[@]}"; do
    echo "=== Testing $tokens tokens ==="

    # Run benchmark and capture output
    output=$(python benchmark.py --mode separate \
        --num-tokens $tokens \
        --num-experts $NUM_EXPERTS \
        --hidden-size $HIDDEN_SIZE \
        --intermediate-size $INTERMEDIATE_SIZE \
        --top-k $TOP_K \
        --batch-size $BATCH_SIZE \
        --in-size $IN_SIZE \
        --out-size $OUT_SIZE \
        --num-groups $NUM_GROUPS \
        --num-runs $NUM_RUNS 2>/dev/null)

    # Extract MoE results
    moe_time=$(echo "$output" | grep "Mean time:" | head -1 | awk '{print $3}' | sed 's/s//')
    moe_throughput=$(echo "$output" | grep "Throughput:" | head -1 | awk '{print $2}' | sed 's/[^0-9.]//g')

    # Extract GMM results
    gmm_time=$(echo "$output" | grep "Mean time:" | tail -1 | awk '{print $3}' | sed 's/s//')
    gmm_throughput=$(echo "$output" | grep "Throughput:" | tail -1 | awk '{print $2}' | sed 's/[^0-9.]//g')

    moe_times+=($moe_time)
    moe_throughputs+=($moe_throughput)
    gmm_times+=($gmm_time)
    gmm_throughputs+=($gmm_throughput)

    echo "  MoE:  ${moe_time}s, ${moe_throughput} tokens/sec"
    echo "  GMM:  ${gmm_time}s, ${gmm_throughput} elements/sec"
    echo
done

echo "=== SUMMARY RESULTS ==="
echo
printf "%-8s %-12s %-15s %-12s %-15s %-10s\n" "Tokens" "MoE Time(s)" "MoE Throughput" "GMM Time(s)" "GMM Throughput" "Speedup"
printf "%-8s %-12s %-15s %-12s %-15s %-10s\n" "-------" "------------" "---------------" "------------" "---------------" "--------"

for i in "${!token_counts[@]}"; do
    tokens=${token_counts[$i]}
    moe_time=${moe_times[$i]}
    moe_tp=${moe_throughputs[$i]}
    gmm_time=${gmm_times[$i]}
    gmm_tp=${gmm_throughputs[$i]}

    # Calculate speedup (GMM time / MoE time - lower is better for MoE)
    if (( $(echo "$moe_time > 0" | awk '{print ($1 > 0) ? 1 : 0}') )); then
        speedup=$(echo "$gmm_time $moe_time" | awk '{printf "%.2f", $1 / $2}')
    else
        speedup="N/A"
    fi

    printf "%-8d %-12.4f %-15.1f %-12.6f %-15.0f %-10s\n" \
        $tokens $moe_time $moe_tp $gmm_time $gmm_tp $speedup
done

echo
echo "Speedup = GMM_time / MoE_time (lower values mean MoE is faster)"
echo "Note: GMM measures elements/sec, MoE measures tokens/sec"