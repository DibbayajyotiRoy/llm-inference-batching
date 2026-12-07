#!/usr/bin/env bash
# Usage: ./bench.sh [gpu-label]   e.g. ./bench.sh t4
# One process per batch size so each peak-VRAM measurement starts from a clean GPU.
set -euo pipefail
GPU=${1:-rtx-3070ti}
cargo build --release --bins
rm -f "results/$GPU/benchmark.csv" "results/$GPU/iterations.csv"
mkdir -p "results/$GPU"
for B in 1 8 32; do
  ./target/release/llm-inference-batching "$GPU" "$B"
  echo
done | tee "results/$GPU/log.txt"
./target/release/plot
