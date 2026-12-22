#!/usr/bin/env bash
set -euo pipefail
nodes=${1:-0}
reps=${2:-3}
mkdir -p runs
out=$(mktemp -d "runs/lazy_n${nodes}_XXXXXX")
echo "Results in $out"
args=(--device cuda --data cora --cand staged --nodes "$nodes" --batch 516 --chunk 516 --ratio 0 --max-elems 16000000 --shrink 0 --reps "$reps")
python lazy/bench.py "${args[@]}" --lazy 0 --out "$out/eager"
python lazy/bench.py "${args[@]}" --lazy 1 --out "$out/lazy"
python lazy/check.py "$out/eager" "$out/lazy" | tee "$out/comparison.txt"
