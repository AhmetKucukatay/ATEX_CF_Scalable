# ATEX-CF Sequential Profiling Baseline

Dataset: BA-SHAPES | Model: GCN | Device: CPU
Seed: 104 | Target sampling seed: 2026
Targets: 50 | Max edits: 5 | Max epochs: 200

## Results

- Successful counterfactuals: 43/50 (86.0%)
- Total measured runtime: 59.11 seconds
- Median runtime per node: 0.238 seconds
- Unsuccessful nodes: 7
- Runtime spent on unsuccessful nodes: 43.67 seconds (73.9%)
- Mask optimization: 47.61 seconds
- GOttack: 10.83 seconds
- Pruning: 0.40 seconds

## Visualizations

![Per-node runtime](runtime_per_node.png)

![Runtime breakdown](stage_breakdown.png)

## Findings

Node runtimes are highly imbalanced, motivating node-level
parallelism and dynamic load balancing.

This is a sequential, single-run CPU baseline, including cold-start
overhead. No parallel speedup is claimed.

## Additional finding: Mask stagnation

In a separate diagnostic run on the seven unsuccessful nodes
from this sample, five showed zero discrete graph changes
throughout 200 epochs. The other two showed one change each.

This finding must be investigated across all unsuccessful nodes
in a full evaluation before generalizing.

Stagnation-aware early stopping is a possible additional
optimization. The primary project priority remains parallel
execution, load balancing, and scalability.
