# ATEX-CF Sequential Profiling Baseline

Dataset: BA-SHAPES | Model: GCN | Device: CPU
Seed: 104 | Target sampling seed: 2026 | Orbit table: corrected (rerun 22 Dec 2026)
Targets: 50 | Max edits: 5 | Max epochs: 200

## Results

- Successful counterfactuals: 42/50 (84.0%)
- Total measured runtime: 84.53 seconds
- Median runtime per node: 0.474 seconds
- Unsuccessful nodes: 8
- Runtime spent on unsuccessful nodes: 56.95 seconds (67.4%)
- Mask optimization: 55.85 seconds
- GOttack: 27.99 seconds
- Pruning: 0.38 seconds

## Visualizations

![Per-node runtime](runtime_per_node.png)

![Runtime breakdown](stage_breakdown.png)

## Findings

Node runtimes are highly imbalanced, motivating node-level
parallelism and dynamic load balancing.

This is a sequential, single-run CPU baseline, including cold-start
overhead. No parallel speedup is claimed.

## Additional finding: Mask stagnation

In an earlier diagnostic run (13 Dec 2026, made with a miscomputed
BA-SHAPES orbit table and not repeated), five of the seven unsuccessful
nodes showed zero discrete graph changes throughout 200 epochs and the
other two one change each.

This finding must be investigated across all unsuccessful nodes
in a full evaluation before generalizing.

Stagnation-aware early stopping is a possible additional
optimization. The primary project priority remains parallel
execution, load balancing, and scalability.
