
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
df = pd.read_csv(OUT / "baseline_50.csv")

assert len(df) == 50
assert df["target_node"].nunique() == 50

total = df["end_to_end_s"].sum()
median = df["end_to_end_s"].median()
successes = int(df["success"].sum())
failed = df[df["success"] == 0]
failed_time = failed["end_to_end_s"].sum()

# Figure 1: Per-node runtime
ordered = df.sort_values("end_to_end_s", ascending=False).reset_index(drop=True)
x = range(len(ordered))

fig, ax = plt.subplots(figsize=(13, 5))

for success, label in [(1, "Success"), (0, "No counterfactual")]:
    indices = [i for i in x if ordered.loc[i, "success"] == success]
    ax.bar(
        indices,
        ordered.loc[indices, "end_to_end_s"],
        label=label
    )

ax.set_xticks(list(x)[::2])
ax.set_xticklabels(ordered["target_node"].astype(str).iloc[::2], rotation=60)
ax.set_xlabel("Target node ID (sorted by runtime)")
ax.set_ylabel("End-to-end runtime (seconds)")
ax.set_title("ATEX-CF: Per-node runtime, BA-SHAPES, CPU")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "runtime_per_node.png", dpi=200)
plt.close(fig)

# Figure 2: Runtime breakdown
optimization = df["optimization_s"].sum()
attack = df["attack_s"].sum()
pruning = df["pruning_s"].sum()
other = total - optimization - attack - pruning

stages = ["Mask optimization", "GOttack", "Pruning", "Other"]
times = [optimization, attack, pruning, other]

fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.barh(stages, times)
ax.invert_yaxis()
ax.set_xlim(0, max(times) * 1.35)
ax.set_xlabel("Total runtime (seconds)")
ax.set_title("ATEX-CF: Runtime breakdown")

ax.bar_label(
    bars,
    labels=[f"{t:.2f}s ({100*t/total:.1f}%)" for t in times],
    padding=5
)

fig.tight_layout()
fig.savefig(OUT / "stage_breakdown.png", dpi=200)
plt.close(fig)

# Reproducible summary
summary = f"""# ATEX-CF Sequential Profiling Baseline

Dataset: BA-SHAPES | Model: GCN | Device: CPU
Seed: 104 | Target sampling seed: 2026 | Orbit table: corrected (rerun 22 Dec 2026)
Targets: {len(df)} | Max edits: 5 | Max epochs: 200

## Results

- Successful counterfactuals: {successes}/{len(df)} ({100*successes/len(df):.1f}%)
- Total measured runtime: {total:.2f} seconds
- Median runtime per node: {median:.3f} seconds
- Unsuccessful nodes: {len(failed)}
- Runtime spent on unsuccessful nodes: {failed_time:.2f} seconds ({100*failed_time/total:.1f}%)
- Mask optimization: {optimization:.2f} seconds
- GOttack: {attack:.2f} seconds
- Pruning: {pruning:.2f} seconds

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
"""

(OUT / "summary.md").write_text(summary, encoding="utf-8")

print(f"Success: {successes}/{len(df)}")
print(f"Total runtime: {total:.2f}s")
print(f"Median runtime: {median:.3f}s")
print("Graphs and summary saved to:", OUT)
