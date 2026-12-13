import csv
import statistics as st
from collections import defaultdict

import matplotlib.pyplot as plt

with open("profiling/benchmark_runs.csv", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f)
            if r["tag"] in ("r1", "r2", "r3") and r["nodes"] == "50"]

walls = defaultdict(list)
for r in rows:
    if r["mode"] == "sequential":
        key = (r["dataset"], f"seq_t{r['torch_threads']}")
    else:
        key = (r["dataset"], f"{r['scheduling']}_{r['workers']}")
    walls[key].append(float(r["wall_clock_s"]))

workers = [1, 2, 4, 8, 16]
fig, ax = plt.subplots(figsize=(7, 4))
for ds, label in [("cora", "Cora"), ("BA-SHAPES", "BA-SHAPES")]:
    base = st.mean(walls[(ds, "seq_t1")])
    mean, lo, hi = [], [], []
    for w in workers:
        runs = walls[(ds, f"dynamic_{w}")]
        m = base / st.mean(runs)
        sp = [base / x for x in runs]
        mean.append(m)
        lo.append(m - min(sp))
        hi.append(max(sp) - m)
    ax.errorbar(workers, mean, yerr=[lo, hi], marker="o", capsize=3, label=label)

ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Sequential")
ax.set_xscale("log", base=2)
ax.set_xticks(workers)
ax.set_xticklabels([str(w) for w in workers])
ax.set_xlabel("Worker processes (dynamic scheduling)")
ax.set_ylabel("Speedup over sequential (1 thread)")
ax.set_title("ATEX-CF: CPU-parallel speedup, 50 targets, mean of 3 runs")
ax.legend()
fig.tight_layout()
fig.savefig("profiling/speedup_vs_workers.png", dpi=200)
print("Saved profiling/speedup_vs_workers.png")