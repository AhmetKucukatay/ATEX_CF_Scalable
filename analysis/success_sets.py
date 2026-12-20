"""
Which targets does each run explain? Compares the recorded success sets of several
results_*.json files target by target.

The recorded success flag equals success on the full graph only for runs with exact
evaluation (ATEX_CAND = staged, attack_exact, local_only, joint). For the original
ATEX-CF (r1) and local_r1 it is the subgraph result; full-graph validity of those runs is
in paper_metrics.py.

Run from the repository root, e.g.:
    python analysis/success_sets.py ^
        profiling/results_BA-SHAPES_50n_seed104_seq_t1_staged_r2.json ^
        profiling/results_BA-SHAPES_50n_seed104_seq_t1_abl_attack_exact.json
The first file is the reference; every other file is compared with it.
"""
import json
import os
import sys


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = json.load(f)
    return {int(r["target_node"]): bool(r["success"]) for r in rows}


def name(path):
    return os.path.basename(path).replace("results_", "").replace(".json", "")


paths = sys.argv[1:]
if len(paths) < 2:
    sys.exit("give at least two results_*.json files")

runs = [(name(p), load(p)) for p in paths]
ref_name, ref = runs[0]
print(f"reference: {ref_name}")
for n, r in runs:
    ok = sorted(t for t, s in r.items() if s)
    fail = sorted(t for t, s in r.items() if not s)
    print(f"\n{n}: {len(ok)}/{len(r)} recorded successes")
    print(f"  failed: {fail}")

for n, r in runs[1:]:
    if set(r) != set(ref):
        print(f"\nWARNING: {n} has a different target set than the reference")
    common = sorted(set(r) & set(ref))
    only_ref = [t for t in common if ref[t] and not r[t]]
    only_run = [t for t in common if r[t] and not ref[t]]
    print(f"\n{ref_name} vs {n}:")
    print(f"  same success set: {not only_ref and not only_run}")
    print(f"  explained only by {ref_name}: {only_ref}")
    print(f"  explained only by {n}: {only_run}")
