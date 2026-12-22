import csv, json, glob, statistics as st
from collections import defaultdict
rows = [r for r in csv.DictReader(open("profiling/benchmark_runs.csv", encoding="utf-8"))
        if r["dataset"] == "BA-SHAPES" and r["tag"] in ("p1", "p2", "p3") and r["nodes"] == "50"]
walls = defaultdict(list)
for r in rows:
    key = f"seq_t{r['torch_threads']}" if r["mode"] == "sequential" else f"{r['scheduling']}_{r['workers']}w"
    walls[key].append(float(r["wall_clock_s"]))
base = st.mean(walls["seq_t1"])
print("BA-SHAPES, 50 targets, seed 104, corrected orbit table, 3 runs each")
for k in sorted(walls):
    v = walls[k]
    print(f"{k:12s} n={len(v)}  wall {st.mean(v):7.2f} s  speed-up {base/st.mean(v):.2f}x")
def sig(path):
    return {x["target_node"]: (x["success"], sorted(map(str, x["added_edges"])), sorted(map(str, x["removed_edges"])))
            for x in json.load(open(path, encoding="utf-8"))}
diff = 0; files = 0
for tag in ("p1", "p2", "p3"):
    ref = sig(f"profiling/results_BA-SHAPES_50n_seed104_seq_t1_{tag}.json")
    for f in glob.glob(f"profiling/results_BA-SHAPES_50n_seed104_*_{tag}.json"):
        files += 1
        diff += sum(1 for t, s in sig(f).items() if ref.get(t) != s)
print(f"equivalence: {files} result files, {diff} target records differ from the sequential run")
