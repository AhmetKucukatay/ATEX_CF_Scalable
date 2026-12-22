import json, statistics as st
for ds in ("BA-SHAPES",):
    for tag in ("p1", "p2", "p3"):
        r = json.load(open(f"profiling/results_{ds}_50n_seed104_seq_t1_{tag}.json", encoding="utf-8"))
        d = {x["target_node"]: x["end_s"] - x["start_s"] for x in r}; t = sum(d.values())
        top = max(d, key=d.get)
        p = json.load(open(f"profiling/results_{ds}_50n_seed104_dynamic_8w_local1_{tag}.json", encoding="utf-8"))
        x = [y for y in p if y["target_node"] == top][0]
        print(f"{ds} {tag}: seq total {t:.1f} s, top target {top} {d[top]:.1f} s ({100*d[top]/t:.1f}%), median {st.median(d.values()):.2f} s; "
              f"8 workers: top starts {x['start_s']:.1f} s, ends {x['end_s']:.1f} s, last end {max(y['end_s'] for y in p):.1f} s")
