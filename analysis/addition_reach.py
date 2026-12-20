"""
Why added edges are mis-evaluated on ATEX-CF's subgraph. Needs no model: only the graph and results_*.json.

ATEX-CF evaluates an explanation on the target's (L+1)-hop subgraph (L = GCN layers, 2 on Cora and
BA-SHAPES) plus the chosen attack nodes, which enter WITHOUT their own neighbours. For every added edge
(v, a) of a successful explanation this script reports:
  dist      shortest-path distance from target v to a in the original graph
  in_sub    whether a lies inside v's (L+1)-hop subgraph (then its neighbours there are present)
  deg_full  degree of a in the full graph
  deg_seen  number of a's neighbours present in v's (L+1)-hop subgraph (0 if a lies outside it)
In the full graph a's first-layer representation aggregates deg_full neighbours with normalisation
1/sqrt((deg_full+2)(d_v+2)) after the addition (self-loops included); in the original subgraph it sees
deg_seen neighbours and the normalisation uses deg_seen+2.

Run from the repository root, e.g.:
    python analysis/addition_reach.py --data cora --results profiling/results_cora_50n_seed104_seq_t1_r1.json
"""
import argparse
import json
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plausibility_eval import load_data, neighbour_sets  # same loader as the other analyses


def distances(nb, v, max_d=50):
    d = {v: 0}
    q = deque([v])
    while q:
        u = q.popleft()
        if d[u] >= max_d:
            continue
        for w in nb[u]:
            if w not in d:
                d[w] = d[u] + 1
                q.append(w)
    return d


def report(nb, path, hops, show):
    with open(path) as f:
        results = json.load(f)
    rows = []
    for r in results:
        if not r["success"] or not r["added_edges"]:
            continue
        v = int(r["target_node"])
        d = distances(nb, v)
        sub = {u for u, k in d.items() if k <= hops}
        for e in r["added_edges"]:
            a = int(e[1]) if int(e[0]) == v else int(e[0])
            in_sub = a in sub
            rows.append((v, a, d.get(a, -1), in_sub, len(nb[a]), len(nb[a] & sub) if in_sub else 0))
    name = os.path.splitext(os.path.basename(path))[0]
    print(f"\n{name}: {len(rows)} added edges in successful explanations")
    if not rows:
        return
    if show:
        print(f"  {'target':>7s}{'added':>7s}{'dist':>6s}{'in_sub':>8s}{'deg_full':>10s}{'deg_seen':>10s}")
        for v, a, dist, ins, df, ds in rows:
            print(f"  {v:7d}{a:7d}{dist:6d}{str(ins):>8s}{df:10d}{ds:10d}")
    arr = np.array([(r[2], r[3], r[4], r[5]) for r in rows], float)
    dist = arr[:, 0]
    out = arr[:, 1] == 0
    print(f"  outside the {hops}-hop subgraph: {int(out.sum())}/{len(rows)}"
          f"   distance: min {int(dist[dist >= 0].min())}, median {np.median(dist[dist >= 0]):.0f}, max {int(dist.max())}")
    print(f"  degree of added node, full graph: median {np.median(arr[:, 2]):.0f}, mean {arr[:, 2].mean():.1f}, max {int(arr[:, 2].max())}")
    print(f"  neighbours of added node seen in subgraph: median {np.median(arr[:, 3]):.0f}, mean {arr[:, 3].mean():.1f}")
    ratio = np.sqrt((arr[:, 2] + 2) / (arr[:, 3] + 2))
    print(f"  message weight a->v, subgraph / full graph = sqrt((deg_full+2)/(deg_seen+2)):"
          f" median {np.median(ratio):.2f}, max {ratio.max():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--hops", type=int, default=3, help="subgraph radius = GCN layers + 1 (3 on Cora and BA-SHAPES)")
    parser.add_argument("--show", action="store_true", help="print every added edge")
    args = parser.parse_args()
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    A, _ = load_data(args.data, base_path)
    nb = neighbour_sets(A)
    for p in args.results:
        report(nb, p, args.hops, args.show)
