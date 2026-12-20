"""
Edge-level plausibility of existing ATEX-CF counterfactual edits. Needs no model:
only the graph, the node features, the ground-truth labels and a results_*.json file.

For every edge that ATEX-CF ADDED we measure
  same_label : the two endpoints have the same ground-truth class
               (edge homophily, as in Zhu et al., KDD'22)
  cos, jac   : cosine / Jaccard similarity of the endpoints' features
               (Wu et al., IJCAI'19; Chen et al., ICLR'22)
  cn         : number of common neighbours of the endpoints
               (the simplest link-prediction score; idea of EDoG, Xu et al. 2022)
  dist       : shortest-path distance between the endpoints before the addition
  deg_a      : degree of the added (non-target) endpoint
and compare with two reference groups:
  real   : real edges of the graph (dist measured with that edge removed)
  random : edges from the same targets to uniformly random non-neighbours

We also report
  - label agreement of REMOVED edges vs the target's edges that were kept,
  - local alternatives: non-neighbours at exactly 2 hops with another class.

Run from the repository root, e.g.:
    python analysis/cf_edge_plausibility.py --data cora ^
        --results profiling/results_cora_50n_seed104_seq_t1_r1.json
    python analysis/cf_edge_plausibility.py --data BA-SHAPES ^
        --results profiling/results_BA-SHAPES_50n_seed104_seq_t1_r1.json

Writes analysis/out/<results-name>_edgeplaus.csv (one row per measured edge, with
its group) and prints a summary.
"""
import argparse
import csv
import json
import os
import sys
from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.stats import fisher_exact, mannwhitneyu


# ----------------------------------------------------------------- data
def load_data(name, base_path):
    """Same loaders as acexplainer_subgraph.py. Returns A (symmetric 0/1 csr, no
    self loops), X (dense float array) and y (int array)."""
    os.environ["ATEX_DATA"] = name
    sys.path.insert(0, base_path)
    from utilty.utils import CPU_Unpickler, BAShapesDataset
    dataset_path = base_path + "/dataset"
    if name == "cora":
        from deeprobust.graph.data import Dataset
        data = Dataset(root=dataset_path, name="cora")
    else:
        with open(dataset_path + "/BAShapes.pickle", "rb") as f:
            data = BAShapesDataset(CPU_Unpickler(f).load())
    A = sp.csr_matrix(data.adj, dtype=np.float64)
    A.setdiag(0)
    A.eliminate_zeros()
    A = ((A + A.T) > 0).astype(np.float64).tocsr()
    X = data.features
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    y = np.asarray(data.labels).astype(int).ravel()
    return A, X.astype(np.float64), y


# ----------------------------------------------------------------- helpers
def other_end(edge, v):
    a, b = int(edge[0]), int(edge[1])
    return b if a == v else a


def bfs_dist(nbrs, src, dst, skip_edge=None, cutoff=50):
    """Unweighted distance src->dst; optionally ignore one undirected edge."""
    if src == dst:
        return 0.0
    seen = {src}
    q = deque([(src, 0)])
    while q:
        u, d = q.popleft()
        if d >= cutoff:
            break
        for w in nbrs[u]:
            if skip_edge is not None and {u, w} == skip_edge:
                continue
            if w == dst:
                return float(d + 1)
            if w not in seen:
                seen.add(w)
                q.append((w, d + 1))
    return float("inf")


def analyze(A, X, y, results, n_real=300, n_rand=20, seed=0, data=None):
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    nbrs = [set(A.indices[A.indptr[i]:A.indptr[i + 1]].tolist()) for i in range(n)]
    deg = np.array([len(s) for s in nbrs])
    norm = np.linalg.norm(X, axis=1)
    nnz = (X != 0).sum(axis=1)
    Xb = (X != 0).astype(np.float64)

    def feats(v, a, dist):
        inter = float(Xb[v] @ Xb[a])
        union = nnz[v] + nnz[a] - inter
        return dict(same_label=int(y[v] == y[a]),
                    cos=float(X[v] @ X[a] / (norm[v] * norm[a] + 1e-12)),
                    jac=inter / union if union > 0 else 0.0,
                    cn=len(nbrs[v] & nbrs[a]), dist=dist, deg_a=int(deg[a]))

    succ = [r for r in results if r["success"]]
    add = [(r["target_node"], other_end(e, r["target_node"])) for r in succ for e in r["added_edges"]]
    rem = [(r["target_node"], other_end(e, r["target_node"])) for r in succ for e in r["removed_edges"]]

    # sanity checks: the node ids of the results file must match this graph
    print(f"successful explanations: {len(succ)} / {len(results)}")
    print(f"added edges: {len(add)} (absent from the graph: {sum(a not in nbrs[v] for v, a in add)})")
    print(f"removed edges: {len(rem)} (present in the graph: {sum(a in nbrs[v] for v, a in rem)})")
    touching = sum(1 for r in succ for e in r["added_edges"] + r["removed_edges"]
                   if r["target_node"] in (int(e[0]), int(e[1])))
    print(f"edits touching their target: {touching} / {len(add) + len(rem)}")

    targets = sorted({r["target_node"] for r in results})
    D = shortest_path(A, unweighted=True, indices=targets)
    drow = {v: i for i, v in enumerate(targets)}

    rows = []
    for v, a in add:
        rows.append(dict(group="atex_cf", target=v, other=a, **feats(v, a, D[drow[v], a])))
    E = np.array(sp.triu(A, 1).nonzero()).T
    for u, w in E[rng.choice(len(E), min(n_real, len(E)), replace=False)]:
        u, w = int(u), int(w)
        rows.append(dict(group="real", target=u, other=w,
                         **feats(u, w, bfs_dist(nbrs, u, w, skip_edge={u, w}))))
    for v, _ in add:
        for _ in range(n_rand):
            a = int(rng.integers(n))
            while a == v or a in nbrs[v]:
                a = int(rng.integers(n))
            rows.append(dict(group="random", target=v, other=a, **feats(v, a, D[drow[v], a])))

    # ---- summary table
    def col(g, k):
        return np.array([r[k] for r in rows if r["group"] == g], dtype=float)

    groups = ["real", "atex_cf", "random"]
    print("\n                      real edges   ATEX-CF adds   random")
    stats = [("n", lambda g: len(col(g, "cn"))),
             ("same class", lambda g: col(g, "same_label").mean()),
             ("cosine (median)", lambda g: np.median(col(g, "cos"))),
             ("Jaccard = 0", lambda g: (col(g, "jac") == 0).mean()),
             ("no common nbr", lambda g: (col(g, "cn") == 0).mean()),
             ("dist (median)", lambda g: np.median(col(g, "dist"))),
             ("dist (min)", lambda g: np.min(col(g, "dist"))),
             ("dist (max, finite)", lambda g: np.max(col(g, "dist")[np.isfinite(col(g, "dist"))])),
             ("dist == 2", lambda g: (col(g, "dist") == 2).mean()),
             ("dist >= 3", lambda g: (col(g, "dist") >= 3).mean()),
             ("deg other (median)", lambda g: np.median(col(g, "deg_a")))]
    for name, f in stats:
        vals = [f(g) if len(col(g, "cn")) else float("nan") for g in groups]
        print(f"{name:20s}" + "".join(f"{x:13.3f}" for x in vals))

    # ---- concentration of the added endpoints ("universal" attack nodes)
    if add:
        from collections import Counter
        ends = Counter(a for _, a in add)
        print(f"\nadded edges: {len(add)}, distinct added endpoints: {len(ends)}, "
              f"most frequent: {ends.most_common(3)}")
        if data == "BA-SHAPES":
            # BA-SHAPES layout: nodes 0-299 form the BA base graph, then 80 houses of 5 consecutive ids
            house = lambda i: None if i < 300 else (i - 300) // 5
            same_house = sum(1 for v, a in add if house(v) is not None and house(v) == house(a))
            print(f"added edges inside the target's own house: {same_house}/{len(add)}")

    # ---- tests (ATEX-CF vs each reference)
    if add:
        k = int(col("atex_cf", "same_label").sum()); m = len(add)
        for ref in ["real", "random"]:
            r_ = col(ref, "same_label")
            p = fisher_exact([[k, m - k], [int(r_.sum()), len(r_) - int(r_.sum())]])[1]
            print(f"same class: ATEX-CF {k}/{m} vs {ref} {int(r_.sum())}/{len(r_)}  Fisher p = {p:.2g}")
        z = int((col("atex_cf", "cn") == 0).sum()); zr = int((col("real", "cn") == 0).sum())
        p = fisher_exact([[z, m - z], [zr, len(col("real", "cn")) - zr]])[1]
        print(f"no common neighbour: ATEX-CF {z}/{m} vs real {zr}/{len(col('real', 'cn'))}  Fisher p = {p:.2g}")
        if np.ptp(X, axis=0).sum() == 0 or np.ptp(col("real", "cos")) == 0:
            print("cosine: features carry no information on this dataset (all identical)")
        else:
            for ref in ["real", "random"]:
                p = mannwhitneyu(col("atex_cf", "cos"), col(ref, "cos"))[1]
                print(f"cosine: ATEX-CF vs {ref}  Mann-Whitney p = {p:.2g}")

    # ---- removed edges: label agreement vs the kept edges of the same targets
    if rem:
        rs = np.array([int(y[v] == y[u]) for v, u in rem])
        kept = []
        for r in succ:
            v = r["target_node"]
            removed = {other_end(e, v) for e in r["removed_edges"]}
            if removed:
                kept += [int(y[v] == y[u]) for u in nbrs[v] if u not in removed]
        kept = np.array(kept)
        p = fisher_exact([[rs.sum(), len(rs) - rs.sum()], [kept.sum(), len(kept) - kept.sum()]])[1] if len(kept) else float("nan")
        print(f"\nremoved edges same class: {rs.sum()}/{len(rs)}; kept edges of the same targets: "
              f"{kept.sum()}/{len(kept)}  Fisher p = {p:.2g}")

    # ---- local alternatives (non-neighbours at exactly 2 hops)
    with_add = [r for r in succ if r["added_edges"]]
    has_new = sum(int(((D[drow[r["target_node"]]] == 2) & (y == r["new_pred"])).any()) for r in with_add)
    print(f"\nsuccesses with additions that have a 2-hop node of the new class: {has_new}/{len(with_add)}")
    failed = [r for r in results if not r["success"]]
    has_other = sum(int(((D[drow[r["target_node"]]] == 2) & (y != r["original_pred"])).any()) for r in failed)
    print(f"failed targets that have a 2-hop node of another class: {has_other}/{len(failed)}")
    return rows


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
    parser.add_argument("--results", required=True, help="results_*.json written by acexplainer_subgraph.py")
    parser.add_argument("--n-real", type=int, default=300, help="real edges sampled as reference")
    parser.add_argument("--n-rand", type=int, default=20, help="random non-edges per added edge")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    A, X, y = load_data(args.data, base_path)
    with open(args.results) as f:
        results = json.load(f)
    rows = analyze(A, X, y, results, args.n_real, args.n_rand, args.seed, args.data)

    out_dir = os.path.join(base_path, "analysis", "out")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.results))[0]
    out = os.path.join(out_dir, f"{name}_edgeplaus.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
