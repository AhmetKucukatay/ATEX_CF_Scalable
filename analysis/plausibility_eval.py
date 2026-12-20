"""
Two plausibility analyses for the report. Needs no model: only the graph and results_*.json files.

Part 1 - calibration of the paper's plausibility score.
  A plausibility score should rate REAL edges as plausible. We take random real edges u-w,
  remove each one and add it back (the result is exactly the real graph), and compare its score
  with adding a random 2-hop edge and a random far edge (no common neighbour) from the same u.
  Scores: the paper's formula as coded (compute_deg_diff / compute_motif_viol in utilty/utils.py)
  and as defined in the paper (per-node degree change, true clustering coefficient).

Part 2 - in-distribution MMD (D4Explainer, NeurIPS 2023; ProxyExplainer, ICML 2024; ICExplainer,
  AAAI 2026; statistics and kernels of GraphRNN, ICML 2018). For every successful explanation we
  take the target's 2-hop ego graph in the edited graph and compare the set of these graphs with a
  reference set by the MMD of degree, clustering and normalised-Laplacian-spectrum histograms with
  a Gaussian EMD kernel, as in GraphRNN's code that D4Explainer uses (degree: sigma 1; clustering:
  100 bins on [0,1], sigma 0.1, bin distance 1/100; spectrum: 200 bins on [0,2], sigma 1, bin
  distance 1). "sum" = degree + clustering + spectrum, as in ICExplainer's Table 3. Lower = better.
  --ref same (default; the protocol of D4Explainer and ICExplainer): the reference is the clean
      ego graphs of the SAME targets, i.e. each explanation is compared with the graphs it was made
      from. Use it with --common so that every run has the same reference set.
  --ref test: the reference is the clean ego graphs of all test nodes (our earlier variant); the
      same targets without edits are then printed as the sampling floor.
  With either reference, the same number and kind of edits made at random (random additions to
  non-neighbours, random deletions of the target's edges) are printed as a second reference.
  Third reference (only with --ref same): "real edges re-added (same size)". For each target with
  e edits we remove e of its real edges (at most deg-1, at least 1) and add them back; the MMD is
  taken between the graphs without and with these edges. Every edit is then an edge that really
  exists, so this row shows how far natural additions of the same size move each statistic.

Run from the repository root, e.g.:
    python analysis/plausibility_eval.py --data cora ^
        --results profiling/results_cora_50n_seed104_seq_t1_r1.json ^
                  profiling/results_cora_50n_seed104_seq_t1_staged_r2.json
"""
import argparse
import json
import os
import sys
from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist

ALPHA2, ALPHA3, K_PLAU, TAU_C = 1.5, 1.0, 1.0, 0.0   # values of config/config.py (α2, α3, k, TAU_C)


# ----------------------------------------------------------------- data
def load_data(name, base_path):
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
    A = ((A + A.T) > 0).tocsr()
    idx_test = np.asarray(data.idx_test).astype(int).ravel()
    return A, idx_test


def neighbour_sets(A):
    return [set(A.indices[A.indptr[i]:A.indptr[i + 1]].tolist()) for i in range(A.shape[0])]


def edited(nb0, added, removed):
    """Neighbour sets after edits, as a dict of the changed nodes only."""
    new = {}
    for u, w in added:
        new.setdefault(u, set(nb0[u])).add(w)
        new.setdefault(w, set(nb0[w])).add(u)
    for u, w in removed:
        new.setdefault(u, set(nb0[u])).discard(w)
        new.setdefault(w, set(nb0[w])).discard(u)
    return new


# ----------------------------------------------------------------- part 1: plausibility scores
def clustering_true(nb, i):
    n_i = nb(i)
    d = len(n_i)
    if d < 2:
        return 0.0
    return sum(len(nb(u) & n_i) for u in n_i) / 2.0 / (d * (d - 1) / 2.0)


def clustering_as_coded(d):
    """utilty/utils.py clustering_coefficient: triangles = diag(A^2)/2 = d/2 for a 0/1 graph."""
    return (d / 2.0) / (d * (d - 1) / 2.0 + 1e-8) if d > 1 else 0.0


def s_plau(L):
    return 2 * (1 - 1 / (1 + np.exp(-K_PLAU * L)))


def plausibility_scores(nb0, total_deg0, added, removed):
    """Returns (paper as coded, paper as defined) for one set of edits on the full graph."""
    new = edited(nb0, added, removed)
    nb1 = lambda i: new.get(i, nb0[i])
    # as coded: compute_deg_diff uses the total degree; compute_motif_viol uses clustering_as_coded
    total_deg1 = total_deg0 + 2 * len(added) - 2 * len(removed)
    deg_coded = abs(total_deg1 - total_deg0) / (1 + total_deg0)
    motif_coded = sum(max(abs(clustering_as_coded(len(new[i])) - clustering_as_coded(len(nb0[i]))) - TAU_C, 0)
                      for i in new)
    # as defined: per-node degree change and true clustering coefficient
    deg_def = sum(abs(len(new[i]) - len(nb0[i])) / (1 + len(nb0[i])) for i in new)
    affected = set(new)
    for u, w in list(added) + list(removed):
        affected |= (nb0[u] & nb0[w]) | (nb1(u) & nb1(w))
    motif_def = sum(max(abs(clustering_true(nb1, i) - clustering_true(lambda j: nb0[j], i)) - TAU_C, 0)
                    for i in affected)
    return (s_plau(ALPHA2 * deg_coded + ALPHA3 * motif_coded),
            s_plau(ALPHA2 * deg_def + ALPHA3 * motif_def))


def calibration(nb0, n_samples, rng):
    n = len(nb0)
    edges = [(u, w) for u in range(n) for w in nb0[u] if u < w]
    total = 2 * len(edges)
    groups = {"real edge (removed, added back)": [], "random 2-hop edge": [], "random far edge (no common nbr)": []}
    for idx in rng.choice(len(edges), min(n_samples, len(edges)), replace=False):
        u, w = edges[idx]
        base = list(nb0)
        base[u] = nb0[u] - {w}
        base[w] = nb0[w] - {u}
        groups["real edge (removed, added back)"].append(plausibility_scores(base, total - 2, [(u, w)], []))
        two = sorted({x for y in nb0[u] for x in nb0[y]} - nb0[u] - {u})
        if two:
            a = int(rng.choice(two))
            groups["random 2-hop edge"].append(plausibility_scores(nb0, total, [(u, a)], []))
        for _ in range(1000):
            a = int(rng.integers(n))
            if a != u and a not in nb0[u] and not (nb0[a] & nb0[u]):
                groups["random far edge (no common nbr)"].append(plausibility_scores(nb0, total, [(u, a)], []))
                break
    print("\n================ part 1: calibration of the paper's plausibility score (higher = more plausible)")
    print(f"{'single edge addition':36s}{'n':>6s}{'as coded':>12s}{'as defined':>12s}")
    for name, s in groups.items():
        s = np.array(s)
        print(f"{name:36s}{len(s):6d}{s[:, 0].mean():12.3f}{s[:, 1].mean():12.3f}")


# ----------------------------------------------------------------- part 2: MMD
def ego(nb, v, hops=2):
    seen = {v}
    q = deque([(v, 0)])
    while q:
        u, d = q.popleft()
        if d == hops:
            continue
        for w in nb(u):
            if w not in seen:
                seen.add(w)
                q.append((w, d + 1))
    return seen


def ego_stats(nb, v):
    nodes = ego(nb, v)
    sub = {i: nb(i) & nodes for i in nodes}
    deg = np.array([len(sub[i]) for i in nodes])
    deg_hist = np.bincount(deg).astype(float)
    clus = [clustering_true(lambda j: sub[j], i) for i in nodes]
    clus_hist = np.histogram(clus, bins=100, range=(0.0, 1.0))[0].astype(float)
    order = sorted(nodes)
    pos = {i: k for k, i in enumerate(order)}
    m = len(order)
    Asub = np.zeros((m, m))
    for i in order:
        for j in sub[i]:
            Asub[pos[i], pos[j]] = 1.0
    d = Asub.sum(1)
    with np.errstate(divide="ignore"):
        dinv = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    L = np.eye(m) - dinv[:, None] * Asub * dinv[None, :]
    L[d == 0, d == 0] = 0.0
    eig = np.linalg.eigvalsh(L)
    spec_hist = np.histogram(eig, bins=200, range=(-1e-5, 2.0))[0].astype(float)
    return deg_hist, clus_hist, spec_hist


def emd_kernel_matrix(X, Y, width, sigma):
    """Gaussian kernel on the 1-D EMD between normalised histograms (bins of the given width)."""
    L = max(max(len(x) for x in X), max(len(y) for y in Y))
    pad = lambda H: np.array([np.pad(h / h.sum(), (0, L - len(h))) for h in H])
    cx, cy = np.cumsum(pad(X), 1), np.cumsum(pad(Y), 1)
    emd = cdist(cx, cy, "cityblock") * width
    return np.exp(-emd ** 2 / (2 * sigma ** 2))


# (name, distance between neighbouring bins, sigma), as GraphRNN's gaussian_emd(sigma, distance_scaling)
# is called by D4Explainer's ood_stat.py: degree and spectrum with the defaults (sigma 1, scaling 1),
# clustering with sigma 0.1 and scaling = 100 bins
SETTINGS = [("degree", 1.0, 1.0), ("clustering", 0.01, 0.1), ("spectrum", 1.0, 1.0)]


def mmd(ref, pred, kxx_cache):
    out = []
    for s, (name, width, sigma) in enumerate(SETTINGS):
        X, Y = [r[s] for r in ref], [p[s] for p in pred]
        if name not in kxx_cache:
            kxx_cache[name] = emd_kernel_matrix(X, X, width, sigma).mean()
        out.append(kxx_cache[name] + emd_kernel_matrix(Y, Y, width, sigma).mean()
                   - 2 * emd_kernel_matrix(X, Y, width, sigma).mean())
    return out


def random_edits(nb0, r, rng):
    v = int(r["target_node"])
    n = len(nb0)
    add = []
    for _ in r["added_edges"]:
        for _ in range(1000):
            a = int(rng.integers(n))
            if a != v and a not in nb0[v] and (v, a) not in add:
                add.append((v, a))
                break
    nbrs = sorted(nb0[v])
    k = min(len(r["removed_edges"]), len(nbrs))
    rem = [(v, int(u)) for u in rng.choice(nbrs, k, replace=False)] if k else []
    return add, rem


def real_edge_pair(nb0, r, rng):
    """Ego statistics of the target without e of its real edges, and with them added back (= clean)."""
    v = int(r["target_node"])
    e = len(r["added_edges"]) + len(r["removed_edges"])
    nbrs = sorted(nb0[v])
    k = min(e, max(len(nbrs) - 1, 1), len(nbrs))
    rem = [(v, int(u)) for u in rng.choice(nbrs, k, replace=False)] if k else []
    new = edited(nb0, [], rem)
    return ego_stats(lambda j: new.get(j, nb0[j]), v), ego_stats(lambda j: nb0[j], v), k < e


def in_distribution(nb0, idx_test, paths, rng, common=False, ref_mode="same"):
    keep = None
    if common:  # only targets that every given run explains successfully
        sets = [{r["target_node"] for r in json.load(open(p)) if r["success"]} for p in paths]
        keep = set.intersection(*sets)
        print(f"\nrestricting part 2 to the {len(keep)} targets explained by every run")
    clean = lambda v: ego_stats(lambda j: nb0[j], v)
    if ref_mode == "test":
        print(f"computing clean 2-hop ego statistics for {len(idx_test)} test nodes ...")
        ref_test = [clean(int(v)) for v in idx_test]
        title = "vs clean ego graphs of all test nodes"
    else:
        title = "vs clean ego graphs of the same targets (D4Explainer / ICExplainer protocol)"
    print(f"\n================ part 2: in-distribution MMD {title} (lower = better)")
    print(f"{'':44s}{'n':>5s}{'degree':>10s}{'clustering':>12s}{'spectrum':>10s}{'sum':>9s}")
    for path in paths:
        with open(path) as f:
            results = [r for r in json.load(f) if r["success"] and (keep is None or r["target_node"] in keep)]
        name = os.path.splitext(os.path.basename(path))[0]
        rows = {"explanations": [], "random edits (same size)": []}
        same = []
        for r in results:
            v = int(r["target_node"])
            same.append(clean(v))
            new = edited(nb0, [tuple(map(int, e)) for e in r["added_edges"]],
                         [tuple(map(int, e)) for e in r["removed_edges"]])
            rows["explanations"].append(ego_stats(lambda j: new.get(j, nb0[j]), v))
            new_r = edited(nb0, *random_edits(nb0, r, rng))
            rows["random edits (same size)"].append(ego_stats(lambda j: new_r.get(j, nb0[j]), v))
        if ref_mode == "test":
            ref, cache = ref_test, CACHE_TEST
            rows = {"no edits (same targets)": same, **rows}
        else:
            ref, cache = same, {}
        print(name)
        for label, pred in rows.items():
            m = mmd(ref, pred, cache)
            print(f"  {label:42s}{len(pred):5d}{m[0]:10.4f}{m[1]:12.4f}{m[2]:10.4f}{sum(m):9.4f}")
        if ref_mode == "same":
            pairs = [real_edge_pair(nb0, r, rng) for r in results]
            m = mmd([a for a, _, _ in pairs], [b for _, b, _ in pairs], {})
            capped = sum(c for _, _, c in pairs)
            print(f"  {'real edges re-added (same size)':42s}{len(pairs):5d}{m[0]:10.4f}{m[1]:12.4f}{m[2]:10.4f}{sum(m):9.4f}"
                  + (f"   ({capped} targets had fewer real edges than edits)" if capped else ""))


CACHE_TEST = {}


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--calib-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--common", action="store_true", help="part 2 only on targets explained by every run")
    parser.add_argument("--ref", choices=["same", "test"], default="same",
                        help="MMD reference: clean ego graphs of the same targets (default) or of all test nodes")
    parser.add_argument("--skip-calibration", action="store_true", help="run part 2 only")
    args = parser.parse_args()
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    A, idx_test = load_data(args.data, base_path)
    nb0 = neighbour_sets(A)
    if not args.skip_calibration:
        calibration(nb0, args.calib_samples, np.random.default_rng(args.seed))
    in_distribution(nb0, idx_test, args.results, np.random.default_rng(args.seed), args.common, args.ref)
