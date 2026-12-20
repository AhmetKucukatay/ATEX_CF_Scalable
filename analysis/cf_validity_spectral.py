"""
Measure two properties of existing ATEX-CF counterfactuals, without changing the explainer:

1. Full-graph validity: apply each explanation's added/removed edges to the FULL graph,
   run the trained GCN on the full graph, and check whether the target's prediction
   still differs from the original prediction. (The explainer itself optimises and
   checks the flip on a truncated subgraph.)

2. Spectral shift of the target's l-hop neighbourhood (GLaBD descriptor, TIFS eq. 22),
   for ATEX-CF's edits and for random edits of the same size (baseline). Also an
   anomaly score of the edited neighbourhood against clean neighbourhoods, and the
   paper's plausibility terms (eq. 3-4) computed correctly (per-node degree, true
   clustering coefficient).

Run from the repository root, e.g.:
    python analysis/cf_validity_spectral.py --data cora ^
        --results profiling/results_cora_50n_seed104_seq_t1_r1.json
    python analysis/cf_validity_spectral.py --data BA-SHAPES ^
        --results profiling/results_BA-SHAPES_50n_seed104_seq_t1_r1.json

Writes analysis/out/<results-name>_cfcheck.csv (one row per successful target)
and prints a summary.
"""
import argparse
import csv
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
parser.add_argument("--results", required=True, help="results_*.json written by acexplainer_subgraph.py")
parser.add_argument("--K", type=int, default=32, help="length of the spectral descriptor")
parser.add_argument("--random-reps", type=int, default=5, help="random edit sets per target")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

# config.py reads the dataset name from the environment at import time
os.environ["ATEX_DATA"] = args.data
base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base_path)

import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch
from deeprobust.graph.data import Dataset

from config.config import (TEST_MODEL, DEVICE, HIDDEN_CHANNELS, DROPOUT, LEARNING_RATE,
                           WEIGHT_DECAY, WITH_BIAS, GCN_LAYER)
from model.GCN import load_GCN_model
from utilty.utils import normalize_adj, CPU_Unpickler, BAShapesDataset

assert TEST_MODEL == "GCN", "this script only handles the GCN victim"
EPS = 1e-3
L_HOP = GCN_LAYER  # the target's prediction depends on its GCN_LAYER-hop neighbourhood


# ----------------------------------------------------------------- data and model
dataset_path = base_path + "/dataset"
if args.data == "cora":
    data = Dataset(root=dataset_path, name="cora")
else:
    with open(dataset_path + "/BAShapes.pickle", "rb") as f:
        pyg_data = CPU_Unpickler(f).load()
    data = BAShapesDataset(pyg_data)
adj, features, labels = data.adj, data.features, data.labels
idx_test = np.asarray(data.idx_test)

model_path = os.path.join(base_path, f"model_save/{TEST_MODEL}/{args.data}/{GCN_LAYER}-layer/gcn_model.pth")
gnn_model = load_GCN_model(model_path, features, labels, HIDDEN_CHANNELS, DROPOUT, DEVICE,
                           LEARNING_RATE, WEIGHT_DECAY, WITH_BIAS, GCN_LAYER)
feat_t = torch.tensor(features.toarray())
dense_adj = torch.tensor(adj.toarray())  # same construction as acexplainer_subgraph.py

with torch.no_grad():
    pre_output = gnn_model.forward(feat_t, normalize_adj(dense_adj))
orig_pred_all = pre_output.argmax(dim=1).numpy()

A0 = sp.csr_matrix(adj, dtype=np.float64)
A0.setdiag(0)
A0.eliminate_zeros()
A0 = ((A0 + A0.T) > 0).astype(np.float64).tocsr()
n_nodes = A0.shape[0]


# ----------------------------------------------------------------- graph helpers
def apply_edits(A, added, removed):
    A = A.tolil(copy=True)
    for u, v in added:
        A[u, v] = 1.0
        A[v, u] = 1.0
    for u, v in removed:
        A[u, v] = 0.0
        A[v, u] = 0.0
    A = A.tocsr()
    A.eliminate_zeros()
    return A


def ego_nodes(A, v, hops):
    """Nodes within `hops` hops of v (including v)."""
    frontier = {v}
    seen = {v}
    for _ in range(hops):
        nxt = set()
        for u in frontier:
            nxt.update(A.indices[A.indptr[u]:A.indptr[u + 1]].tolist())
        nxt -= seen
        seen |= nxt
        frontier = nxt
    return np.array(sorted(seen))


def spectral_descriptor(A_sub, K):
    """GLaBD descriptor: sorted normalized-Laplacian eigenvalues sampled at K normalized ranks."""
    n = A_sub.shape[0]
    if n < 2:
        return np.zeros(K)
    deg = np.asarray(A_sub.sum(axis=1)).ravel()
    with np.errstate(divide="ignore"):
        dinv = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L = np.eye(n) - (dinv[:, None] * A_sub.toarray() * dinv[None, :])
    lam = np.clip(np.linalg.eigvalsh(L), 0.0, 2.0)
    ranks = np.arange(n) / (n - 1)
    return np.interp(np.arange(1, K + 1) / K, ranks, lam)


def ego_descriptor(A, v):
    nodes = ego_nodes(A, v, L_HOP)
    return spectral_descriptor(A[nodes][:, nodes], args.K), len(nodes)


def clustering(A_sub):
    """True local clustering coefficient for every node of A_sub."""
    Ad = A_sub.toarray()
    deg = Ad.sum(axis=1)
    tri = np.diag(Ad @ Ad @ Ad) / 2.0
    denom = deg * (deg - 1) / 2.0
    return np.where(denom > 0, tri / np.maximum(denom, 1e-12), 0.0)


def paper_plausibility_terms(A_before, A_after, v):
    """Eq. 3-4 of the paper, computed per node on the target's l-hop neighbourhood."""
    nodes = np.union1d(ego_nodes(A_before, v, L_HOP), ego_nodes(A_after, v, L_HOP))
    Sb, Sa = A_before[nodes][:, nodes], A_after[nodes][:, nodes]
    db = np.asarray(Sb.sum(axis=1)).ravel()
    da = np.asarray(Sa.sum(axis=1)).ravel()
    deg_anom = float(np.sum(np.abs(da - db) / (1.0 + db)))
    motif_viol = float(np.sum(np.abs(clustering(Sa) - clustering(Sb))))
    return deg_anom, motif_viol


def full_graph_pred(added, removed, v):
    edited = dense_adj.clone()
    for a, b in added:
        edited[a, b] = 1
        edited[b, a] = 1
    for a, b in removed:
        edited[a, b] = 0
        edited[b, a] = 0
    with torch.no_grad():
        out = gnn_model.forward(feat_t, normalize_adj(edited))
    return int(out[v].argmax().item())


# ----------------------------------------------------------------- clean reference
print(f"Computing clean {L_HOP}-hop descriptors for {len(idx_test)} test nodes ...")
ref = np.array([ego_descriptor(A0, int(v))[0] for v in idx_test])
mu, sigma = ref.mean(axis=0), ref.std(axis=0)


def spec_shift(desc_after, desc_before):
    """TIFS eq. 22: mean squared shift in units of the clean standard deviation."""
    return float(np.mean(((desc_after - desc_before) / (sigma + EPS)) ** 2))


def anomaly_score(desc):
    """Distance of a neighbourhood from the clean population (statistical detector)."""
    return float(np.mean(((desc - mu) / (sigma + EPS)) ** 2))


clean_scores = np.array([anomaly_score(d) for d in ref])
threshold = float(np.quantile(clean_scores, 0.95))  # detector calibrated to 5% FPR on clean


# ----------------------------------------------------------------- per-target loop
with open(args.results) as f:
    results = json.load(f)
successes = [r for r in results if r["success"]]
rng = np.random.default_rng(args.seed)
dist = None
rows = []

for r in successes:
    v = int(r["target_node"])
    added = [tuple(map(int, e)) for e in r["added_edges"]]
    removed = [tuple(map(int, e)) for e in r["removed_edges"]]
    if orig_pred_all[v] != r["original_pred"]:
        print(f"  warning: target {v}: original_pred {r['original_pred']} in json, {orig_pred_all[v]} now")

    # 1. full-graph validity
    new_pred_full = full_graph_pred(added, removed, v)
    valid_full = new_pred_full != orig_pred_all[v]

    # distance (in the original graph) from the target to each added endpoint
    other = [b if a == v else a for a, b in added]
    if other:
        d = shortest_path(A0, unweighted=True, indices=[v])[0]
        hop_dist = [float(d[o]) for o in other]
    else:
        hop_dist = []

    # 2. spectral shift and anomaly score of the edited neighbourhood
    A1 = apply_edits(A0, added, removed)
    desc0, n0 = ego_descriptor(A0, v)
    desc1, n1 = ego_descriptor(A1, v)
    shift_cf = spec_shift(desc1, desc0)
    score_cf = anomaly_score(desc1)
    score_orig = anomaly_score(desc0)
    deg_anom, motif_viol = paper_plausibility_terms(A0, A1, v)

    # random edits of the same size: additions v-x with random non-neighbours x,
    # deletions among the edges inside v's 1-hop set (the code's deletion candidates)
    one_hop = set(ego_nodes(A0, v, 1).tolist())
    del_pool = [(a, b) for a in one_hop for b in A0.indices[A0.indptr[a]:A0.indptr[a + 1]]
                if b in one_hop and a < b]
    non_nb = np.setdiff1d(np.arange(n_nodes), list(one_hop))
    shifts_rand, scores_rand = [], []
    for _ in range(args.random_reps):
        ra = [(v, int(x)) for x in rng.choice(non_nb, size=len(added), replace=False)] if added else []
        k = min(len(removed), len(del_pool))
        rd = [del_pool[i] for i in rng.choice(len(del_pool), size=k, replace=False)] if k else []
        Ar = apply_edits(A0, ra, rd)
        dr, _ = ego_descriptor(Ar, v)
        shifts_rand.append(spec_shift(dr, desc0))
        scores_rand.append(anomaly_score(dr))

    rows.append({
        "target": v, "n_added": len(added), "n_removed": len(removed),
        "max_hop_dist_added": max(hop_dist) if hop_dist else "",
        "orig_pred": int(orig_pred_all[v]), "new_pred_sub": int(r["new_pred"]),
        "new_pred_full": new_pred_full, "valid_full": int(valid_full),
        "ego_nodes_before": n0, "ego_nodes_after": n1,
        "spec_shift_cf": round(shift_cf, 4), "spec_shift_random": round(float(np.mean(shifts_rand)), 4),
        "anomaly_orig": round(score_orig, 4), "flag_orig": int(score_orig > threshold),
        "anomaly_cf": round(score_cf, 4), "flag_cf": int(score_cf > threshold),
        "flag_random": round(float(np.mean([s > threshold for s in scores_rand])), 2),
        "deg_anom_fixed": round(deg_anom, 4), "motif_viol_fixed": round(motif_viol, 4),
    })
    print(f"  target {v}: +{len(added)} -{len(removed)} full-graph valid={bool(valid_full)} "
          f"shift cf={shift_cf:.3f} random={np.mean(shifts_rand):.3f}")


# ----------------------------------------------------------------- output
out_dir = os.path.join(base_path, "analysis", "out")
os.makedirs(out_dir, exist_ok=True)
name = os.path.splitext(os.path.basename(args.results))[0]
out_csv = os.path.join(out_dir, f"{name}_cfcheck.csv")
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)


def frac(xs):
    return f"{sum(xs)}/{len(xs)}" if xs else "0/0"


with_add = [x for x in rows if x["n_added"] > 0]
del_only = [x for x in rows if x["n_added"] == 0]
print("\n================ summary:", args.data, name)
print(f"targets: {len(results)}   successes (subgraph): {len(rows)}")
print(f"full-graph valid, all successes:      {frac([x['valid_full'] for x in rows])}")
print(f"full-graph valid, with additions:     {frac([x['valid_full'] for x in with_add])}")
print(f"full-graph valid, deletions only:     {frac([x['valid_full'] for x in del_only])}")
print(f"misclassification, subgraph (paper):  {len(rows) / len(results):.3f}")
print(f"misclassification, full graph:        {sum(x['valid_full'] for x in rows) / len(results):.3f}")
sc = np.array([x["spec_shift_cf"] for x in rows])
sr = np.array([x["spec_shift_random"] for x in rows])
print(f"spectral shift, ATEX-CF: mean {sc.mean():.3f}  median {np.median(sc):.3f}")
print(f"spectral shift, random:  mean {sr.mean():.3f}  median {np.median(sr):.3f}")
print(f"ATEX-CF shift > random shift: {int((sc > sr).sum())}/{len(rows)}")
print(f"detector flags, unedited target neighbourhoods: {np.mean([x['flag_orig'] for x in rows]):.2f}")
print(f"detector flags (5% FPR on clean): ATEX-CF {np.mean([x['flag_cf'] for x in rows]):.2f}  "
      f"random {np.mean([x['flag_random'] for x in rows]):.2f}")
print(f"written: {out_csv}")
