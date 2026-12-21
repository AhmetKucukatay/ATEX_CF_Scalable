"""
The paper's evaluation metrics (evaluator_ac_gnnexplainer.py) recomputed from results_*.json
files, with every explanation evaluated on the FULL graph, so that the original ATEX-CF and
our variant are measured in exactly the same way.

For every target the recorded edits (added_edges / removed_edges) are applied to the full
adjacency matrix and the trained GCN is run on the full graph. Then, as in the evaluator:
  Misclassification : share of targets whose prediction changes
                      (evaluator: counts every target that flips, whatever its success flag)
  Fidelity          : mean over all targets of p_orig[c] - p_new[c], c = original prediction
  Explanation size  : mean number of edits (E, E+, E-) over the successful explanations
  Plausibility      : mean over successful explanations of 2 * (1 - sigmoid(k * L_plau)),
                      L_plau = a2 * compute_deg_diff + a3 * compute_motif_viol
                      (the paper's own functions from utilty/utils.py, on the full graph)
  Time              : mean wall-clock seconds per target (end_s - start_s)

Run from the repository root, e.g.:
    python analysis/paper_metrics.py --data cora ^
        --results profiling/results_cora_50n_seed104_seq_t1_r1.json ^
                  profiling/results_cora_50n_seed104_seq_t1_staged_r2.json
"""
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
parser.add_argument("--results", required=True, nargs="+", help="one or more results_*.json files")
args = parser.parse_args()

os.environ["ATEX_DATA"] = args.data
base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base_path)

import numpy as np
import torch
from deeprobust.graph.data import Dataset

from config.config import (TEST_MODEL, DEVICE, HIDDEN_CHANNELS, DROPOUT, LEARNING_RATE,
                           WEIGHT_DECAY, WITH_BIAS, GCN_LAYER, TAU_C, α2, α3, k)
from model.GCN import load_GCN_model
from utilty.utils import normalize_adj, compute_deg_diff, compute_motif_viol, CPU_Unpickler, BAShapesDataset

assert TEST_MODEL == "GCN", "this script only handles the GCN victim"

dataset_path = base_path + "/dataset"
if args.data == "cora":
    data = Dataset(root=dataset_path, name="cora")
else:
    with open(dataset_path + "/BAShapes.pickle", "rb") as f:
        data = BAShapesDataset(CPU_Unpickler(f).load())
adj, features, labels = data.adj, data.features, data.labels

model_path = os.path.join(base_path, f"model_save/{TEST_MODEL}/{args.data}/{GCN_LAYER}-layer/gcn_model.pth")
model = load_GCN_model(model_path, features, labels, HIDDEN_CHANNELS, DROPOUT, DEVICE,
                       LEARNING_RATE, WEIGHT_DECAY, WITH_BIAS, GCN_LAYER)
model.eval()
X = torch.tensor(features.toarray())
A0 = torch.tensor(adj.toarray())
with torch.no_grad():
    out0 = model.forward(X, normalize_adj(A0))

# ---- corrected plausibility (paper eq. 3-4 as defined in the paper, not as coded)
import scipy.sparse as sp
S0 = sp.csr_matrix(adj)
S0.setdiag(0)
S0.eliminate_zeros()
S0 = ((S0 + S0.T) > 0).tocsr()
NB0 = [set(S0.indices[S0.indptr[i]:S0.indptr[i + 1]].tolist()) for i in range(S0.shape[0])]


def local_clustering(nb, i):
    """True local clustering coefficient: edges among the neighbours / (d (d - 1) / 2)."""
    n_i = nb(i)
    d = len(n_i)
    if d < 2:
        return 0.0
    links = sum(len(nb(u) & n_i) for u in n_i) / 2.0
    return links / (d * (d - 1) / 2.0)


def corrected_plausibility(added, removed):
    """L_plau = a2 * sum_i |d'_i - d_i| / (1 + d_i) + a3 * sum_i max(|C'_i - C_i| - tau_c, 0),
    with per-node degrees and true clustering coefficients, on the full graph.
    Returns (S_plau, degree term, motif term)."""
    new_nb = {}

    def nb1(i):
        return new_nb.get(i, NB0[i])

    for u, w in added:
        new_nb.setdefault(u, set(NB0[u])).add(w)
        new_nb.setdefault(w, set(NB0[w])).add(u)
    for u, w in removed:
        new_nb.setdefault(u, set(NB0[u])).discard(w)
        new_nb.setdefault(w, set(NB0[w])).discard(u)
    deg_term = sum(abs(len(new_nb[i]) - len(NB0[i])) / (1 + len(NB0[i])) for i in new_nb)
    # clustering can change only at the endpoints and at their common neighbours
    affected = set(new_nb)
    for u, w in list(added) + list(removed):
        affected |= (NB0[u] & NB0[w]) | (nb1(u) & nb1(w))
    motif_term = sum(max(abs(local_clustering(nb1, i) - local_clustering(lambda j: NB0[j], i)) - TAU_C, 0.0)
                     for i in affected)
    L = α2 * deg_term + α3 * motif_term
    return 2 * (1 - 1 / (1 + np.exp(-k * L))), deg_term, motif_term


def evaluate(path):
    with open(path) as f:
        results = json.load(f)
    flips, flips_from_failed, fid = 0, 0, 0.0
    invalid, invalid_add = 0, 0
    sizes, adds, dels, plaus, times = [], [], [], [], []
    plaus_fix, deg_terms, motif_terms = [], [], []
    for r in results:
        v = int(r["target_node"])
        c = int(out0[v].argmax())
        if c != int(r["original_pred"]):
            print(f"WARNING {os.path.basename(path)} target {v}: model predicts {c}, file says {r['original_pred']}")
        A1 = A0.clone()
        for u, w in r["added_edges"]:
            A1[u, w] = 1.0
            A1[w, u] = 1.0
        for u, w in r["removed_edges"]:
            A1[u, w] = 0.0
            A1[w, u] = 0.0
        with torch.no_grad():
            o = model.forward(X, normalize_adj(A1))[v]
        flipped = int(o.argmax()) != c
        flips += int(flipped)
        flips_from_failed += int(flipped and not r["success"])
        if r["success"] and not flipped:  # recorded as a counterfactual, but no flip on the full graph
            invalid += 1
            invalid_add += int(len(r["added_edges"]) > 0)
        fid += float(torch.exp(out0[v])[c] - torch.exp(o)[c])
        times.append(r["end_s"] - r["start_s"])
        if r["success"]:
            sizes.append(r["explanation_size"])
            adds.append(len(r["added_edges"]))
            dels.append(len(r["removed_edges"]))
            L = α2 * compute_deg_diff(A0, A1) + α3 * compute_motif_viol(A0, A1, TAU_C)
            plaus.append(float(2 * (1 - 1 / (1 + torch.exp(-1 * k * L)))))
            s_fix, d_t, m_t = corrected_plausibility([tuple(map(int, e)) for e in r["added_edges"]],
                                                     [tuple(map(int, e)) for e in r["removed_edges"]])
            plaus_fix.append(s_fix)
            deg_terms.append(d_t)
            motif_terms.append(m_t)
    n = len(results)
    return dict(name=os.path.splitext(os.path.basename(path))[0], n=n,
                successes=sum(r["success"] for r in results),
                misclassification=flips / n, flips_from_failed=flips_from_failed,
                invalid=invalid, invalid_add=invalid_add,
                fidelity=fid / n, size=np.mean(sizes), e_plus=np.mean(adds), e_minus=np.mean(dels),
                plausibility=np.mean(plaus), plaus_fix=np.mean(plaus_fix),
                deg_term=np.mean(deg_terms), motif_term=np.mean(motif_terms), time=np.mean(times))


rows = [evaluate(p) for p in args.results]
print(f"\n================ paper metrics on the FULL graph: {args.data}")
fmt = "{:34s}" + "{:>14s}" * len(rows)
prefix = os.path.commonprefix([r["name"] for r in rows]) if len(rows) > 1 else ""
print(fmt.format("", *[(r["name"][len(prefix):] or r["name"])[-13:] for r in rows]))
for key, label, f in [("successes", "successes (recorded)", "{:d}"),
                      ("misclassification", "Misclassification (full graph)", "{:.3f}"),
                      ("flips_from_failed", "  of which recorded as failed", "{:d}"),
                      ("invalid", "recorded successes, no flip (full)", "{:d}"),
                      ("invalid_add", "  of which contain additions", "{:d}"),
                      ("fidelity", "Fidelity", "{:.4f}"),
                      ("size", "Explanation size E", "{:.2f}"),
                      ("e_plus", "  E+ (added)", "{:.2f}"),
                      ("e_minus", "  E- (removed)", "{:.2f}"),
                      ("plausibility", "Plausibility (paper code)", "{:.3f}"),
                      ("plaus_fix", "Plausibility (paper eq., corrected)", "{:.3f}"),
                      ("deg_term", "  degree term (mean, lower=better)", "{:.3f}"),
                      ("motif_term", "  motif term (mean, lower=better)", "{:.3f}"),
                      ("time", "Time per target (s)", "{:.2f}")]:
    print(fmt.format(label, *[f.format(r[key]) for r in rows]))
