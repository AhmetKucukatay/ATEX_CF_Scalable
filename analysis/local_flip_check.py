"""
Diagnostic: can a SINGLE local edge addition flip the prediction?

For every target in a results_*.json file, try adding one edge from the target to each
of its 2-hop non-neighbours (ranked by common neighbours, at most --max-cand of them),
run the trained GCN on the FULL graph, and record whether the target's prediction
changes. No optimisation is involved: this tells us whether local candidates are able
to produce counterfactuals at all, independently of ATEX-CF's mask optimisation.

Run from the repository root, e.g.:
    python analysis/local_flip_check.py --data cora ^
        --results profiling/results_cora_50n_seed104_seq_t1_r1.json

Writes analysis/out/<results-name>_localflip.csv and prints a summary.
"""
import argparse
import csv
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
parser.add_argument("--results", required=True, help="results_*.json (baseline run) for the target list")
parser.add_argument("--max-cand", type=int, default=100, help="max 2-hop candidates tried per target")
args = parser.parse_args()

os.environ["ATEX_DATA"] = args.data
base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base_path)

import numpy as np
import scipy.sparse as sp
import torch
from deeprobust.graph.data import Dataset

from config.config import (TEST_MODEL, DEVICE, HIDDEN_CHANNELS, DROPOUT, LEARNING_RATE,
                           WEIGHT_DECAY, WITH_BIAS, GCN_LAYER)
from model.GCN import load_GCN_model
from utilty.utils import normalize_adj, CPU_Unpickler, BAShapesDataset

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
pred0 = out0.argmax(dim=1)

S = sp.csr_matrix(adj, dtype=np.float64)
S.setdiag(0)
S.eliminate_zeros()
S = ((S + S.T) > 0).astype(np.float64).tocsr()

with open(args.results) as f:
    results = json.load(f)


def kind(r):
    if not r["success"]:
        return "fail"
    a, d = bool(r["added_edges"]), bool(r["removed_edges"])
    return "add+del" if (a and d) else ("add" if a else "del")


rows = []
for r in results:
    v = int(r["target_node"])
    orig = int(pred0[v])
    if orig != int(r["original_pred"]):
        print(f"WARNING target {v}: model predicts {orig}, results file says {r['original_pred']}")
    nb = set(S.indices[S.indptr[v]:S.indptr[v + 1]].tolist())
    cn = np.asarray(S[v].dot(S).todense()).ravel()
    cand = [i for i in np.nonzero(cn > 0)[0].tolist() if i != v and i not in nb]
    cand.sort(key=lambda i: (-cn[i], i))
    cand = cand[:args.max_cand]

    n_flip, first_flip, best_drop = 0, None, 0.0
    m0 = float(out0[v, orig] - torch.max(torch.cat([out0[v, :orig], out0[v, orig + 1:]])))
    for a in cand:
        A1 = A0.clone()
        A1[v, a] = 1.0
        A1[a, v] = 1.0
        with torch.no_grad():
            o = model.forward(X, normalize_adj(A1))[v]
        new = int(o.argmax())
        m1 = float(o[orig] - torch.max(torch.cat([o[:orig], o[orig + 1:]])))
        best_drop = max(best_drop, m0 - m1)
        if new != orig:
            n_flip += 1
            if first_flip is None:
                first_flip = (a, new, int(cn[a]))
    rows.append(dict(target=v, baseline=kind(r), orig_pred=orig, n_local=len(cand), n_flip=n_flip,
                     margin=round(m0, 4), best_margin_drop=round(best_drop, 4),
                     flip_node=first_flip[0] if first_flip else "",
                     flip_to=first_flip[1] if first_flip else "",
                     flip_cn=first_flip[2] if first_flip else ""))
    print(f"  target {v}: baseline={kind(r):8s} local candidates={len(cand):3d} flipping={n_flip}")

out_dir = os.path.join(base_path, "analysis", "out")
os.makedirs(out_dir, exist_ok=True)
name = os.path.splitext(os.path.basename(args.results))[0]
out = os.path.join(out_dir, f"{name}_localflip.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\n================ summary:", args.data, name)
print(f"targets with >= 1 flipping single local addition: {sum(r['n_flip'] > 0 for r in rows)}/{len(rows)}")
for k in ["add", "add+del", "del", "fail"]:
    g = [r for r in rows if r["baseline"] == k]
    if g:
        print(f"  baseline {k:8s}: {sum(r['n_flip'] > 0 for r in g)}/{len(g)}")
print(f"median margin before: {np.median([r['margin'] for r in rows]):.3f}   "
      f"median best margin drop by one local addition: {np.median([r['best_margin_drop'] for r in rows]):.3f}")
print(f"written: {out}")
