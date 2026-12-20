"""
Two more plausibility measures for existing explanations (results_*.json). Needs torch and PyG.

1) HAO node-centric homophily (Chen et al., ICLR 2022, Definition 3.3):
       h_u = cos(r_u, x_u),   r_u = sum_{j in N(u)} x_j / (sqrt(d_j) sqrt(d_u))
   An unnoticeable edit should change h little. For every explanation we report the change of
   the target's homophily (after - before), the summed |change| over all nodes whose h changes
   (endpoints and their neighbours, whose aggregation weights change with the endpoint degree),
   and the share of targets whose homophily after the edit falls below the 5th percentile of the
   clean homophily of all nodes. Needs informative node features (not BA-SHAPES).

2) Link plausibility under a learned link predictor: a graph auto-encoder (GAE; Kipf & Welling,
   2016: 2-layer GCN encoder, inner-product decoder) trained on 90% of the edges, with 10% held
   out to report its test AUC. Score of an added edge = sigmoid(z_u . z_w); higher = more
   plausible. References: held-out real edges and random non-edges. (Removed edges are real
   edges that the model was trained on, so their scores are reported only for completeness.)
   For graphs without informative features (BA-SHAPES) the encoder gets one-hot node ids.

Each run also gets a random reference: the same number and kind of edits made at random.

Run from the repository root, e.g.:
    python analysis/plausibility_learned.py --data cora ^
        --results profiling/results_cora_50n_seed104_seq_t1_r1.json ^
                  profiling/results_cora_50n_seed104_seq_t1_staged_r2.json
"""
import argparse
import json
import os
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
parser.add_argument("--results", nargs="+", required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--epochs", type=int, default=300)
args = parser.parse_args()

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(base_path, "analysis"))
from plausibility_eval import load_data, neighbour_sets, edited, random_edits  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch_geometric.nn import GCNConv  # noqa: E402
from torch_geometric.utils import negative_sampling  # noqa: E402

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

# ----------------------------------------------------------------- data
A, idx_test = load_data(args.data, base_path)
nb0 = neighbour_sets(A)
N = len(nb0)
os.environ["ATEX_DATA"] = args.data
if args.data == "cora":
    from deeprobust.graph.data import Dataset
    X = Dataset(root=base_path + "/dataset", name="cora").features
else:
    from utilty.utils import CPU_Unpickler, BAShapesDataset
    with open(base_path + "/dataset/BAShapes.pickle", "rb") as f:
        X = BAShapesDataset(CPU_Unpickler(f).load()).features
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
X = X.astype(np.float64)
informative = X.std(axis=0).sum() > 0
runs = []
for path in args.results:
    with open(path) as f:
        runs.append((os.path.splitext(os.path.basename(path))[0], [r for r in json.load(f) if r["success"]]))


def as_edits(r):
    return [tuple(map(int, e)) for e in r["added_edges"]], [tuple(map(int, e)) for e in r["removed_edges"]]


# ----------------------------------------------------------------- 1) HAO homophily
def homophily(nb, u):
    n_u = nb(u)
    if not n_u:
        return np.nan
    du = len(n_u)
    r = sum(X[j] / np.sqrt(len(nb(j)) * du) for j in n_u)
    den = np.linalg.norm(r) * np.linalg.norm(X[u])
    return float(r @ X[u] / den) if den > 0 else np.nan


def hao_scores(v, added, removed):
    new = edited(nb0, added, removed)
    nb1 = lambda i: new.get(i, nb0[i])
    affected = set(new)
    for i in list(new):
        affected |= nb0[i] | nb1(i)
    deltas = []
    for i in affected:
        h0, h1 = homophily(lambda j: nb0[j], i), homophily(nb1, i)
        if not (np.isnan(h0) or np.isnan(h1)):
            deltas.append(h1 - h0)
    h0v, h1v = homophily(lambda j: nb0[j], v), homophily(nb1, v)
    return h1v - h0v, float(np.sum(np.abs(deltas))), h1v


if informative:
    clean_h = np.array([homophily(lambda j: nb0[j], i) for i in range(N)])
    p5 = np.nanpercentile(clean_h, 5)
    print(f"\n================ 1) HAO node-centric homophily (clean: mean {np.nanmean(clean_h):.3f}, 5th pct {p5:.3f})")
    print(f"{'':44s}{'n':>5s}{'target dh':>11s}{'sum |dh|':>10s}{'below p5':>10s}")
    for name, results in runs:
        print(name)
        for label, make in [("explanations", as_edits), ("random edits (same size)", lambda r: random_edits(nb0, r, rng))]:
            s = np.array([hao_scores(int(r["target_node"]), *make(r)) for r in results])
            # a target left without neighbours has no homophily: counted as below p5
            below = np.mean(np.isnan(s[:, 2]) | (np.nan_to_num(s[:, 2], nan=-1.0) < p5))
            print(f"  {label:42s}{len(s):5d}{np.nanmean(s[:, 0]):11.3f}{s[:, 1].mean():10.3f}{below:10.2f}")
else:
    print("\n1) HAO homophily: skipped, node features carry no information on this dataset")

# ----------------------------------------------------------------- 2) GAE link plausibility
edges = np.array([(u, w) for u in range(N) for w in nb0[u] if u < w])
perm = rng.permutation(len(edges))
n_test = len(edges) // 10
test_pos, train_pos = edges[perm[:n_test]], edges[perm[n_test:]]
train_ei = torch.tensor(np.concatenate([train_pos, train_pos[:, ::-1]]).T.copy(), dtype=torch.long)
x = torch.tensor(X if informative else np.eye(N), dtype=torch.float)


class Encoder(torch.nn.Module):
    def __init__(self, d_in, d_hid=32, d_out=16):
        super().__init__()
        self.c1, self.c2 = GCNConv(d_in, d_hid), GCNConv(d_hid, d_out)

    def forward(self, x, ei):
        return self.c2(F.relu(self.c1(x, ei)), ei)


enc = Encoder(x.size(1))
opt = torch.optim.Adam(enc.parameters(), lr=0.01)
pos = torch.tensor(train_pos.T.copy(), dtype=torch.long)
for epoch in range(args.epochs):
    enc.train()
    opt.zero_grad()
    z = enc(x, train_ei)
    neg = negative_sampling(train_ei, num_nodes=N, num_neg_samples=pos.size(1))
    lp = (z[pos[0]] * z[pos[1]]).sum(1)
    ln = (z[neg[0]] * z[neg[1]]).sum(1)
    loss = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + \
        F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
    loss.backward()
    opt.step()
enc.eval()
with torch.no_grad():
    Z = enc(x, train_ei).numpy()


def p_link(u, w):
    return float(1 / (1 + np.exp(-Z[u] @ Z[w])))


def random_non_edges(k):
    out = []
    while len(out) < k:
        u, w = rng.integers(N, size=2)
        if u != w and w not in nb0[u]:
            out.append((int(u), int(w)))
    return out


p_test = np.array([p_link(u, w) for u, w in test_pos])
p_rand = np.array([p_link(u, w) for u, w in random_non_edges(len(test_pos))])
ranks = np.argsort(np.argsort(np.concatenate([p_test, p_rand])))
auc = (ranks[:len(p_test)].sum() - len(p_test) * (len(p_test) - 1) / 2) / (len(p_test) * len(p_rand))
print(f"\n================ 2) GAE link plausibility (higher = more plausible)")
print(f"GAE test AUC (held-out edges vs random non-edges): {auc:.3f}"
      f"{'' if informative else '   [one-hot node ids as features]'}")
print(f"reference: held-out real edges mean p = {p_test.mean():.3f}   random non-edges mean p = {p_rand.mean():.3f}")
print(f"{'':44s}{'n add':>6s}{'p(added)':>10s}{'n rem':>7s}{'1-p(removed)':>14s}")
for name, results in runs:
    print(name)
    for label, make in [("explanations", as_edits), ("random edits (same size)", lambda r: random_edits(nb0, r, rng))]:
        pa, pr = [], []
        for r in results:
            added, removed = make(r)
            pa += [p_link(u, w) for u, w in added]
            pr += [1 - p_link(u, w) for u, w in removed]
        fa = f"{np.mean(pa):10.3f}" if pa else f"{'-':>10s}"
        fr = f"{np.mean(pr):14.3f}" if pr else f"{'-':>14s}"
        print(f"  {label:42s}{len(pa):6d}{fa}{len(pr):7d}{fr}")
