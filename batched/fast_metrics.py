"""The numbers of ``analysis/paper_metrics.py`` without dense N x N matrices.

``analysis/paper_metrics.py`` applies the edits of every explanation to the dense adjacency matrix, runs the
GCN on the full graph and calls the paper's plausibility functions, which multiply two N x N matrices twice
per explanation.  On Cora this takes about a second per explanation.  The same numbers follow from the
neighbourhood of the target:

* the output of a 2-layer GCN at the target needs the rows of the target and of its neighbours only;
* ``compute_deg_diff`` uses the total of the adjacency matrix, which changes by two per added or removed edge;
* ``clustering_coefficient`` as coded depends on the degree of a node only (the diagonal of A^2 of a symmetric
  0/1 matrix is the degree), so ``compute_motif_viol`` needs the nodes whose degree changes.

    python batched/fast_metrics.py --data cora --results a.json b.json            # table as in paper_metrics.py
    python batched/fast_metrics.py --data cora --results a.json b.json --check    # also run paper_metrics.py and compare

The check compares every printed value (same number of decimals) with the output of the group's script.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# label in the table of paper_metrics.py -> (key, format)
ROWS = [("successes (recorded)", "successes", "{:d}"), ("Misclassification (full graph)", "misclassification", "{:.3f}"),
        ("of which recorded as failed", "flips_from_failed", "{:d}"), ("recorded successes, no flip (full)", "invalid", "{:d}"),
        ("of which contain additions", "invalid_add", "{:d}"), ("Fidelity", "fidelity", "{:.4f}"),
        ("Explanation size E", "size", "{:.2f}"), ("E+ (added)", "e_plus", "{:.2f}"), ("E- (removed)", "e_minus", "{:.2f}"),
        ("Plausibility (paper code)", "plausibility", "{:.3f}")]


class Graph:
    """Data set and trained GCN, loaded as in ``analysis/paper_metrics.py``."""

    def __init__(self, data_name):
        os.environ["ATEX_DATA"] = data_name
        sys.path.insert(0, str(REPO))
        import scipy.sparse as sp
        import torch
        from deeprobust.graph.data import Dataset
        from config.config import (TEST_MODEL, DEVICE, HIDDEN_CHANNELS, DROPOUT, LEARNING_RATE, WEIGHT_DECAY, WITH_BIAS,
                                   GCN_LAYER, TAU_C, α2, α3, k)
        from model.GCN import load_GCN_model
        from utilty.utils import CPU_Unpickler, BAShapesDataset

        assert TEST_MODEL == "GCN" and GCN_LAYER == 2, "closed form for the 2-layer GCN"
        dataset_path = str(REPO / "dataset")
        if data_name == "cora":
            data = Dataset(root=dataset_path, name="cora")
        else:
            with open(dataset_path + "/BAShapes.pickle", "rb") as f:
                data = BAShapesDataset(CPU_Unpickler(f).load())
        model = load_GCN_model(str(REPO / "model_save" / TEST_MODEL / data_name / f"{GCN_LAYER}-layer" / "gcn_model.pth"),
                               data.features, data.labels, HIDDEN_CHANNELS, DROPOUT, DEVICE, LEARNING_RATE, WEIGHT_DECAY,
                               WITH_BIAS, GCN_LAYER)
        adj = sp.csr_matrix(data.adj).astype(np.float64)
        assert abs(adj - adj.T).sum() == 0 and adj.diagonal().sum() == 0 and set(np.unique(adj.data)) <= {1.0}, \
            "the closed form needs a symmetric 0/1 adjacency without self-loops"
        self.neighbours = [set(adj.indices[adj.indptr[i]:adj.indptr[i + 1]].tolist()) for i in range(adj.shape[0])]
        self.degree = np.array([len(n) for n in self.neighbours], dtype=np.int64)
        self.total = float(self.degree.sum())  # sum of the adjacency matrix
        with torch.no_grad():
            self.xw1 = (torch.tensor(data.features.toarray()) @ model.gc1.weight).double().numpy()
        self.b1 = model.gc1.bias.detach().double().numpy()
        self.w2 = model.gc2.weight.detach().double().numpy()
        self.b2 = model.gc2.bias.detach().double().numpy()
        self.tau, self.a2, self.a3, self.k = float(TAU_C), float(α2), float(α3), float(k)
        self._original = {}

    def output(self, v, neighbours, degree):
        """Log-probabilities of the 2-layer GCN at node ``v`` for the given neighbour function and degrees."""
        z = np.zeros(self.w2.shape[1])
        dv = degree(v) + 1.0
        for u in [v] + sorted(neighbours(v)):
            du = degree(u) + 1.0
            idx = np.fromiter(sorted(neighbours(u) | {u}), dtype=np.int64)
            coef = 1.0 / np.sqrt(du * (np.array([degree(int(w)) for w in idx], dtype=np.float64) + 1.0))
            hidden = np.maximum(coef @ self.xw1[idx] + self.b1, 0.0)
            z += hidden @ self.w2 / np.sqrt(dv * du)
        z += self.b2
        return z - (z.max() + np.log(np.exp(z - z.max()).sum()))

    def original(self, v):
        if v not in self._original:
            self._original[v] = self.output(v, lambda i: self.neighbours[i], lambda i: int(self.degree[i]))
        return self._original[v]

    @staticmethod
    def clustering(d, eps=1e-8):
        """``clustering_coefficient`` of utilty/utils.py for a node of degree ``d``."""
        return (d / 2.0) / (d * (d - 1) / 2.0 + eps) if d > 1 else 0.0

    def explanation(self, record):
        """(new log-probabilities at the target, plausibility score as in the paper's code) for one record."""
        changed = {}

        def own(i):
            if i not in changed:
                changed[i] = set(self.neighbours[i])
            return changed[i]

        for u, w in record["added_edges"]:
            own(int(u)).add(int(w))
            own(int(w)).add(int(u))
        for u, w in record["removed_edges"]:
            own(int(u)).discard(int(w))
            own(int(w)).discard(int(u))
        neighbours = lambda i: changed.get(i, self.neighbours[i])  # noqa: E731
        degree = lambda i: len(changed[i]) if i in changed else int(self.degree[i])  # noqa: E731
        out = self.output(int(record["target_node"]), neighbours, degree)
        delta = sum(len(changed[i]) - int(self.degree[i]) for i in changed)
        deg_diff = abs(delta) / (1.0 + self.total)
        motif = sum(max(abs(self.clustering(len(changed[i])) - self.clustering(int(self.degree[i]))) - self.tau, 0.0) for i in changed)
        loss = self.a2 * deg_diff + self.a3 * motif
        return out, 2.0 * (1.0 - 1.0 / (1.0 + np.exp(-self.k * loss)))


def evaluate(graph, path):
    """The metrics of one result file, with the keys of ``analysis/paper_metrics.py``."""
    results = json.loads(Path(path).read_text(encoding="utf-8"))
    flips = from_failed = invalid = invalid_add = 0
    fidelity, sizes, adds, dels, plaus = 0.0, [], [], [], []
    for r in results:
        v = int(r["target_node"])
        before = graph.original(v)
        c = int(before.argmax())
        after, score = graph.explanation(r)
        flipped = int(after.argmax()) != c
        flips += flipped
        from_failed += flipped and not r["success"]
        if r["success"] and not flipped:
            invalid += 1
            invalid_add += len(r["added_edges"]) > 0
        fidelity += float(np.exp(before[c]) - np.exp(after[c]))
        if r["success"]:
            sizes.append(r["explanation_size"])
            adds.append(len(r["added_edges"]))
            dels.append(len(r["removed_edges"]))
            plaus.append(score)
    n = len(results)
    mean = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
    return dict(name=Path(path).stem, n=n, successes=int(sum(bool(r["success"]) for r in results)), misclassification=flips / n,
                flips_from_failed=int(from_failed), invalid=int(invalid), invalid_add=int(invalid_add), fidelity=fidelity / n,
                size=mean(sizes), e_plus=mean(adds), e_minus=mean(dels), plausibility=mean(plaus))


def printed(row):
    """label -> value formatted as ``analysis/paper_metrics.py`` prints it."""
    return {label: fmt.format(row[key]) for label, key, fmt in ROWS}


def group_table(text, columns):
    """label -> list of printed values, from the output of ``analysis/paper_metrics.py``."""
    table = {}
    for line in text.splitlines():
        for label, _, _ in ROWS:
            if line.strip().startswith(label):
                table[label] = line.strip()[len(label):].split()[:columns]
    return table


def compare(rows, text):
    """Printed values that differ between this module and the output of the group's script: (file, label, ours, theirs)."""
    table = group_table(text, len(rows))
    return [(row["name"], label, ours, table[label][i]) for i, row in enumerate(rows)
            for label, ours in printed(row).items() if table[label][i] != ours]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, choices=["cora", "BA-SHAPES"])
    ap.add_argument("--results", required=True, nargs="+")
    ap.add_argument("--check", action="store_true", help="also run analysis/paper_metrics.py and compare the printed values")
    ap.add_argument("--json", help="write the metrics of every result file to this file")
    args = ap.parse_args()
    t0 = time.time()
    graph = Graph(args.data)
    rows = [evaluate(graph, p) for p in args.results]
    seconds = time.time() - t0
    fmt = "{:36s}" + "{:>16s}" * len(rows)
    print(fmt.format(f"full graph, {args.data}", *[r["name"][-15:] for r in rows]))
    for label, _, _ in ROWS:
        print(fmt.format(label, *[printed(r)[label] for r in rows]))
    print(f"{sum(r['n'] for r in rows)} explanations in {seconds:.1f} s")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(seconds=round(seconds, 2), rows=rows), indent=1) + "\n", encoding="utf-8")
    if args.check:
        t0 = time.time()
        done = subprocess.run([sys.executable, str(REPO / "analysis" / "paper_metrics.py"), "--data", args.data, "--results"]
                              + list(args.results), cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if done.returncode != 0:
            sys.exit(done.stderr[-2000:])
        different = compare(rows, done.stdout)
        print(f"analysis/paper_metrics.py: {time.time() - t0:.1f} s; printed values that differ: {len(different)} of {len(rows) * len(ROWS)}")
        for item in different:
            print("  ", *item)
        sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
