"""The candidate nodes of the released code (its GOttack step), without the repeated global work.

For every target node the released code creates an ``OrbitAttack`` object and calls
``attack_cf``.  That routine takes ``top_t`` (20) greedy steps, and in every step it

* converts the whole graph and the whole feature matrix between sparse formats,
* renormalises the whole adjacency matrix and squares it,
* rebuilds a Python set of all edges and hands it to the compiled scoring routine,
* multiplies the feature matrix with the (frozen) weights again,
* scans the full edge list for every candidate edge inside the scoring routine.

The scores only need one row of the squared normalised adjacency: the target's.  The class
below keeps everything that does not depend on the target, updates the few numbers a step
changes, and scores the candidate edges with the same formulas, on the same number types and
in the same order of additions as the released routine.  ``batched/check_candidates.py``
compares the outcome with the released routine target by target.

Cases the short-cut does not cover (no similar node, or a step in which the released routine
would read past the end of one of its own tables) are handed to the released routine, so the
result is the released result in every case.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from numba import jit


@jit(nopython=True, cache=True)
def _with_self(indptr, nbr, x):
    """Sorted neighbours of ``x`` with ``x`` itself in its sorted place (a row of A + I)."""
    a, b = indptr[x], indptr[x + 1]
    out = np.empty(b - a + 1, np.int64)
    j = 0
    placed = False
    for p in range(a, b):
        k = nbr[p]
        if (not placed) and k > x:
            out[j] = x
            j += 1
            placed = True
        out[j] = k
        j += 1
    if not placed:
        out[j] = x
    return out


@jit(nopython=True, cache=True)
def _square_row(indptr, nbr, r, u, sums, nxt):
    """Row ``u`` of (D^-1/2 (A + I) D^-1/2) squared.

    Same additions, in the same order, as the sparse product the released code takes of the
    whole matrix, and the same order of the non-zero columns (SciPy lists them in reverse
    order of first appearance).  ``sums`` (zeros) and ``nxt`` (-1) are work arrays.
    """
    head = -2
    length = 0
    row_u = _with_self(indptr, nbr, u)
    for j in row_u:
        v = r[u] * r[j]
        row_j = _with_self(indptr, nbr, j)
        for k in row_j:
            sums[k] += v * (r[j] * r[k])
            if nxt[k] == -1:
                nxt[k] = head
                head = k
                length += 1
    cols = np.empty(length, np.int32)
    vals = np.empty(length, np.float64)
    m = 0
    for _ in range(length):
        if sums[head] != 0:
            cols[m] = head
            vals[m] = sums[head]
            m += 1
        tmp = head
        head = nxt[head]
        nxt[tmp] = -1
        sums[tmp] = 0.0
    return cols[:m], vals[:m]


@jit(nopython=True, cache=True)
def _new_rows(edge_ixs, indptr, node_nb_ixs, twohop_u, values_before, degs, potential_edges, u, max_deg):
    """Released ``compute_new_a_hat_uv`` with neighbour look-ups instead of scans of all edges.

    The arithmetic is copied line by line (same types, same order); only the way neighbours
    are found differs.  ``edge_ixs`` is the sorted edge list and ``indptr`` its row offsets.
    ``node_nb_ixs`` is the offset table of the released code (first edge of every node that has
    an edge).  It is the same as ``indptr`` until a node loses its last edge; after that the
    released code reads the neighbours of the wrong node from it, and so does this function.
    Returns ``ok = False`` when the released code would read past the end of that table.
    """
    N = degs.shape[0]
    n_table = len(node_nb_ixs)
    n_edges = len(edge_ixs)
    nbs_u = edge_ixs[indptr[u]:indptr[u + 1], 1]
    nbs_u_set = set(nbs_u)

    n_pot = len(potential_edges)
    cap = n_pot * (len(twohop_u) + len(nbs_u) + max_deg + 3)
    rows = np.empty(cap, np.int64)
    cols = np.empty(cap, np.int64)
    vals = np.empty(cap, np.float64)
    m = 0
    degs_new = degs.copy()

    for ix in range(n_pot):
        edge = potential_edges[ix]
        edge_set = set(edge)
        delta = -2 * (edge[1] in nbs_u_set) + 1  # edge[0] is the target: "is this edge present?"
        degs_new[edge] += delta

        nbs_edge0 = edge_ixs[indptr[edge[0]]:indptr[edge[0] + 1], 1]
        nbs_edge1 = edge_ixs[indptr[edge[1]]:indptr[edge[1] + 1], 1]

        affected_nodes = set(np.concatenate((twohop_u, nbs_edge0, nbs_edge1)))
        affected_nodes = affected_nodes.union(edge_set)
        a_um = edge[0] in nbs_u_set
        a_un = edge[1] in nbs_u_set

        # connected_after(u, edge[0], a_un, delta) and connected_after(u, edge[1], a_um, delta)
        if u == edge[0]:
            a_un_after = False if delta == -1 else True
        else:
            a_un_after = a_un
        if u == edge[1]:
            a_um_after = False if delta == -1 else True
        else:
            a_um_after = a_um

        for v in affected_nodes:
            a_uv_before = v in nbs_u_set
            a_uv_before_sl = a_uv_before or v == u

            if v in edge_set and u in edge_set and u != v:
                if delta == -1:
                    a_uv_after = False
                else:
                    a_uv_after = True
            else:
                a_uv_after = a_uv_before
            a_uv_after_sl = a_uv_after or v == u

            if v >= n_table or (v < N - 1 and v + 1 >= n_table):
                return rows[:0], cols[:0], vals[:0], False
            from_ix = node_nb_ixs[v]
            to_ix = node_nb_ixs[v + 1] if v < N - 1 else n_edges
            a_vm_before = False
            a_vn_before = False
            for p in range(from_ix, to_ix):
                w = edge_ixs[p, 1]
                if w == edge[0]:
                    a_vm_before = True
                if w == edge[1]:
                    a_vn_before = True
            if v == edge[0]:
                a_vn_after = False if delta == -1 else True
            else:
                a_vn_after = a_vn_before
            if v == edge[1]:
                a_vm_after = False if delta == -1 else True
            else:
                a_vm_after = a_vm_before

            mult_term = 1 / np.sqrt(degs_new[u] * degs_new[v])

            sum_term1 = np.sqrt(degs[u] * degs[v]) * values_before[v] - a_uv_before_sl / degs[u] - a_uv_before / \
                        degs[v]
            sum_term2 = a_uv_after / degs_new[v] + a_uv_after_sl / degs_new[u]
            sum_term3 = -((a_um and a_vm_before) / degs[edge[0]]) + (a_um_after and a_vm_after) / degs_new[edge[0]]
            sum_term4 = -((a_un and a_vn_before) / degs[edge[1]]) + (a_un_after and a_vn_after) / degs_new[edge[1]]
            new_val = mult_term * (sum_term1 + sum_term2 + sum_term3 + sum_term4)

            rows[m] = ix
            cols[m] = v
            vals[m] = new_val
            m += 1

        degs_new[edge[0]] = degs[edge[0]]
        degs_new[edge[1]] = degs[edge[1]]

    return rows[:m], cols[:m], vals[:m], True


@jit(nopython=True, cache=True)
def _offsets(edge_ixs, n):
    """Row offsets of the sorted edge list, and the offset table the released code builds."""
    indptr = np.zeros(n + 1, np.int64)
    for i in range(len(edge_ixs)):
        indptr[edge_ixs[i, 0] + 1] += 1
    filled = 0
    for i in range(n):
        if indptr[i + 1] > 0:
            filled += 1
        indptr[i + 1] += indptr[i]
    table = np.empty(filled, np.int64)  # np.unique(edges[:, 0], return_index=True)[1]
    j = 0
    for i in range(n):
        if indptr[i + 1] > indptr[i]:
            table[j] = indptr[i]
            j += 1
    return indptr, table


@jit(nopython=True, cache=True)
def _flip(edge_ixs, degs, n, u, v):
    """Insert the edge u-v if it is absent, remove it if it is present (both directions)."""
    n_edges = len(edge_ixs)
    k1, k2 = u * n + v, v * n + u
    if k2 < k1:
        k1, k2 = k2, k1
    present = False
    for p in range(n_edges):
        if edge_ixs[p, 0] * n + edge_ixs[p, 1] == k1:
            present = True
            break
    if present:
        out = np.empty((n_edges - 2, 2), edge_ixs.dtype)
        j = 0
        for p in range(n_edges):
            key = edge_ixs[p, 0] * n + edge_ixs[p, 1]
            if key != k1 and key != k2:
                out[j, 0] = edge_ixs[p, 0]
                out[j, 1] = edge_ixs[p, 1]
                j += 1
        degs[u] -= 1
        degs[v] -= 1
        return out
    out = np.empty((n_edges + 2, 2), edge_ixs.dtype)
    j = 0
    put1, put2 = False, False
    for p in range(n_edges):
        key = edge_ixs[p, 0] * n + edge_ixs[p, 1]
        if (not put1) and key > k1:
            out[j, 0] = k1 // n
            out[j, 1] = k1 % n
            j += 1
            put1 = True
        if (not put2) and key > k2:
            out[j, 0] = k2 // n
            out[j, 1] = k2 % n
            j += 1
            put2 = True
        out[j, 0] = edge_ixs[p, 0]
        out[j, 1] = edge_ixs[p, 1]
        j += 1
    if not put1:
        out[j, 0] = k1 // n
        out[j, 1] = k1 % n
        j += 1
    if not put2:
        out[j, 0] = k2 // n
        out[j, 1] = k2 % n
    degs[u] += 1
    degs[v] += 1
    return out


@jit(nopython=True, cache=True)
def _step(edge_ixs, degs, rtab, xw, potential, u, label, sums, nxt, dense_row, logits):
    """One greedy step: score every candidate edge and return the position of the best one.

    Returns (position or -1, twohop_u, rows, cols, vals); -1 means "leave it to the released code".
    """
    n = degs.shape[0]
    indptr, table = _offsets(edge_ixs, n)
    r = np.empty(n, np.float64)
    max_deg = 0
    for i in range(n):
        d = int(degs[i])
        r[i] = rtab[d]
        if d > max_deg:
            max_deg = d
    twohop_u, values = _square_row(indptr, edge_ixs[:, 1], r, u, sums, nxt)
    for i in range(len(twohop_u)):
        dense_row[twohop_u[i]] = values[i]
    rows, cols, vals, ok = _new_rows(edge_ixs, indptr, table, twohop_u, dense_row, degs, potential, u, max_deg)
    for i in range(len(twohop_u)):
        dense_row[twohop_u[i]] = 0.0
    if not ok:
        return -1, twohop_u, rows, cols, vals
    # struct_score(): the sparse-times-dense product, entry by entry in the stored order
    n_class = xw.shape[1]
    logits[:, :] = 0.0
    for k in range(len(vals)):
        for c in range(n_class):
            logits[rows[k], c] += vals[k] * xw[cols[k], c]
    best = 0
    best_score = 0.0
    for ix in range(len(potential)):
        wrong = -np.inf
        for c in range(n_class):
            val = logits[ix, c] - 1000.0 if c == label else logits[ix, c] - 0.0
            if val > wrong:
                wrong = val
        score = logits[ix, label] - wrong
        if ix == 0 or score < best_score:
            best = ix
            best_score = score
    return best, twohop_u, rows, cols, vals


@jit(nopython=True, cache=True)
def _greedy(edges0, degs0, rtab, xw, potential, u, label, top_t, sums, nxt, dense_row):
    """All greedy steps of one target.  Returns the chosen nodes and whether the short-cut applied."""
    n = degs0.shape[0]
    edge_ixs = edges0
    degs = degs0.copy()
    picks = np.empty(top_t, np.int32)
    logits = np.empty((len(potential), xw.shape[1]), np.float64)
    for step in range(top_t):
        best, _, _, _, _ = _step(edge_ixs, degs, rtab, xw, potential, u, label, sums, nxt, dense_row, logits)
        if best < 0:
            return picks, False
        v = potential[best, 1]
        picks[step] = v
        edge_ixs = _flip(edge_ixs, degs, n, u, v)
    return picks, True


def matching_nodes(dataset_name, df_orbit, top_t):
    """The orbit candidates of ``get_attack_nodes`` (same rule, same order)."""
    if dataset_name == "BA-SHAPES":
        top_orbits = df_orbit[["Orbit_type_I", "Orbit_type_II"]].astype(int)
        return df_orbit.index[top_orbits.isin([15, 18]).any(axis=1)].tolist()
    matching = df_orbit.index[df_orbit["two_Orbit_type"] == "1518"].tolist()
    if len(matching) < top_t:
        matching += df_orbit.index[df_orbit["two_Orbit_type"] == "1519"].tolist()
    return matching


class FastCandidates:
    """Drop-in replacement for the released ``get_attack_nodes(..., method="GOttack")``."""

    def __init__(self, data, surrogate, df_orbit, top_t, gcn_layer=2, fallback=None, dataset_name="cora"):
        adj, features = data.adj, data.features
        self.n = adj.shape[0]
        self.top_t = int(top_t)
        self.labels = data.labels
        self.fallback = fallback  # callable(target) -> list, the released routine
        self.n_fallback = 0

        # nodes of the orbit types the search runs over: the rule of get_attack_nodes() for this data set
        self.matching = matching_nodes(dataset_name, df_orbit, self.top_t)
        matching = self.matching
        self.x = torch.tensor(features.toarray(), dtype=torch.float32)
        self.x_matching = self.x[torch.tensor(matching, dtype=torch.long)]
        # cosine similarity as torch computes it: both vectors divided by their norm, then the dot product
        self.x_matching_unit = self.x_matching / torch.linalg.vector_norm(self.x_matching, 2, dim=1, keepdim=True).clamp_min(1e-8)

        # linearised two-layer model and the class scores of every node, as in attack_cf()
        if gcn_layer == 3:
            w = surrogate.gc1.weight @ surrogate.gc2.weight @ surrogate.gc3.weight
        else:
            w = surrogate.gc1.weight @ surrogate.gc2.weight
        self.xw = np.ascontiguousarray((features.tolil() @ w.detach().cpu().numpy()).astype(np.float64))

        lil = adj.tolil()
        self.edges0 = np.ascontiguousarray(np.array(lil.nonzero()).T)  # sorted by row, then column
        self.degs0 = lil.sum(0).A1 + 1
        mx = lil + sp.eye(self.n)
        r_inv = np.power(np.array(mx.sum(1)), -1 / 2).flatten()
        r_inv[np.isinf(r_inv)] = 0.0
        # D^-1/2 depends on the degree only: one table for every degree a step can produce
        top = int(self.degs0.max()) + self.top_t + 2
        self.rtab = np.power(np.arange(top + 1, dtype=np.float64).reshape(-1, 1), -1 / 2).flatten()
        self.rtab[np.isinf(self.rtab)] = 0.0
        key = self.edges0[:, 0].astype(np.int64) * self.n + self.edges0[:, 1]
        self.exact = bool(
            np.array_equal(self.rtab[self.degs0.astype(np.int64)], r_inv)  # same D^-1/2, bit for bit
            and (adj.data == 1).all() and (adj != adj.T).nnz == 0 and adj.diagonal().sum() == 0  # plain undirected graph
            and (np.diff(key) > 0).all()  # edge list sorted
            and len(np.unique(self.edges0[:, 0])) == self.n)  # no isolated node to start with
        self.sums = np.zeros(self.n, np.float64)
        self.nxt = np.full(self.n, -1, np.int64)
        self.dense_row = np.zeros(self.n, np.float64)

    # -- the released feature-similarity filter, for all matching nodes at once -----------------
    def similarities(self, target):
        x1 = self.x[target].unsqueeze(0)
        x1_unit = x1 / torch.linalg.vector_norm(x1, 2, dim=1, keepdim=True).clamp_min(1e-8)
        return (x1_unit * self.x_matching_unit).sum(1)

    def similar_nodes(self, target):
        sims = self.similarities(target).tolist()
        keep = [(i, s) for i, s in zip(self.matching, sims) if i != target and s > 0.1]
        keep.sort(key=lambda t: t[1], reverse=True)
        return [node for node, _ in keep]

    def __call__(self, target, trace=None):
        target = int(target)
        high_sim = self.similar_nodes(target)
        if not self.exact or not high_sim:
            return self._released(target)
        potential = np.array([[target, value] for value in high_sim]).astype("int32")
        label = int(self.labels[target])
        if trace is None:
            chosen, ok = _greedy(self.edges0, self.degs0, self.rtab, self.xw, potential, target, label, self.top_t,
                                 self.sums, self.nxt, self.dense_row)
        else:  # the same steps one by one, keeping what each step computed (used by the checks)
            edges, degs = self.edges0, self.degs0.copy()
            chosen, ok = np.empty(self.top_t, np.int32), True
            logits = np.empty((len(potential), self.xw.shape[1]), np.float64)
            for step in range(self.top_t):
                row_before = np.zeros(self.n)
                best, twohop_u, rows, cols, vals = _step(edges, degs, self.rtab, self.xw, potential, target, label,
                                                         self.sums, self.nxt, self.dense_row, logits)
                if best < 0:
                    ok = False
                    break
                indptr, _ = _offsets(edges, self.n)
                cols_u, vals_u = _square_row(indptr, edges[:, 1], self.rtab[degs.astype(np.int64)], target, self.sums, self.nxt)
                row_before[cols_u] = vals_u
                trace.append(dict(twohop_u=twohop_u.copy(), values_before=row_before, degs=degs.copy(),
                                  rows=rows.copy(), cols=cols.copy(), vals=vals.copy()))
                chosen[step] = potential[best, 1]
                edges = _flip(edges, degs, self.n, target, int(potential[best, 1]))
        if not ok:
            return self._released(target)
        return list(set([node for node in chosen]))  # np.int32 items in the order chosen, as in the released code

    def _released(self, target):
        if self.fallback is None:
            raise RuntimeError(f"target {target}: outside the short-cut and no released routine was given")
        self.n_fallback += 1
        return self.fallback(target)
