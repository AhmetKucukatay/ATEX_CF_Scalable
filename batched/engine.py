"""Batched explainer: many target nodes per optimisation step (two-layer GCN, SGD).

It computes what ``ACExplainer.explain`` computes, for a whole batch of targets at once, and returns
the same explanations.  The released loop handles one target at a time and spends most of its time on
work the method does not need:

* the normalised adjacency is built with two dense n x n matrix products per forward pass
  (the degree matrix is stored as a full matrix);
* the clustering coefficient needs ``diag(A @ A)`` and gets it from a full product;
* the first layer recomputes ``X @ W1`` at every step although ``W1`` is frozen.

Here the same quantities are obtained with O(n^2) operations (``_Batch``) or on the part of the
sub-graph that an edit can reach (``_LocalBatch``), and several targets are optimised together.
The targets are padded to a common size and stacked; the loss of each target depends only on its
own mask, so one backward pass gives every target the gradient it would get alone.  Gradient
clipping, momentum, the learning-rate schedule, early stopping and pruning are applied per target,
exactly as in the released loop.

Everything a target needs (sub-graph, mask layout, initial mask values, hyper-parameters) is read
from an ``ACExplainer`` object that the repository's own code has built (``Setup``), so the starting
point is identical for the original ATEX-CF candidates and for every ``ATEX_CAND`` mode that only
changes the candidates and the sub-graph (staged, attack_exact, local_only, joint).
"""
from __future__ import annotations

import copy
import os
import time

CUDA_PORT_VERSION = 1

import torch

EPS = 1e-8  # same constant as the authors' clustering_coefficient()


class Setup:
    """One target node, taken from an ``ACExplainer`` built by the authors' code."""

    def __init__(self, explainer):
        cf = explainer.cf_model
        layer = cf.perturb_layer
        self.target = int(explainer.target_node)
        self.node_idx = int(explainer.node_idx)
        self.y_orig = int(explainer.y_pred_orig)
        self.ext = explainer.extended_sub_adj.detach().float()
        self.n = self.ext.shape[0]
        self.feat = explainer.sub_feat
        self.h0 = torch.mm(self.feat, explainer.model.gc1.weight.detach())  # X @ W1, frozen
        self.node_dict = explainer.node_num_l_hop[2]
        added, deleted = layer.plan_added_node_idx, layer.plan_deleted_node_idx
        self.add = torch.tensor([[d[0], d[1][0], d[1][1]] for d in added], dtype=torch.long).reshape(-1, 3)
        self.dele = torch.tensor([[d[0], d[1][0], d[1][1]] for d in deleted], dtype=torch.long).reshape(-1, 3)
        self.m0 = layer.M.detach().clone()
        self.cost = torch.ones(self.m0.numel())
        for d in added + deleted:
            self.cost[d[0]] = 1.0 if d[2] else float(layer.C)
        self.hp = dict(
            top_k=int(layer.top_k), C=float(layer.C), tau_plus=float(layer.tau_plus), tau_minus=float(layer.tau_minus),
            l_pred=float(cf.lambda_pred), l_dist=float(cf.lambda_dist), l_plau=float(cf.lambda_plau),
            a2=float(cf.α2), a3=float(cf.α3), tau_c=float(cf.tau_c),
            epochs=int(explainer.epoch), lr=float(explainer.lr), momentum=float(explainer.n_momentum))
        if cf.α1 or cf.α4 or explainer.optimizer_type != "SGD" or explainer.gcn_layer != 2:
            raise NotImplementedError("batched engine: two-layer GCN, SGD, alpha1 = alpha4 = 0 only")
        if getattr(cf, "link_w", None) is not None and getattr(cf, "lambda_link", 0.0) > 0:
            raise NotImplementedError("batched engine: the link-plausibility loss (ATEX_CAND=local) is not implemented")


class _Batch:
    """Padded tensors and the shared computations for a list of targets."""

    def __init__(self, setups, weights):
        self.s = setups
        self.b1, self.w2, self.b2 = weights
        self.hp = setups[0].hp
        B, n, m = len(setups), max(s.n for s in setups), max(s.m0.numel() for s in setups)
        self.B, self.n, self.m = B, n, m
        self.ext = torch.zeros(B, n, n)
        self.h0 = torch.zeros(B, n, setups[0].h0.shape[1])
        self.m0 = torch.zeros(B, m)
        self.mvalid = torch.zeros(B, m, dtype=torch.bool)
        self.cost = torch.ones(B, m)
        add, dele = [], []
        for b, s in enumerate(setups):
            self.ext[b, : s.n, : s.n] = s.ext
            self.h0[b, : s.n] = s.h0
            k = s.m0.numel()
            self.m0[b, :k] = s.m0
            self.mvalid[b, :k] = True
            self.cost[b, :k] = s.cost
            add.append(torch.cat([torch.full((len(s.add), 1), b), s.add], 1))
            dele.append(torch.cat([torch.full((len(s.dele), 1), b), s.dele], 1))
        self.add, self.dele = torch.cat(add), torch.cat(dele)  # columns: batch, mask index, row, col
        self.eye = torch.eye(n)
        self.ar = torch.arange(B)
        self.t = torch.tensor([s.node_idx for s in setups])
        self.y0 = torch.tensor([s.y_orig for s in setups])
        self.ext_sum = self.ext.sum((1, 2))
        self.base_sum = self.ext_sum
        self.cc_ext = self.clustering(self.ext)
        self.unit_cost = bool((self.cost == 1).all())

    # --- pieces of the released computation, in batched O(n^2) form -------------------------
    def full_mask(self, values):
        """Symmetric n x n matrix of mask values; deletions are written last, as in the released loop."""
        full = torch.zeros(self.B, self.n, self.n, dtype=values.dtype, device=values.device)
        for plan in (self.add, self.dele):
            if len(plan):
                b, i, r, c = plan.unbind(1)
                v = values[b, i]
                full = full.index_put((b, r, c), v).index_put((b, c, r), v)
        return full

    def perturbed(self, full):
        """Straight-through adjacency: discrete in value, gradient of tanh."""
        cont = torch.tanh(full)
        with torch.no_grad():
            disc = torch.where(cont > 0.5, torch.ones_like(cont), torch.where(cont < -0.5, torch.zeros_like(cont), self.ext))
        return disc + (cont - cont.detach()), disc

    def log_probs(self, adjacency):
        """Log-probabilities of every target under ``adjacency`` (self-loops and normalisation added here)."""
        a = adjacency + self.eye
        dis = a.sum(1).detach().pow(-0.5)
        dis[torch.isinf(dis)] = 0
        norm = (dis.unsqueeze(2) * a) * dis.unsqueeze(1)
        hidden = torch.relu(torch.bmm(norm, self.h0) + self.b1)
        logits = torch.bmm(norm, hidden @ self.w2) + self.b2
        return torch.log_softmax(logits[self.ar, self.t], dim=1)

    @staticmethod
    def clustering(a):
        deg = a.sum(2)
        tri = (a * a.transpose(1, 2)).sum(2) / 2.0  # diag(A @ A) / 2 without the product
        cc = tri / (deg * (deg - 1) / 2.0 + EPS)
        return torch.where(deg > 1, cc, torch.zeros_like(cc))

    def select(self, m_e):
        """The entries kept by the budget: largest |tanh(M)| first, as in _apply_discretization().

        The released code sorts the scores of one target with ``torch.sort`` and keeps the first entries
        that fit the budget.  With unit costs that is the set of the k largest scores, which ``topk`` gives
        for the whole batch at once, unless the k-th and the (k+1)-th score are equal.  Then the order of
        ``torch.sort`` decides which of the tied entries is kept, and the same call on the same values is
        made here.  Ties are not rare: all addition entries of a target start from one value, and on
        BA-SHAPES that value is already above the threshold.
        """
        scores = m_e.abs().masked_fill(~self.mvalid, -1.0)
        sel = torch.zeros_like(self.mvalid)
        k = self.hp["top_k"]
        if self.unit_cost:
            if self.m <= k:
                return self.mvalid.clone()
            vals, idx = scores.topk(k + 1, dim=1)
            sel.scatter_(1, idx[:, :k], True)
            tied = (vals[:, k - 1] == vals[:, k]) & (vals[:, k] >= 0)
            if tied.any():
                count = self.mvalid.sum(1)
                for b in tied.nonzero().flatten().tolist():
                    # Match the reference CPU sort for ties at the budget boundary.
                    row = scores[b, : int(count[b])]
                    order = torch.sort(row.cpu(), descending=True).indices[:k].to(row.device)
                    sel[b] = False
                    sel[b, order] = True
            return sel & self.mvalid
        count = self.mvalid.sum(1)
        for b in range(self.B):  # general costs: the released greedy rule, one target at a time
            budget = 0.0
            for idx in torch.sort(scores[b, : int(count[b])], descending=True).indices.tolist():
                cost = float(self.cost[b, idx])
                if budget + cost > k:
                    continue
                sel[b, idx] = True
                budget += cost
                if budget == k:
                    break
        return sel

    def discrete(self, m):
        """Budget-respecting edit matrix (+1 add, -1 delete) and the adjacency it gives."""
        m_e = torch.tanh(m)
        kept = self.full_mask(m_e * self.select(m_e))
        delta = (kept > self.hp["tau_plus"]).long() - (kept < self.hp["tau_minus"]).long()
        return delta, self.apply(delta)

    def apply(self, delta):
        return torch.where(delta == 1, torch.ones_like(self.ext), torch.where(delta == -1, torch.zeros_like(self.ext), self.ext))

    # --- a smaller batch with some of the targets ---------------------------------------------
    def _subset_common(self, new, keep):
        new.s = [self.s[i] for i in keep.tolist()]
        new.b1, new.w2, new.b2, new.hp = self.b1, self.w2, self.b2, self.hp
        new.B = len(keep)
        new.m = max(s.m0.numel() for s in new.s)
        new.m0 = self.m0[keep][:, : new.m]
        new.mvalid = self.mvalid[keep][:, : new.m]
        new.cost = self.cost[keep][:, : new.m]
        place = torch.full((self.B,), -1, dtype=torch.long, device=self.m0.device)
        place[keep] = torch.arange(new.B, device=self.m0.device)
        for name in ("add", "dele"):
            plan = getattr(self, name)
            if len(plan):
                plan = plan[place[plan[:, 0]] >= 0].clone()
                plan[:, 0] = place[plan[:, 0]]
            setattr(new, name, plan)
        new.ar = torch.arange(new.B, device=self.m0.device)
        new.t = self.t[keep]
        new.y0 = self.y0[keep]
        new.ext_sum = self.ext_sum[keep]
        new.base_sum = self.base_sum[keep]
        new.unit_cost = bool((new.cost == 1).all())

    def subset(self, keep):
        """The targets ``keep`` (positions in this batch), padded only to the largest of them."""
        new = object.__new__(type(self))
        self._subset_common(new, keep)
        new.n = max(s.n for s in new.s)
        new.ext = self.ext[keep][:, : new.n, : new.n].contiguous()
        new.h0 = self.h0[keep][:, : new.n].contiguous()
        new.eye = torch.eye(new.n, device=self.m0.device)
        new.cc_ext = self.cc_ext[keep][:, : new.n].contiguous()
        return new


def explain_batch(setups, weights, pruning=True, local=False, clock=None, shrink=False):
    """Explain all ``setups`` together.  Returns one result dict per target, in the released format.

    ``local=False`` works on the whole extended sub-graph of every target (n x n);
    ``local=True`` works on the rows that can change and the columns they touch (see _LocalBatch).
    ``shrink=True`` takes finished targets out of the running batch (see _optimise).
    ``clock``: optional dict; the wall-clock and CPU seconds of the two stages are added to its entries,
    and one line of statistics per batch is appended to ``clock["batches"]``.
    """
    t0, c0 = time.perf_counter(), time.process_time()
    bt = _LocalBatch(setups, weights) if local else _Batch(setups, weights)
    device = os.environ.get("ATEX_BATCH_DEVICE", "cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if not bt.unit_cost:
            raise NotImplementedError("CUDA benchmark supports C=1 only")
        # Keep CPU metadata and the original batch for final pruning.
        gpu = copy.copy(bt)
        for key, value in vars(bt).items():
            if torch.is_tensor(value):
                setattr(gpu, key, value.to(device))
        _, tracked = _optimise(gpu, shrink=shrink)
        tracked = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in tracked.items()}
        torch.cuda.synchronize()
        del gpu
    elif device == "cpu":
        bt, tracked = _optimise(bt, shrink=shrink)
    else:
        raise ValueError("ATEX_BATCH_DEVICE must be cpu or cuda")
    t1, c1 = time.perf_counter(), time.process_time()
    results = (_finish_local if local else _finish_dense)(setups, weights, pruning, bt, tracked)
    if clock is not None:
        for key, value in (("optimise", t1 - t0), ("finish", time.perf_counter() - t1),
                           ("optimise_cpu", c1 - c0), ("finish_cpu", time.process_time() - c1)):
            clock[key] = clock.get(key, 0.0) + value
        rows, cols = (bt.r, bt.c) if local else (bt.n, bt.n)
        clock.setdefault("batches", []).append(dict(
            targets=bt.B, rows=rows, cols=cols, mask=bt.m, steps=int(tracked["steps"].max()),
            target_steps=int(tracked["steps"].sum()), computed_steps=tracked["computed_steps"],
            shrinks=tracked["shrinks"], optimise_s=round(t1 - t0, 4), finish_s=round(time.perf_counter() - t1, 4)))
    return results


SHRINK_AT = 0.75  # rebuild the working batch when at most this share of its targets is still running


def _optimise(bt, shrink=False):
    """The released optimisation loop for a whole batch; returns the batch and what was tracked.

    A target stops as in the released loop: 21 steps after the last improvement of a flipped prediction,
    or after ``epochs`` steps.  With ``shrink`` the finished targets are taken out of the working batch
    (and the padding is cut back to the largest target that is left) as soon as at most SHRINK_AT of the
    targets are still running, so that the many steps of targets without a counterfactual are not paid
    for the whole batch.  What is tracked per target stays in tensors over the full batch.
    """
    hp, B = bt.hp, bt.B
    inf = torch.full((B,), float("inf"), device=bt.m0.device)
    best_loss, best_loss1 = inf.clone(), inf.clone()
    m_best, m_best1, m_last = bt.m0.clone(), bt.m0.clone(), bt.m0.clone()
    plau_best, plau_best1 = torch.zeros(B, device=bt.m0.device), torch.zeros(B, device=bt.m0.device)
    pred_best, pred_best1 = bt.y0.clone(), bt.y0.clone()
    has_best, has_best1 = torch.zeros(B, dtype=torch.bool, device=bt.m0.device), torch.zeros(B, dtype=torch.bool, device=bt.m0.device)
    no_improve = torch.zeros(B, dtype=torch.long, device=bt.m0.device)
    steps = torch.zeros(B, dtype=torch.long, device=bt.m0.device)

    cur = bt                      # working batch
    rows = torch.arange(B, device=bt.m0.device)        # row of the working batch -> row of the full batch
    m = bt.m0.clone().requires_grad_(True)
    active = torch.ones(B, dtype=torch.bool, device=bt.m0.device)
    buf, computed_steps, shrinks = None, 0, 0

    for epoch in range(hp["epochs"]):
        n_active = int(active.sum())
        if n_active == 0:
            break
        if shrink and n_active < cur.B and n_active <= SHRINK_AT * cur.B:
            keep = active.nonzero().flatten()
            cur, rows = cur.subset(keep), rows[keep]
            m = m.detach()[keep][:, : cur.m].clone().requires_grad_(True)
            buf = buf[keep][:, : cur.m].clone() if buf is not None else None
            active = torch.ones(len(keep), dtype=torch.bool, device=bt.m0.device)
            shrinks += 1
        computed_steps += cur.B
        soft, disc = cur.perturbed(cur.full_mask(m))
        out = cur.log_probs(soft)
        with torch.no_grad():
            _, adj_actual = cur.discrete(m)
            y_actual = cur.log_probs(adj_actual).argmax(1)
            same = y_actual == cur.y0
            diff = disc - cur.ext
            dist = hp["C"] * (diff == 1).sum((1, 2)) / 2 + (diff == -1).sum((1, 2)) / 2
        pred = out[cur.ar, cur.y0] * same.float()
        deg_diff = (soft.sum((1, 2)) - cur.base_sum).abs() / (1 + cur.ext_sum)
        motif = torch.clamp((cur.clustering(soft) - cur.cc_ext).abs() - hp["tau_c"], min=0.0).sum(1)
        plau = hp["a2"] * deg_diff + hp["a3"] * motif
        total = hp["l_pred"] * pred + hp["l_dist"] * dist + hp["l_plau"] * plau
        (total * active.float()).sum().backward()
        with torch.no_grad():
            g = m.grad
            g = g * (2.0 / (g.norm(dim=1) + 1e-6)).clamp(max=1.0).unsqueeze(1)  # clip_grad_norm_(., 2.0) per target
            buf = g.clone() if buf is None else hp["momentum"] * buf + g
            step = g + hp["momentum"] * buf if hp["momentum"] else g  # Nesterov
            lr = hp["lr"] * 0.5 ** (epoch // 100)  # StepLR(step_size=100, gamma=0.5)
            used, tl, pl = m.detach().clone(), total.detach(), plau.detach()
            m[active] -= lr * step[active]
            m.grad.zero_()
            flip = ~same
            better = active & flip & (tl < best_loss[rows])
            waited = no_improve[rows]
            waited[active & flip & ~better] += 1
            waited[better] = 0
            no_improve[rows] = waited
            rb = rows[better]
            best_loss[rb], plau_best[rb], pred_best[rb] = tl[better], pl[better], y_actual[better]
            m_best[rb, : cur.m] = used[better]
            has_best[rb] = True
            better1 = active & same & (tl < best_loss1[rows])
            rb1 = rows[better1]
            best_loss1[rb1], plau_best1[rb1], pred_best1[rb1] = tl[better1], pl[better1], y_actual[better1]
            m_best1[rb1, : cur.m] = used[better1]
            has_best1[rb1] = True
            ra = rows[active]
            m_last[ra, : cur.m] = used[active]
            steps[ra] += 1
            active &= ~(waited > 20)
    return bt, dict(m_best=m_best, m_best1=m_best1, m_last=m_last, plau_best=plau_best, plau_best1=plau_best1,
                    pred_best=pred_best, pred_best1=pred_best1, has_best=has_best, has_best1=has_best1, steps=steps,
                    computed_steps=computed_steps, shrinks=shrinks)


def _finish_dense(setups, weights, pruning, bt, tr):
    m_best, m_best1, m_last = tr["m_best"], tr["m_best1"], tr["m_last"]
    plau_best, plau_best1, pred_best, pred_best1 = tr["plau_best"], tr["plau_best1"], tr["pred_best"], tr["pred_best1"]
    has_best, has_best1, steps = tr["has_best"], tr["has_best1"], tr["steps"]
    with torch.no_grad():
        delta_best, _ = bt.discrete(m_best)
        _, disc_best = bt.perturbed(bt.full_mask(m_best))
        delta_best1, _ = bt.discrete(m_best1)
        _, disc_best1 = bt.perturbed(bt.full_mask(m_best1))
        full_last = bt.full_mask(m_last)
        results = []
        for b, s in enumerate(setups):
            n = s.n
            one = _Batch([s], weights) if pruning and has_best[b] else None
            if has_best[b]:
                delta = delta_best[b, :n, :n]
                if pruning:
                    delta = _prune(one, delta, full_last[b, :n, :n])
                    cf_adj = one.apply(delta.unsqueeze(0))[0]
                    new_pred = one.log_probs(cf_adj.unsqueeze(0)).argmax(1)[0]
                else:
                    cf_adj, new_pred = disc_best[b, :n, :n], pred_best[b]
                results.append(dict(success=True, delta_A=delta, cf_adj=cf_adj, original_pred=torch.tensor(s.y_orig),
                                    new_pred=new_pred, plau_loss=plau_best[b], steps=int(steps[b])))
            else:
                if not has_best1[b]:
                    raise RuntimeError(f"target {s.target}: no finite loss was seen")
                results.append(dict(success=False, delta_A=delta_best1[b, :n, :n], cf_adj=disc_best1[b, :n, :n],
                                    original_pred=torch.tensor(s.y_orig), new_pred=pred_best1[b],
                                    plau_loss=plau_best1[b], steps=int(steps[b])))
    return results


def _prune(one, delta, full_last):
    """Minimality pruning of one target, in the released order (additions first, then by |mask|)."""
    current = delta.clone()
    edges = torch.nonzero(current != 0)
    if edges.size(0) == 0:
        return current
    values = full_last[edges[:, 0], edges[:, 1]]
    key = torch.where(values > 0, 1000 + values.abs(), values.abs())
    for idx in torch.argsort(key, descending=True):
        i, j = edges[idx]
        trial = current.clone()
        trial[i, j] = 0
        trial[j, i] = 0
        y = one.log_probs(one.apply(trial.unsqueeze(0))).argmax(1)[0]
        if int(y) != one.s[0].y_orig:
            current = trial
    return current


def model_weights(gnn_model):
    """(b1, W2, b2) of the two-layer GCN; W1 is folded into each target's ``h0``."""
    return (gnn_model.gc1.bias.detach(), gnn_model.gc2.weight.detach(), gnn_model.gc2.bias.detach())


class _LocalBatch(_Batch):
    """Only the part of each sub-graph that an edit can touch.

    Every mask entry joins two nodes of R: the target, its neighbours and the candidate nodes.
    An edit therefore changes rows R of the adjacency only, and those rows are non-zero only in
    the columns C (R and the neighbours of R).  The target's output, the edit count and both
    plausibility terms follow from the |R| x |C| block; all other rows are constants.  The
    numbers are the same as on the full n x n matrix, at a fraction of the cost.
    """

    def __init__(self, setups, weights):
        self.s = setups
        self.b1, self.w2, self.b2 = weights
        self.hp = setups[0].hp
        B = len(setups)
        index = [local_index(s) for s in setups]
        r = max(len(ix["R"]) for ix in index)
        c = max(len(ix["C"]) for ix in index) + 1  # one spare, always-empty column for padding
        m = max(s.m0.numel() for s in setups)
        self.B, self.r, self.c, self.m, self.index = B, r, c, m, index
        self.ext = torch.zeros(B, r, c)
        self.selfloop = torch.zeros(B, r, c)
        self.h0 = torch.zeros(B, c, setups[0].h0.shape[1])
        self.deg_c = torch.ones(B, c)
        self.rc = torch.full((B, r), c - 1, dtype=torch.long)  # column of every row node
        self.t = torch.zeros(B, dtype=torch.long)
        self.m0 = torch.zeros(B, m)
        self.mvalid = torch.zeros(B, m, dtype=torch.bool)
        self.cost = torch.ones(B, m)
        add, dele = [torch.zeros(0, 6, dtype=torch.long)], [torch.zeros(0, 6, dtype=torch.long)]
        for b, (s, ix) in enumerate(zip(setups, index)):
            R, C, pos, row_of = ix["R"], ix["C"], ix["pos"], ix["row_of"]
            nr, nc = len(R), len(C)
            self.ext[b, :nr, :nc] = s.ext[R][:, C]
            self.selfloop[b, torch.arange(nr), pos] = 1.0
            self.h0[b, :nc] = s.h0[C]
            self.deg_c[b, :nc] = s.ext[C].sum(1) + 1.0  # full degree plus the self-loop
            self.rc[b, :nr] = pos
            self.t[b] = row_of[s.node_idx]
            k = s.m0.numel()
            self.m0[b, :k] = s.m0
            self.mvalid[b, :k] = True
            self.cost[b, :k] = s.cost
            for plan, store in ((s.add, add), (s.dele, dele)):
                if len(plan):
                    mi, i, j = plan.unbind(1)
                    ra, rb = row_of[i], row_of[j]
                    store.append(torch.stack([torch.full_like(mi, b), mi, ra, pos[rb], rb, pos[ra]], 1))
        self.add, self.dele = torch.cat(add), torch.cat(dele)  # batch, mask index, row a, col b, row b, col a
        self.ar = torch.arange(B)
        self.y0 = torch.tensor([s.y_orig for s in setups])
        self.ext_sum = torch.stack([s.ext.sum() for s in setups])
        self.base_sum = self.ext.sum((1, 2))
        self.cc_ext = self.clustering(self.ext)
        self.unit_cost = bool((self.cost == 1).all())

    def subset(self, keep):
        """The targets ``keep`` (positions in this batch), padded only to the largest of them."""
        new = object.__new__(type(self))
        self._subset_common(new, keep)
        new.index = [self.index[i] for i in keep.tolist()]
        new.r = max(len(ix["R"]) for ix in new.index)
        new.c = max(len(ix["C"]) for ix in new.index) + 1  # the spare, always-empty column moves to the new end
        new.ext = self.ext[keep][:, : new.r, : new.c].contiguous()
        new.selfloop = self.selfloop[keep][:, : new.r, : new.c].contiguous()
        new.h0 = self.h0[keep][:, : new.c].contiguous()
        new.deg_c = self.deg_c[keep][:, : new.c].contiguous()
        rc = self.rc[keep][:, : new.r].clone()
        rc[rc == self.c - 1] = new.c - 1  # padded rows point at the spare column
        new.rc = rc
        new.cc_ext = self.cc_ext[keep][:, : new.r].contiguous()
        return new

    def full_mask(self, values):
        full = torch.zeros(self.B, self.r, self.c, dtype=values.dtype, device=values.device)
        for plan in (self.add, self.dele):
            if len(plan):
                b, i, ra, cb, rb, ca = plan.unbind(1)
                v = values[b, i]
                full = full.index_put((b, ra, cb), v).index_put((b, rb, ca), v)
        return full

    def log_probs(self, adjacency):
        a = adjacency + self.selfloop
        deg_r = a.sum(2).detach()
        deg_c = self.deg_c.clone()
        deg_c.scatter_(1, self.rc, deg_r)
        deg_c[:, -1] = 1.0
        dis_r, dis_c = deg_r.pow(-0.5), deg_c.pow(-0.5)
        dis_r[torch.isinf(dis_r)] = 0
        norm = (dis_r.unsqueeze(2) * a) * dis_c.unsqueeze(1)
        hidden = torch.relu(torch.bmm(norm, self.h0) + self.b1)  # rows R only: all the target can see
        weight_in_target_row = norm[self.ar, self.t].gather(1, self.rc)
        logits = (weight_in_target_row.unsqueeze(2) * (hidden @ self.w2)).sum(1) + self.b2
        return torch.log_softmax(logits, dim=1)

    @staticmethod
    def clustering(a):
        deg = a.sum(2)
        tri = (a * a).sum(2) / 2.0  # the adjacency is symmetric: A_ij * A_ji = A_ij ** 2
        cc = tri / (deg * (deg - 1) / 2.0 + EPS)
        return torch.where(deg > 1, cc, torch.zeros_like(cc))


def local_index(s):
    """Rows R (nodes an edit can touch) and columns C (R and its neighbours) of one target."""
    if getattr(s, "_local", None) is None:
        nodes = torch.cat([s.add[:, 1:].reshape(-1), s.dele[:, 1:].reshape(-1), torch.tensor([s.node_idx])])
        R = torch.unique(nodes)
        touched = s.ext[R].sum(0) > 0
        touched[R] = True
        C = touched.nonzero().flatten()
        col_of = torch.full((s.n,), -1, dtype=torch.long)
        col_of[C] = torch.arange(len(C))
        row_of = torch.full((s.n,), -1, dtype=torch.long)
        row_of[R] = torch.arange(len(R))
        s._local = dict(R=R, C=C, pos=col_of[R], row_of=row_of)
    return s._local


def _finish_local(setups, weights, pruning, bt, tr):
    with torch.no_grad():
        delta_best, _ = bt.discrete(tr["m_best"])
        _, disc_best = bt.perturbed(bt.full_mask(tr["m_best"]))
        delta_best1, _ = bt.discrete(tr["m_best1"])
        _, disc_best1 = bt.perturbed(bt.full_mask(tr["m_best1"]))
        full_last = bt.full_mask(tr["m_last"])
        results = []
        for b, s in enumerate(setups):
            ix = bt.index[b]
            nr, nc = len(ix["R"]), len(ix["C"])
            rows, cols = ix["R"].unsqueeze(1), ix["R"].unsqueeze(0)

            def to_full(block, base):  # write the R x R part of a block into an n x n matrix
                out = base.clone()
                out[rows, cols] = block[:nr][:, ix["pos"]].to(base.dtype)
                return out

            empty = torch.zeros(s.n, s.n, dtype=torch.long)
            common = dict(original_pred=torch.tensor(s.y_orig), steps=int(tr["steps"][b]))
            if tr["has_best"][b]:
                if pruning:
                    one = _LocalBatch([s], weights)

                    def fit(block):  # from the padded batch to this target's own block shape
                        out = torch.zeros(one.r, one.c, dtype=block.dtype)
                        out[:, :nc] = block[:nr, :nc]
                        return out

                    delta = _prune_local(one, fit(delta_best[b]), fit(full_last[b]))
                    cf_block = one.apply(delta.unsqueeze(0))[0]
                    new_pred = one.log_probs(cf_block.unsqueeze(0)).argmax(1)[0]
                    results.append(dict(success=True, delta_A=to_full(delta, empty), cf_adj=to_full(cf_block, s.ext),
                                        new_pred=new_pred, plau_loss=tr["plau_best"][b], **common))
                else:
                    results.append(dict(success=True, delta_A=to_full(delta_best[b], empty), cf_adj=to_full(disc_best[b], s.ext),
                                        new_pred=tr["pred_best"][b], plau_loss=tr["plau_best"][b], **common))
            else:
                if not tr["has_best1"][b]:
                    raise RuntimeError(f"target {s.target}: no finite loss was seen")
                results.append(dict(success=False, delta_A=to_full(delta_best1[b], empty), cf_adj=to_full(disc_best1[b], s.ext),
                                    new_pred=tr["pred_best1"][b], plau_loss=tr["plau_best1"][b], **common))
    return results


def _prune_local(one, delta, full_last):
    """Minimality pruning on the local block, in the released order."""
    current = delta.clone()
    edges = torch.nonzero(current != 0)
    if edges.size(0) == 0:
        return current
    values = full_last[edges[:, 0], edges[:, 1]]
    key = torch.where(values > 0, 1000 + values.abs(), values.abs())
    row_of_col = {col: row for row, col in enumerate(one.rc[0].tolist())}
    for idx in torch.argsort(key, descending=True):
        a, col = edges[idx].tolist()
        trial = current.clone()
        trial[a, col] = 0
        trial[row_of_col[col], int(one.rc[0, a])] = 0
        y = one.log_probs(one.apply(trial.unsqueeze(0))).argmax(1)[0]
        if int(y) != one.s[0].y_orig:
            current = trial
    return current
