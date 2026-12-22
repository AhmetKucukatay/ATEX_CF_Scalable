"""``ATEX_MODE=batched``: explain many targets per optimisation step.

The explanations are those of the sequential mode (``ATEX_MODE=sequential``): the result file has the same
records, and ``compare_results.py`` reports no difference.  The run has three steps.

1. Set-up.  For every target the repository's own ``generate_acexplainer_subgraph`` is called with the
   per-target seed of ``run_parallel_node``.  ``ACExplainer.explain`` is replaced for the duration of this
   step by a function that keeps what the explainer was built with (sub-graph, mask layout, initial mask
   values) and reports "no counterfactual", so that every stage of the current ``ATEX_CAND`` mode is built
   and nothing is optimised yet.  The sub-graphs, the candidates and the random numbers are therefore the
   ones the sequential mode uses.
2. Optimisation and pruning in batches (``batched.engine``), stage by stage: all targets take stage 1
   together; only the targets without a counterfactual go on to the next stage, as in the sequential loop.
3. One record per target in the format of ``run_parallel_node``.

Settings (environment variables, all optional):

    ATEX_BATCH          largest number of targets optimised together (default 64; 1 = one by one)
    ATEX_BATCH_ELEMS    cap on batch size x padded matrix entries per target (default 8e6)
    ATEX_BATCH_RATIO    largest / smallest target of a batch, in matrix entries (default 4; 0 = no limit)
    ATEX_BATCH_LOCAL    1 (default): work on the rows an edit can reach; 0: on the whole sub-graph
    ATEX_BATCH_SHRINK   1 (default): drop finished targets from a running batch; 0: keep the batch as it is
    ATEX_LAZY          1: defer staged GOttack setup until local failure (default 0)
    ATEX_FASTCAND       1 (default): fast candidate step (batched.candidates); 0: the released routine
    ATEX_DENSE_ONCE     1 (default): convert the adjacency matrix to a dense array once, not per target
    ATEX_BATCH_CHUNK    targets set up before their batches are solved (default 256; bounds the memory)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import psutil
import scipy.sparse as sp
import torch

from . import engine
from .candidates import FastCandidates


def _env(name, default, cast=int):
    return cast(os.environ.get(name, default))


class _DenseOnce(sp.csr_matrix):
    """The adjacency matrix with a cached dense copy.

    ``generate_acexplainer_subgraph`` calls ``data.adj.toarray()`` for every stage of every target
    (49 MB on Cora).  The array is only read from, so one copy serves all targets.
    """

    def toarray(self, order=None, out=None):
        if order is not None or out is not None:
            return super().toarray(order=order, out=out)
        dense = getattr(self, "_dense_once", None)
        if dense is None:
            dense = super().toarray()
            dense.setflags(write=False)
            self._dense_once = dense
        return dense


class _DataView:
    """``data`` with another adjacency object; every other attribute is the original one."""

    def __init__(self, data, adj):
        self.__dict__["_data"] = data
        self.__dict__["adj"] = adj

    def __getattr__(self, name):
        return getattr(self._data, name)

    def __setattr__(self, name, value):
        setattr(self._data, name, value)


class _Quiet:
    """Switch off the per-target console output of the repository's modules while the set-up runs."""

    def __init__(self, *modules):
        self.modules = [m for m in modules if m is not None]

    def __enter__(self):
        for m in self.modules:
            m.__dict__["print"] = lambda *a, **k: None
        return self

    def __exit__(self, *exc):
        for m in self.modules:
            m.__dict__.pop("print", None)
        return False


def make_batches(setups, max_batch, max_elems, local, max_ratio=0.0):
    """Group targets of similar size.

    A batch holds at most ``max_batch`` targets and ``max_elems`` padded matrix entries, and with
    ``max_ratio`` > 0 its largest target is at most ``max_ratio`` times its smallest one, so that small
    targets are not padded to the size of a very large one.
    """
    if local:
        size = [len(engine.local_index(s)["R"]) * (len(engine.local_index(s)["C"]) + 1) for s in setups]
    else:
        size = [s.n * s.n for s in setups]
    order = sorted(range(len(setups)), key=lambda i: size[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * size[i] > max_elems
                    or (max_ratio > 0 and size[i] > max_ratio * max(size[cur[0]], 1))):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def edit_lists(s, delta):
    """Added and removed edges of one target as pairs of original node ids, as in the sequential mode."""
    triu = torch.triu(torch.ones(s.n, s.n, dtype=torch.bool), diagonal=1)
    nodes = sorted(s.node_dict, key=s.node_dict.get)  # sub-graph index -> original node id
    tau_plus, tau_minus = s.hp["tau_plus"], s.hp["tau_minus"]
    added = [(nodes[i], nodes[j]) for i, j in ((delta > tau_plus) & (s.ext == 0) & triu).nonzero().tolist()]
    removed = [(nodes[i], nodes[j]) for i, j in ((delta < tau_minus) & (s.ext == 1) & triu).nonzero().tolist()]
    return added, removed


def run_batched(main, state, nodes):
    """Explain ``nodes`` in batches.  ``main`` is the module of acexplainer_subgraph.py, ``state`` its worker state.

    Returns ``{node: result}`` with the fields of ``run_parallel_node``.
    """
    import config.config as cfg
    import explainer.ac_explanation.ac_explainer as ace

    batch_size = _env("ATEX_BATCH", "64")
    max_elems = _env("ATEX_BATCH_ELEMS", "8e6", float)
    max_ratio = _env("ATEX_BATCH_RATIO", "4", float)
    local = _env("ATEX_BATCH_LOCAL", "1") == 1
    shrink = _env("ATEX_BATCH_SHRINK", "1") == 1
    lazy = _env("ATEX_LAZY", "0") == 1
    if lazy and (cfg.CAND_MODE != "staged" or state["attack_method"] != "GOttack"):
        raise ValueError("ATEX_LAZY=1 requires staged GOttack")
    fast_cand = _env("ATEX_FASTCAND", "1") == 1
    dense_once = _env("ATEX_DENSE_ONCE", "1") == 1
    chunk_targets = _env("ATEX_BATCH_CHUNK", "256")
    chunk_elems = 1.5e8  # dense sub-graph entries held at a time (about 600 MB)

    if state["test_model"] != "GCN" or state["dataset_name"] == "ogbn-arxiv":
        raise NotImplementedError("ATEX_MODE=batched: GCN on the full-graph data sets only")
    weights = engine.model_weights(state["gnn_model"])
    pruning = bool(cfg.PRUNING)
    data = state["data"]
    if dense_once:
        data = _DataView(data, _DenseOnce(data.adj))

    # ---- hooks: keep every explainer that the set-up builds, and the fast candidate step ---------
    captured = []

    def keep_setup(explainer):
        s = engine.Setup(explainer)
        s.feat = None  # the features are folded into h0; do not keep n x n_features per target
        captured.append(s)
        return {"success": False, "delta_A": torch.zeros(s.n, s.n), "cf_adj": explainer.extended_sub_adj,
                "original_pred": explainer.y_pred_orig, "new_pred": explainer.y_pred_orig, "plau_loss": None,
                "profile_metrics": {"epochs": 0, "optimization_s": 0.0, "pruning_s": 0.0}}

    released_explain = ace.ACExplainer.explain
    released_candidates = main.get_attack_nodes
    fast = {}
    cand_clock = [0.0]
    candidate_calls = 0

    def get_attack_nodes(dataset_name, attack_model, df_orbit, target_node, data_, method="GOttack", top_t=10):
        nonlocal candidate_calls
        candidate_calls += 1
        t0 = time.perf_counter()
        try:
            if not fast_cand or method != "GOttack" or dataset_name in ("chameleon", "ogbn-arxiv"):
                return released_candidates(dataset_name, attack_model, df_orbit, target_node, data_, method, top_t)
            if "obj" not in fast:
                fast["obj"] = FastCandidates(data_, attack_model.surrogate, df_orbit, top_t,
                                             gcn_layer=attack_model.gcn_layer, dataset_name=dataset_name)
            fast["obj"].fallback = lambda t: released_candidates(dataset_name, attack_model, df_orbit, t, data_, method, top_t)
            return fast["obj"](int(target_node))
        finally:
            cand_clock[0] += time.perf_counter() - t0

    quiet_modules = [main, ace, sys.modules.get("explainer.ac_explanation.gcn_perturb"),
                     sys.modules.get("attack.GOttack.OrbitAttack")]
    clock = {}
    stats = dict(setup_s=0.0, batches=0, stage_targets=[])
    results = {}
    pid = os.getpid()

    post_local = {}

    def generate(node, **kwargs):
        with _Quiet(*quiet_modules):
            return main.generate_acexplainer_subgraph(
                    state["df_orbit"], node, data, state["pyg_data"], state["gnn_model"], state["surrogate"],
                    state["pre_output"], state["gcn_layer"], state["attack_method"], state["top_t"], state["device"],
                    state["nhid"], state["dropout"], state["with_bias"], state["test_model"], state["heads_num"],
                    state["dataset_name"], output_idx=state["idx_test"], output_dir=state["output_dir"],
                    **kwargs)

    def build_one(node, stage):
        rng = None
        if stage == "fallback":
            # Start candidate selection from the original target seed.
            np.random.seed(state["seed"] + node)
            torch.manual_seed(state["seed"] + node)
            rng = post_local.pop(node)
        setup = engine.Setup(generate(node, setup_stage=stage, setup_rng=rng))
        setup.feat = None
        return setup

    def solve(chunk, stages, setup_s, task_start):
        """Stage-wise batched optimisation of the targets in ``chunk``; fills ``results``."""
        done, opt_s = {}, {node: 0.0 for node in chunk}
        for stage in range(2 if lazy else max(len(stages[node]) for node in chunk)):
            pending = [node for node in chunk if node not in done and (lazy or len(stages[node]) > stage)]
            if not pending:
                break
            while len(stats["stage_targets"]) <= stage:
                stats["stage_targets"].append(0)
            stats["stage_targets"][stage] += len(pending)
            if lazy and stage == 1:
                # Release failed local setups before allocating attack subgraphs.
                del setups
                for node in pending:
                    stages[node].clear()
                setups = []
                for node in pending:
                    start = time.perf_counter()
                    setups.append(build_one(node, "fallback"))
                    elapsed = time.perf_counter() - start
                    setup_s[node] += elapsed
                    stats["setup_s"] += elapsed
            else:
                setups = [stages[node][stage] for node in pending]
            for idx in make_batches(setups, batch_size, max_elems, local, max_ratio):
                tb = time.perf_counter()
                out = engine.explain_batch([setups[i] for i in idx], weights, pruning=pruning, local=local,
                                           clock=clock, shrink=shrink)
                te = time.perf_counter()
                stats["batches"] += 1
                for i, r in zip(idx, out):
                    node = pending[i]
                    opt_s[node] += (te - tb) / len(idx)
                    if r["success"] or stage == (1 if lazy else len(stages[node]) - 1):
                        done[node] = (stage, setups[i], r, te)
        post_local.clear()
        uss_mb = psutil.Process().memory_full_info().uss / (1024 ** 2)
        for node in chunk:
            stage, s, r, task_end = done[node]
            added, removed = edit_lists(s, r["delta_A"])
            results[node] = {
                "worker_pid": pid,
                "task_start": task_start[node],
                "task_end": task_end,
                "target_node": node,
                "success": bool(r["success"]),
                "explanation_size": len(added) + len(removed),
                "original_pred": int(s.y_orig),
                "new_pred": int(r["new_pred"]) if r["new_pred"] is not None else None,
                "added_edges": added,
                "removed_edges": removed,
                "time_cost": setup_s[node] + opt_s[node],
                "uss_mb": uss_mb,
                "profile_metrics": {"epochs": int(r["steps"]), "setup": setup_s[node], "optimization_s": opt_s[node],
                                    "pruning_s": 0.0, "stage": stage, "subgraph_nodes": s.n,
                                    "mask_entries": int(s.m0.numel())},
            }

    # ---- step 1 (set-up) in chunks, each followed by steps 2 and 3 --------------------------------
    chunk, stages, setup_s, task_start, held = [], {}, {}, {}, 0.0
    try:
        ace.ACExplainer.explain = keep_setup
        main.get_attack_nodes = get_attack_nodes
        for node in nodes:
            node = int(node)
            node_seed = state["seed"] + node  # as in run_parallel_node
            np.random.seed(node_seed)
            torch.manual_seed(node_seed)
            captured.clear()
            t0 = time.perf_counter()
            if lazy:
                captured.append(build_one(node, "local"))
                post_local[node] = (torch.get_rng_state(), np.random.get_state())
            else:
                generate(node)
            if not captured:
                raise RuntimeError(f"target {node}: the explainer was not reached")
            stages[node], task_start[node] = list(captured), t0
            setup_s[node] = time.perf_counter() - t0
            stats["setup_s"] += setup_s[node]
            chunk.append(node)
            held += sum(s.n * s.n for s in captured)
            if len(chunk) >= chunk_targets or held > chunk_elems:
                ace.ACExplainer.explain = released_explain
                solve(chunk, stages, setup_s, task_start)
                ace.ACExplainer.explain = keep_setup
                chunk, stages, setup_s, task_start, held = [], {}, {}, {}, 0.0
        ace.ACExplainer.explain = released_explain
        if chunk:
            solve(chunk, stages, setup_s, task_start)
    finally:
        ace.ACExplainer.explain = released_explain
        main.get_attack_nodes = released_candidates

    counts = stats["stage_targets"]
    if lazy and candidate_calls != sum(counts[1:]):
        raise RuntimeError("Unexpected number of deferred GOttack calls")
    clock.update(candidate_calls=candidate_calls, candidate_s=cand_clock[0],
                 setup_s=stats["setup_s"], stage_targets=counts, lazy=lazy)
    print(f"[BATCHED] lazy={int(lazy)} | candidate calls={candidate_calls}")
    n = max(len(results), 1)
    left = fast["obj"].n_fallback if "obj" in fast else None
    print(f"[BATCHED] targets: {len(results)} | batch <= {batch_size} | local block: {int(local)} | shrink: {int(shrink)} | "
          f"fast candidates: {int(fast_cand)} | dense once: {int(dense_once)} | threads: {torch.get_num_threads()}")
    print(f"[BATCHED] set-up: {stats['setup_s']:.2f}s (candidates {cand_clock[0]:.2f}s) | "
          f"optimise: {clock.get('optimise', 0.0):.2f}s | discretise+prune: {clock.get('finish', 0.0):.2f}s | "
          f"batches: {stats['batches']} | targets per stage: {stats['stage_targets']} | "
          f"candidate lists left to the released routine: {left}")
    print(f"[BATCHED] per target: set-up {stats['setup_s'] / n * 1000:.1f} ms | "
          f"optimise+prune {(clock.get('optimise', 0.0) + clock.get('finish', 0.0)) / n * 1000:.1f} ms", flush=True)
    if _env("ATEX_BATCH_VERBOSE", "0") == 1:
        for k, b in enumerate(clock.get("batches", [])):
            print(f"[BATCH {k}] {b}")
    done = sum(b["target_steps"] for b in clock.get("batches", []))
    paid = sum(b["computed_steps"] for b in clock.get("batches", []))
    print(f"[BATCHED] optimisation steps needed by the targets: {done} | computed (with finished targets "
          f"still in their batch): {paid}", flush=True)
    return results
