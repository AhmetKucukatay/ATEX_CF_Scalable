"""Compare the fast candidate step with the released one, target by target.

For every target the released ``get_attack_nodes`` and ``batched.candidates.FastCandidates`` are asked for
the candidate nodes.  The two lists must be equal including their order, because the order decides the
layout of the mask.  The times of both routines are reported.

    python batched/check_candidates.py --data cora             # all targets of the configured seed
    python batched/check_candidates.py --data BA-SHAPES --nodes 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from batched import harness  # noqa: E402
from batched.candidates import FastCandidates  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("ATEX_DATA", "cora"))
    ap.add_argument("--nodes", type=int, default=0, help="number of sampled targets (0 = all targets of the seed)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "benchmark"))
    args = ap.parse_args()

    acx, state, targets = harness.load(args.data, args.nodes)
    quiet = [acx, sys.modules["attack.GOttack.OrbitAttack"]]
    for m in quiet:
        m.__dict__["print"] = lambda *a, **k: None
    data, df_orbit, name = state["data"], state["df_orbit"], state["dataset_name"]

    def attack_model():
        return acx.OrbitAttack(state["surrogate"], df_orbit, nnodes=data.adj.shape[0], device=state["device"],
                               top_t=state["top_t"], gcn_layer=state["gcn_layer"])

    def released(target):
        return acx.get_attack_nodes(name, attack_model(), df_orbit, target, data, "GOttack", state["top_t"])

    fast = FastCandidates(data, state["surrogate"], df_orbit, state["top_t"], gcn_layer=state["gcn_layer"],
                          fallback=released, dataset_name=name)
    fast(targets[0])  # compile once, outside the timing
    fast.n_fallback = 0

    different, t_released, t_fast = [], 0.0, 0.0
    for i, target in enumerate(targets):
        t0 = time.perf_counter()
        a = [int(x) for x in released(target)]
        t1 = time.perf_counter()
        b = [int(x) for x in fast(target)]
        t2 = time.perf_counter()
        t_released += t1 - t0
        t_fast += t2 - t1
        if a != b:
            different.append(dict(target=target, released=a, fast=b))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(targets)} targets, different lists: {len(different)}", file=sys.stderr, flush=True)
    for m in quiet:
        m.__dict__.pop("print", None)

    n = len(targets)
    summary = dict(data=name, seed=state["seed"], targets=n, different_lists=len(different),
                   handed_to_released_routine=fast.n_fallback,
                   released_ms_per_target=round(1000 * t_released / n, 2), fast_ms_per_target=round(1000 * t_fast / n, 2),
                   first_differences=different[:5])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"candidates_{name}_{n}n_seed{state['seed']}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
