"""Benchmark and equivalence check of ``ATEX_MODE=batched`` against ``ATEX_MODE=sequential``.

For every data set and candidate mode the script

1. runs the sequential mode once per repetition (the reference; one thread),
2. runs the batched mode in each of the variants below,
3. compares every batched result file with the reference on the fields of ``compare_results.py``
   (success, explanation size, both predictions, added edges, removed edges, optimisation steps),
4. writes ``runs.json`` (one entry per run), ``SUMMARY.md`` and the result files (``records/``) to ``--out``.
   The names avoid the patterns of the repository's .gitignore (``results*``, ``*.csv``), so that the
   files can be committed as they are; the console logs go to ``logs/``, which is not committed.

All runs go through ``acexplainer_subgraph.py`` with the environment variables of the repository, so the
targets, the seeds and the wall-clock definition are those of the group's benchmark: the time from the
start of the explanation phase to the last result, without loading the data and the model.

    python batched/bench.py --data cora BA-SHAPES --cand attack staged --nodes 50 --reps 3
    python batched/bench.py --data cora --cand attack --nodes 50 --variants batched b1 b8 b32 --reps 3

Finished runs are kept: a run whose result file is already in ``--out`` is not repeated.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "counterfactual_explanation_subgraph" / "ACExplainer_subgraph" / "acexplainer_subgraph.py"
FIELDS = ["success", "explanation_size", "original_pred", "new_pred", "added_edges", "removed_edges", "epochs"]

SETTING = ("ATEX_SEED", "ATEX_KAPPA", "ATEX_PRUNING")  # taken from the environment, defaults 104, 5, 1


def setting():
    """(seed, budget, pruning) of this invocation and the tag part that names a non-default budget or pruning."""
    kappa, pruning = int(os.environ.get("ATEX_KAPPA", "5")), int(os.environ.get("ATEX_PRUNING", "1"))
    name = ("" if kappa == 5 else f"k{kappa}_") + ("" if pruning == 1 else "noprune_")
    return seed_of_config(), kappa, pruning, name


# name -> environment of the batched mode.  "batched" is the full method; the others change one thing.
VARIANTS = {
    "batched": {},
    "b1": {"ATEX_BATCH": "1"},                    # one target at a time through the same engine
    "b8": {"ATEX_BATCH": "8"},
    "b32": {"ATEX_BATCH": "32"},
    "b128": {"ATEX_BATCH": "128"},
    "no_shrink": {"ATEX_BATCH_SHRINK": "0"},      # finished targets stay in their batch
    "no_ratio": {"ATEX_BATCH_RATIO": "0"},        # batches by number of targets only, any mix of sizes
    "dense": {"ATEX_BATCH_LOCAL": "0"},           # whole sub-graph instead of the reachable block
    "released_cand": {"ATEX_FASTCAND": "0"},      # the released candidate routine
    "no_dense_once": {"ATEX_DENSE_ONCE": "0"},    # dense adjacency rebuilt for every target
    "t2": {"ATEX_SEQ_THREADS": "2"},              # two threads
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["target_node"]: r for r in json.load(f)}


def differences(a, b):
    """Targets whose records differ (the test of compare_results.py); also targets in only one file."""
    common = sorted(set(a) & set(b))
    return [n for n in common if any(a[n][k] != b[n][k] for k in FIELDS)], len(set(a) ^ set(b))


def run(data, cand, nodes, mode, env_extra, tag, out):
    """One run of the main script.  Returns the path of its result file in ``out`` and its log.

    The main script puts the number of targets that it explained into the file name, which is smaller than
    ``nodes`` when the seed has fewer targets, so the files are looked up with a pattern.
    """
    threads = env_extra.get("ATEX_SEQ_THREADS", "1")
    mode_name = f"seq_t{threads}" if mode == "sequential" else f"batched_t{threads}"
    tail = f"n_seed{seed_of_config()}_{mode_name}_{tag}"
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    def kept_files():
        for record in sorted((out / "records").glob(f"{data}_*{tail}.json")):
            count = record.name[len(data) + 1: -len(tail) - 5]
            log = out / "logs" / f"{record.stem}.log"
            if count.isdigit() and int(count) <= nodes and log.exists():
                if int(count) == nodes or (out / "logs" / f"{record.stem}.all_targets").exists():
                    return record, log
        return None

    if kept_files():
        return kept_files()
    env = dict(os.environ)
    for key in [k for k in env if k.startswith("ATEX_") and k not in SETTING]:
        del env[key]
    env.update(ATEX_DATA=data, ATEX_NODES=str(nodes), ATEX_MODE=mode, ATEX_SEQ_THREADS=threads, ATEX_TAG=tag)
    if cand != "attack":
        env["ATEX_CAND"] = cand
    env.update(env_extra)
    running = out / "logs" / f"{data}_{nodes}{tail}.running.log"
    with open(running, "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, str(SCRIPT)], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    produced = sorted((REPO / "profiling").glob(f"results_{data}_*{tail}.json"))
    if code != 0 or len(produced) != 1:
        raise RuntimeError(f"run failed ({code}, {len(produced)} result files): see {running}")
    stem = produced[0].stem[len("results_"):]
    shutil.move(str(produced[0]), str(out / "records" / f"{stem}.json"))
    shutil.move(str(running), str(out / "logs" / f"{stem}.log"))
    if not stem.startswith(f"{data}_{nodes}n_"):  # fewer targets than asked for: the seed has no more
        (out / "logs" / f"{stem}.all_targets").write_text(f"asked for {nodes}\n", encoding="utf-8")
    return out / "records" / f"{stem}.json", out / "logs" / f"{stem}.log"


def seed_of_config():
    """The seed of the run: ATEX_SEED, or the default in config/config.py."""
    if os.environ.get("ATEX_SEED"):
        return int(os.environ["ATEX_SEED"])
    text = (REPO / "config" / "config.py").read_text(encoding="utf-8")
    m = re.search(r'^SEED_NUM\s*=\s*(?:int\(os\.environ\.get\("ATEX_SEED",\s*")?(\d+)', text, re.M)
    return int(m.group(1))


def parse_log(log_path):
    """Numbers that the main script and the batched runner print."""
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")

    def find(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    return dict(
        wall_s=find(r"\[PARALLEL\] Wall-clock time: ([\d.]+)s"),
        successes=find(r"\[PARALLEL\] Successes: (\d+)/", int),
        setup_s=find(r"\[BATCHED\] set-up: ([\d.]+)s"),
        candidates_s=find(r"\[BATCHED\] set-up: [\d.]+s \(candidates ([\d.]+)s\)"),
        optimise_s=find(r"\| optimise: ([\d.]+)s"),
        prune_s=find(r"discretise\+prune: ([\d.]+)s"),
        batches=find(r"\| batches: (\d+)", int),
        steps_needed=find(r"steps needed by the targets: (\d+)", int),
        steps_computed=find(r"still in their batch\): (\d+)", int),
        released_candidate_lists=find(r"left to the released routine: (\d+)", int),
    )


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["cora", "BA-SHAPES"])
    ap.add_argument("--cand", nargs="+", default=["attack"], help="attack = original ATEX-CF; staged = LF-ATEX; ...")
    ap.add_argument("--nodes", type=int, default=50, help="ATEX_NODES: number of sampled targets")
    ap.add_argument("--variants", nargs="+", default=["batched"], choices=sorted(VARIANTS))
    ap.add_argument("--reps", type=int, default=3, help="repetitions of every batched variant")
    ap.add_argument("--seq-reps", type=int, default=1, help="repetitions of the sequential reference")
    ap.add_argument("--out", default=str(REPO / "batched" / "benchmark"))
    args = ap.parse_args()
    out = Path(args.out).resolve()

    rows = []
    seed, kappa, pruning, setting_name = setting()
    where = dict(seed=seed, kappa=kappa, pruning=pruning)
    for data in args.data:
        for cand in args.cand:
            label = ("" if cand == "attack" else f"{cand}_") + setting_name
            reference, seq_walls = None, []
            for rep in range(1, args.seq_reps + 1):
                t0 = time.time()
                path, log = run(data, cand, args.nodes, "sequential", {}, f"{label}seq_r{rep}", out)
                info = parse_log(log)
                records = load(path)
                if reference is None:
                    reference = records
                diff, only = differences(reference, records)
                seq_walls.append(info["wall_s"])
                rows.append(dict(data=data, cand=cand, nodes=len(records), variant="sequential", rep=rep, threads=1,
                                 different_from_reference=len(diff), **where, **info))
                print(f"{data:10s} {cand:8s} sequential r{rep}: {info['wall_s']:8.2f} s  ({time.time() - t0:.0f} s in all)", flush=True)
            seq_mean = statistics.mean(seq_walls)
            for variant in args.variants:
                for rep in range(1, args.reps + 1):
                    path, log = run(data, cand, args.nodes, "batched", VARIANTS[variant], f"{label}{variant}_r{rep}", out)
                    info = parse_log(log)
                    diff, only = differences(reference, load(path))
                    rows.append(dict(data=data, cand=cand, nodes=len(reference), variant=variant, rep=rep,
                                     threads=int(VARIANTS[variant].get("ATEX_SEQ_THREADS", "1")),
                                     different_from_reference=len(diff) + only, **where, **info))
                    print(f"{data:10s} {cand:8s} {variant:14s} r{rep}: {info['wall_s']:8.2f} s  x{seq_mean / info['wall_s']:6.1f}  "
                          f"different: {len(diff) + only}", flush=True)

    # ---- runs.json: all runs in --out, old and new ------------------------------------------------
    runs_path = out / "runs.json"
    keys = ["data", "cand", "nodes", "seed", "kappa", "pruning", "variant", "rep", "threads", "wall_s",
            "different_from_reference", "successes",
            "setup_s", "candidates_s", "optimise_s", "prune_s", "batches", "steps_needed", "steps_computed",
            "released_candidate_lists"]
    identity = ("data", "cand", "nodes", "seed", "kappa", "pruning", "variant", "rep")
    new_runs = {tuple(str(r[k]) for k in identity) for r in rows}
    old = []
    if runs_path.exists():
        old = [dict(DEFAULTS, **{k: v for k, v in r.items() if v is not None}) for r in json.loads(runs_path.read_text(encoding="utf-8"))]
        old = [r for r in old if tuple(str(r[k]) for k in identity) not in new_runs]
    merged = [{k: r.get(k) for k in keys} for r in old + rows]
    merged.sort(key=lambda r: (r["data"], r["cand"], int(r["seed"]), int(r["kappa"]), -int(r["pruning"]), int(r["nodes"]),
                               r["variant"] != "sequential", r["variant"], int(r["rep"])))
    runs_path.write_text(json.dumps(merged, indent=1) + "\n", encoding="utf-8")
    (out / ".gitignore").write_text("logs/\n", encoding="utf-8")
    summarise(out)


DEFAULTS = dict(seed=104, kappa=5, pruning=1)  # runs recorded before these columns existed


def summarise(out):
    """SUMMARY.md from runs.json: mean and standard deviation over the repetitions."""
    rows = [dict(DEFAULTS, **{k: v for k, v in r.items() if v is not None})
            for r in json.loads((out / "runs.json").read_text(encoding="utf-8"))]
    groups = {}
    for r in rows:
        key = (r["data"], r["cand"], int(r["seed"]), int(r["kappa"]), int(r["pruning"]), int(r["nodes"]))
        groups.setdefault(key + (r["variant"],), []).append(r)
    lines = ["# Batched explainer: benchmark and equivalence check", "",
             "Wall-clock time of the explanation phase (as in the group's benchmark), mean ± standard deviation over the",
             "repetitions.  `different`: targets whose record differs from the sequential reference in success, explanation",
             "size, predictions, added edges, removed edges or number of optimisation steps (summed over the repetitions).",
             "", "| Data | Candidates | Seed | Budget | Pruning | Targets | Variant | Runs | Wall-clock (s) | Speed-up | Different | Set-up (s) | Optimise (s) | Steps computed / needed |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    seq = {key[:-1]: statistics.mean(float(r["wall_s"]) for r in rs) for key, rs in groups.items() if key[-1] == "sequential"}

    def num(r, key):
        return float(r[key]) if r.get(key) not in (None, "") else None

    order = sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], -kv[0][4], kv[0][5],
                                                  kv[0][6] != "sequential", kv[0][6]))
    for key, rs in order:
        data, cand, seed, kappa, pruning, nodes, variant = key
        wall, sd = mean_sd([num(r, "wall_s") for r in rs])
        base = seq.get(key[:-1])
        speed = f"{base / wall:.1f}" if base and variant != "sequential" else "1.0"
        setup, _ = mean_sd([num(r, "setup_s") for r in rs])
        opt, _ = mean_sd([num(r, "optimise_s") for r in rs])
        needed, _ = mean_sd([num(r, "steps_needed") for r in rs])
        computed, _ = mean_sd([num(r, "steps_computed") for r in rs])
        steps = f"{computed:.0f} / {needed:.0f}" if needed else "–"
        different = sum(int(r["different_from_reference"] or 0) for r in rs)
        lines.append(f"| {data} | {cand} | {seed} | {kappa} | {'on' if pruning else 'off'} | {nodes} | {variant} | {len(rs)} | "
                     f"{wall:.2f} ± {sd:.2f} | {speed} | {different} | {'–' if setup is None else f'{setup:.2f}'} | "
                     f"{'–' if opt is None else f'{opt:.2f}'} | {steps} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'runs.json'} and {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
