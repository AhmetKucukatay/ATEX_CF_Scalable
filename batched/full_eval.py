"""Full-scale evaluation with the batched mode: every target of several seeds, ATEX-CF and LF-ATEX.

The sequential explainer needs hours for one seed of one data set, so the comparison of ATEX-CF with
LF-ATEX rested on one seed.  With ``ATEX_MODE=batched`` the whole protocol fits into minutes.  For every
data set and seed this script

1. takes the GCN of the seed (trains it with ``gnn_model_train.py`` when it is not stored yet and keeps a
   copy under ``<out>/models/``, because the repository's model path has no seed in it),
2. explains ALL targets that the code selects for the seed, in the batched mode, with the original
   candidates (ATEX-CF) and with the staged candidates (LF-ATEX); with ``--sweep`` also at the other
   budgets and without pruning,
3. computes the paper's metrics with every explanation evaluated on the full graph (``batched/fast_metrics.py``,
   the closed form of the group's ``analysis/paper_metrics.py``; with ``--group-metrics`` the group's script
   runs as well and every printed value is compared), and runs the group's ``analysis/plausibility_learned.py``
   (graph auto-encoder) and ``analysis/cf_edge_plausibility.py`` (common neighbours, distance, endpoints),
4. collects the numbers in ``metrics.json`` and writes ``SUMMARY.md`` with mean and standard deviation over
   the seeds.

    python batched/full_eval.py --data cora BA-SHAPES --seeds 102 103 104
    python batched/full_eval.py --data cora --seeds 102 103 104 --sweep 1 3 7 10 15 --no-pruning

Finished runs and finished analyses are kept and not repeated.  Runs of different seeds on the same data set
must not overlap in time: the repository's model path has no seed in it, so the model of the seed is copied
there before its runs.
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
sys.path.insert(0, str(REPO))
from batched.fast_metrics import ROWS as FAST_ROWS, compare as fast_compare  # noqa: E402

SCRIPT = REPO / "counterfactual_explanation_subgraph" / "ACExplainer_subgraph" / "acexplainer_subgraph.py"
METHODS = {"attack": "ATEX-CF", "staged": "LF-ATEX"}


def base_env():
    """The environment without ATEX_* settings of the caller: every run gets exactly the settings given to it."""
    return {k: v for k, v in os.environ.items() if not k.startswith("ATEX_")}


def live_model(data):
    """Where the repository's scripts expect the model: the path has no seed in it (2-layer GCN, as the batched mode needs)."""
    return REPO / "model_save" / "GCN" / data / "2-layer" / "gcn_model.pth"


def use_model(out, data, seed):
    """Put the model of ``seed`` where the scripts load it; train it first when it is not stored yet."""
    stored = out / "models" / data / f"seed{seed}" / "gcn_model.pth"
    live = live_model(data)
    if not stored.exists():
        if live.exists():
            live.unlink()  # the training script trains only when no model file exists
        env = dict(base_env(), ATEX_DATA=data, ATEX_SEED=str(seed))
        log = out / "logs" / f"train_{data}_seed{seed}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as fh:
            code = subprocess.run([sys.executable, str(REPO / "gnn_model_train.py")], cwd=REPO, env=env, stdout=fh,
                                  stderr=subprocess.STDOUT).returncode
        if code != 0 or not live.exists():
            raise RuntimeError(f"training failed: see {log}")
        stored.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(live, stored)
        accuracy = re.findall(r"accuracy = ([\d.]+)", log.read_text(encoding="utf-8", errors="replace"))
        (stored.parent / "test_accuracy.txt").write_text((accuracy[-1] if accuracy else "?") + "\n", encoding="utf-8")
    live.parent.mkdir(parents=True, exist_ok=True)
    if not live.exists() or live.read_bytes() != stored.read_bytes():  # no rewrite while another run of this seed loads it
        shutil.copy2(stored, live)
    return stored


def run_name(data, seed, cand, kappa, pruning):
    return f"{data}_seed{seed}_{cand}_k{kappa}" + ("" if pruning else "_noprune")


INFO = ("data", "seed", "cand", "kappa", "pruning", "targets", "successes", "wall_s", "process_s", "setup_s", "optimise_s",
        "released_candidate_lists", "shared_machine")


def explain(out, data, seed, cand, kappa, pruning, shared=False, known=None):
    """One batched run on all targets of the seed.  Returns (record path, info dict).

    A run whose record exists is not repeated: its numbers come from the ``.info.json`` next to the record (written
    after every run, not under version control) or from its row ``known`` in ``metrics.json``."""
    name = run_name(data, seed, cand, kappa, pruning)
    record, info_path = out / "records" / f"{name}.json", out / "records" / f"{name}.info.json"
    if record.exists() and info_path.exists():
        return record, json.loads(info_path.read_text(encoding="utf-8"))
    if record.exists() and known:
        return record, {k: known.get(k) for k in INFO}
    tag = f"full_{cand}_k{kappa}" + ("" if pruning else "_noprune")
    env = dict(base_env(), ATEX_DATA=data, ATEX_SEED=str(seed), ATEX_NODES="100000", ATEX_MODE="batched",
               ATEX_SEQ_THREADS="1", ATEX_KAPPA=str(kappa), ATEX_PRUNING=str(int(pruning)), ATEX_TAG=tag)
    if cand != "attack":
        env["ATEX_CAND"] = cand
    log = out / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    record.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        code = subprocess.run([sys.executable, str(SCRIPT)], cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    produced = sorted((REPO / "profiling").glob(f"results_{data}_*n_seed{seed}_batched_t1_{tag}.json"))
    if code != 0 or len(produced) != 1:
        raise RuntimeError(f"run failed ({code}, {len(produced)} result files): see {log}")
    shutil.move(str(produced[0]), str(record))
    text = log.read_text(encoding="utf-8", errors="replace")

    def find(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    records = json.loads(record.read_text(encoding="utf-8"))
    info = dict(data=data, seed=seed, cand=cand, kappa=kappa, pruning=int(pruning), targets=len(records),
                successes=sum(bool(r["success"]) for r in records),
                wall_s=find(r"\[PARALLEL\] Wall-clock time: ([\d.]+)s"), process_s=round(time.time() - t0, 1),
                setup_s=find(r"\[BATCHED\] set-up: ([\d.]+)s"), optimise_s=find(r"\| optimise: ([\d.]+)s"),
                released_candidate_lists=find(r"left to the released routine: (\d+)", int),
                shared_machine=bool(shared))  # True: other jobs were running, the times are not clean
    info_path.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return record, info


def analysis(out, script, data, records, name):
    """Run one of the group's analysis scripts on result files; the printed output is kept."""
    target = out / "out" / f"{name}.txt"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(REPO / "analysis" / script), "--data", data, "--results"] + [str(r) for r in records]
        done = subprocess.run(cmd, cwd=REPO, env=dict(base_env(), PYTHONIOENCODING="utf-8"), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if done.returncode != 0:
            raise RuntimeError(f"{script} failed on {name}:\n{done.stderr[-2000:]}")
        # not kept: file names of side outputs; the per-target time, which does not apply to batched records (README, Limits)
        keep = [line for line in done.stdout.splitlines() if not line.startswith(("wrote ", "Time per target"))]
        target.write_text("\n".join(keep) + "\n", encoding="utf-8")
        for r in records:  # cf_edge_plausibility.py writes a csv next to the group's outputs; not ours to keep
            (REPO / "analysis" / "out" / f"{Path(r).stem}_edgeplaus.csv").unlink(missing_ok=True)
    return target.read_text(encoding="utf-8")


def fast_metrics(out, data, records, name):
    """The full-graph metrics in closed form (batched/fast_metrics.py): rows of the result files and the seconds needed."""
    target = out / "out" / f"{name}.json"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(REPO / "batched" / "fast_metrics.py"), "--data", data, "--json", str(target), "--results"]
        done = subprocess.run(cmd + [str(r) for r in records], cwd=REPO, env=dict(base_env(), PYTHONIOENCODING="utf-8"),
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode != 0:
            raise RuntimeError(f"fast_metrics.py failed on {name}:\n{done.stderr[-2000:]}")
    return json.loads(target.read_text(encoding="utf-8"))


def numbers(text, label, count=None):
    """The numbers that follow ``label`` on its line of a printed table."""
    for line in text.splitlines():
        if line.strip().startswith(label):
            found = [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e-?\d+)?(?![\w])", line.strip()[len(label):])]
            return found if count is None else found[:count]
    raise KeyError(label)


def gae(text):
    """Probability of the added edges under the graph auto-encoder, per result file, and the two references."""
    part = text[text.index("2) GAE link plausibility"):]
    ref = re.search(r"held-out real edges mean p = ([\d.]+)\s+random non-edges mean p = ([\d.]+)", part)
    rows = [float(m.group(2)) if int(m.group(1)) else None
            for m in re.finditer(r"^\s+explanations\s+(\d+)\s+(nan|[\d.]+)", part, re.M)]
    return rows, float(ref.group(1)), float(ref.group(2))


def edge_stats(text):
    """Added edges of one run: share without a common neighbour, median distance, distinct endpoints."""
    out = dict(no_common_neighbour=numbers(text, "no common nbr")[1], distance_median=numbers(text, "dist (median)")[1],
               same_class=numbers(text, "same class")[1])
    m = re.search(r"added edges: (\d+), distinct added endpoints: (\d+)", text)
    if m:
        out.update(added_edges=int(m.group(1)), distinct_endpoints=int(m.group(2)))
    return out


def mean_sd(values, digits=3):
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.{digits}f} ± {sd:.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["cora", "BA-SHAPES"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[102, 103, 104])
    ap.add_argument("--kappa", type=int, default=5, help="budget of the main comparison")
    ap.add_argument("--sweep", nargs="*", type=int, default=[], help="further budgets (both methods)")
    ap.add_argument("--no-pruning", action="store_true", help="also run both methods without pruning at --kappa")
    ap.add_argument("--group-metrics", action="store_true",
                    help="also run analysis/paper_metrics.py on every pair of result files and compare (minutes per pair on Cora)")
    ap.add_argument("--shared-machine", action="store_true", help="mark the new runs: other jobs are running, times are not clean")
    ap.add_argument("--out", default=str(REPO / "batched" / "full_eval"))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    metrics, checks, t_start = [], [], time.time()
    known = {}
    if (out / "metrics.json").exists():
        known = {(r["data"], r["seed"], r["cand"], r["kappa"], r["pruning"]): r
                 for r in json.loads((out / "metrics.json").read_text(encoding="utf-8"))}

    for data in args.data:
        for seed in args.seeds:
            use_model(out, data, seed)
            settings = [(args.kappa, True)] + [(k, True) for k in args.sweep if k != args.kappa]
            if args.no_pruning:
                settings.append((args.kappa, False))
            for kappa, pruning in settings:
                records, infos = [], []
                for cand in METHODS:
                    record, info = explain(out, data, seed, cand, kappa, pruning, args.shared_machine,
                                           known.get((data, seed, cand, kappa, int(pruning))))
                    records.append(record)
                    infos.append(info)
                    print(f"{data:10s} seed {seed} {METHODS[cand]:8s} k={kappa:<2d} pruning={int(pruning)}: "
                          f"{info['targets']} targets in {info['wall_s']:.1f} s, {info['successes']} counterfactuals", flush=True)
                suffix = f"{data}_seed{seed}_k{kappa}" + ("" if pruning else "_noprune")
                main_setting = kappa == args.kappa and pruning
                fast = fast_metrics(out, data, records, f"fast_metrics_{suffix}")
                group_output = out / "out" / f"paper_metrics_{suffix}.txt"
                if args.group_metrics or group_output.exists():  # the group's script has to print the same values
                    t0 = time.time()
                    fresh = not group_output.exists()
                    text = analysis(out, "paper_metrics.py", data, records, f"paper_metrics_{suffix}")
                    different = fast_compare(fast["rows"], text)
                    checks.append(dict(data=data, seed=seed, kappa=kappa, pruning=int(pruning), values=len(fast["rows"]) * len(FAST_ROWS),
                                       different=len(different), fast_s=fast["seconds"],
                                       group_s=round(time.time() - t0, 1) if fresh else None))
                    for item in different:
                        print("fast_metrics differs from paper_metrics.py:", *item, flush=True)
                columns = [dict(misclassification_full=r["misclassification"], invalid=r["invalid"], invalid_with_additions=r["invalid_add"],
                                flips_recorded_as_failed=r["flips_from_failed"], fidelity=r["fidelity"],
                                size=r["size"], added=r["e_plus"], removed=r["e_minus"], plausibility_paper=r["plausibility"])
                           for r in fast["rows"]]
                if main_setting:
                    probabilities, real, random_ = gae(analysis(out, "plausibility_learned.py", data, records, f"gae_{suffix}"))
                for i, (cand, info, column) in enumerate(zip(METHODS, infos, columns)):
                    row = dict(info, method=METHODS[cand], misclassification_recorded=info["successes"] / info["targets"],
                               valid_recorded=(info["successes"] - column["invalid"]) / info["targets"], **column)
                    if main_setting:
                        row.update(gae_added=probabilities[i], gae_real_edges=real, gae_random_non_edges=random_)
                        row.update(edge_stats(analysis(out, "cf_edge_plausibility.py", data, [records[i]],
                                                       f"edgeplaus_{suffix}_{cand}")))
                    metrics.append(row)

    key = lambda r: (r["data"], r["seed"], r["cand"], r["kappa"], r["pruning"])  # noqa: E731
    done = {key(r) for r in metrics}
    if (out / "metrics.json").exists():  # rows of earlier invocations (other seeds, data sets, settings)
        metrics += [r for r in json.loads((out / "metrics.json").read_text(encoding="utf-8")) if key(r) not in done]
    for r in metrics:
        r["shared_machine"] = bool(r.get("shared_machine"))  # runs recorded before this field existed were made alone
    metrics = [{**{k: r[k] for k in INFO if k in r}, **{k: v for k, v in r.items() if k not in INFO}} for r in metrics]  # one key order
    metrics.sort(key=lambda r: (r["data"] != "cora", r["data"], r["seed"], r["kappa"], -r["pruning"], r["cand"]))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    key = lambda c: (c["data"], c["seed"], c["kappa"], c["pruning"])  # noqa: E731
    check_file = out / "fast_metrics_check.json"
    if check_file.exists():  # keep the measured run times of the group's script and the checks of earlier invocations
        old = {key(c): c for c in json.loads(check_file.read_text(encoding="utf-8"))}
        for c in checks:
            if c["group_s"] is None and key(c) in old:
                c["group_s"] = old[key(c)].get("group_s")
        checks += [c for k_, c in old.items() if k_ not in {key(c) for c in checks}]
    checks.sort(key=lambda c: (c["data"] != "cora", c["data"], c["seed"], c["kappa"], -c["pruning"]))
    check_file.write_text(json.dumps(checks, indent=1) + "\n", encoding="utf-8")
    (out / ".gitignore").write_text("logs/\nrecords/*.info.json\n", encoding="utf-8")
    summarise(out, args.kappa)
    print(f"done in {(time.time() - t_start) / 60:.1f} min: {out / 'metrics.json'}, {out / 'SUMMARY.md'}")


def summarise(out, kappa_main=5):
    rows = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    lines = ["# ATEX-CF and LF-ATEX on all targets of several seeds (batched mode)", "",
             "Every target that the code selects for a seed is explained in the batched mode. Every explanation is evaluated",
             "on the full graph with the metrics of the paper's evaluator (`batched/fast_metrics.py`, the closed form of the",
             "group's `analysis/paper_metrics.py`); the GAE probabilities and the neighbourhood statistics come from the group's",
             "`analysis/plausibility_learned.py` and `analysis/cf_edge_plausibility.py`. Mean ± standard deviation over the seeds.", ""]
    datasets = sorted({r["data"] for r in rows}, key=lambda d: d != "cora")
    for data in datasets:
        main = [r for r in rows if r["data"] == data and r["kappa"] == kappa_main and r["pruning"] == 1]
        seeds = sorted({r["seed"] for r in main})
        targets = {s: next(r["targets"] for r in main if r["seed"] == s) for s in seeds}
        lines += [f"## {data}: budget {kappa_main}, pruning on", "",
                  "Seeds " + ", ".join(f"{s} ({targets[s]} targets)" for s in seeds) + ".", "",
                  "| Measure | ATEX-CF | LF-ATEX |", "|---|---|---|"]
        table = [("Misclassification as recorded (sub-graph)", "misclassification_recorded", 3),
                 ("Misclassification on the full graph (every target that flips, as in the paper's evaluator)", "misclassification_full", 3),
                 ("Recorded counterfactuals that hold on the full graph (share of targets)", "valid_recorded", 3),
                 ("Recorded counterfactuals that do not flip on the full graph (per seed)", "invalid", 1),
                 ("Targets recorded as failed whose edits flip on the full graph (per seed)", "flips_recorded_as_failed", 1),
                 ("Fidelity (full graph)", "fidelity", 3), ("Explanation size", "size", 2),
                 ("Added edges per explanation", "added", 2), ("Removed edges per explanation", "removed", 2),
                 ("Plausibility score of the paper (released code)", "plausibility_paper", 3),
                 ("GAE probability of the added edges", "gae_added", 3),
                 ("Share of added edges without a common neighbour", "no_common_neighbour", 3),
                 ("Wall-clock time of the batched run (s)", "wall_s", 1)]
        for label, key, digits in table:
            cells = [mean_sd([r.get(key) for r in main if r["method"] == m and not (key == "wall_s" and r.get("shared_machine"))], digits)
                     for m in ("ATEX-CF", "LF-ATEX")]
            lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
        if main and main[0].get("gae_real_edges") is not None:
            lines += ["", "GAE references: held-out real edges " + mean_sd([r["gae_real_edges"] for r in main if r["method"] == "ATEX-CF"])
                      + ", random non-edges " + mean_sd([r["gae_random_non_edges"] for r in main if r["method"] == "ATEX-CF"]) + "."]
        lines += ["", "Per seed (full-graph misclassification, ATEX-CF → LF-ATEX): " + "; ".join(
            f"{s}: " + " → ".join(f"{next(r['misclassification_full'] for r in main if r['seed'] == s and r['method'] == m):.3f}"
                                  for m in ("ATEX-CF", "LF-ATEX")) for s in seeds) + ".", ""]
        sweep = sorted({(r["kappa"], r["pruning"]) for r in rows if r["data"] == data}, key=lambda t: (-t[1], t[0]))
        if len(sweep) > 1:
            lines += [f"## {data}: budgets and pruning", "",
                      "| Budget | Pruning | ATEX-CF recorded | ATEX-CF full graph | ATEX-CF holds on full graph | ATEX-CF size | LF-ATEX recorded | "
                      "LF-ATEX full graph | LF-ATEX holds on full graph | LF-ATEX size |", "|---|---|---|---|---|---|---|---|---|---|"]
            for kappa, pruning in sweep:
                cells = []
                for m in ("ATEX-CF", "LF-ATEX"):
                    sel = [r for r in rows if r["data"] == data and r["kappa"] == kappa and r["pruning"] == pruning and r["method"] == m]
                    cells += [mean_sd([r["misclassification_recorded"] for r in sel]), mean_sd([r["misclassification_full"] for r in sel]),
                              mean_sd([r.get("valid_recorded") for r in sel]), mean_sd([r["size"] for r in sel], 2)]
                lines.append(f"| {kappa} | {'on' if pruning else 'off'} | " + " | ".join(cells) + " |")
            lines.append("")
    check_file = out / "fast_metrics_check.json"
    if check_file.exists():
        checks = json.loads(check_file.read_text(encoding="utf-8"))
        timed = [c for c in checks if c.get("group_s")]
        lines += [f"Check of the closed form: on {len(checks)} pairs of result files `batched/fast_metrics.py` and "
                  f"`analysis/paper_metrics.py` print {sum(c['values'] for c in checks)} values; "
                  f"{sum(c['different'] for c in checks)} of them differ."
                  + (f" Where both were timed ({len(timed)} pairs): {sum(c['group_s'] for c in timed) / 60:.1f} minutes for the "
                     f"group's script, {sum(c['fast_s'] for c in timed):.0f} seconds for the closed form." if timed else ""), ""]
    clean = [r for r in rows if r["kappa"] == kappa_main and r["pruning"] == 1 and not r.get("shared_machine")]
    if clean:
        lines += [f"The {len(clean)} runs of the main comparison together: {sum(r['targets'] for r in clean):,} explained targets in "
                  f"{sum(r['wall_s'] for r in clean) / 60:.1f} minutes of explanation time (one thread, no other job on the machine)."]
    if len(rows) > len(clean):
        lines += [f"All {len(rows)} runs, with the other budgets and without pruning: {sum(r['targets'] for r in rows):,} explained targets "
                  "(their times are not reported: other jobs were using the second core)."]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
