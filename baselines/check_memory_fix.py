"""Memory fix of the Nettack and GOttack baselines: same results, flat memory.

The released scripts keep, for every target, the dense N x N adjacency of the edited graph and an output
tensor with its whole autograd graph, and write all of it into one pickle at the end.  On Cora (2,485 nodes)
this is tens of megabytes per target, so a run over about 500 targets needs tens of gigabytes.  The fixed
scripts store the edited graph in sparse form and run the forward pass without gradients; the evaluators run
without gradients.

For each of the two attacks this script

1. takes the released files from the authors' commit (``git show <commit>:<path>``) and runs them on the first
   N targets; the only changes to the copies are the restriction to N targets and the result folder,
2. runs the fixed files of this branch on the same targets,
3. samples the memory of both generating runs after every target,
4. compares the stored results target by target (success, edits, predictions, edited graph, output, plausibility
   loss) and the metrics that the two evaluators print.

    python baselines/check_memory_fix.py --nodes 40 --seed 104

Output: ``baselines/memory_fix/memory.json`` and ``SUMMARY.md``.  Needs ``psutil`` for the memory samples.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from batched.full_eval import base_env, use_model  # noqa: E402

RELEASED = "9121fcf"  # the authors' commit that the project reproduces
ATTACKS = {
    "Nettack": ("evasion_attack_subgraph/Nettack_subgraph/evasion_Nettack_sbgraph.py", "evaluator_Nettack.py"),
    "GOttack": ("evasion_attack_subgraph/GOttack_subgraph/evasion_GOttack_sbgraph.py", "evaluator_GOttack.py"),
}
PICKLE = "results/{label}/attack_subgraph_GCN/Evasion_{attack}_cora_budget[5]-{seed}/cora_cf_examples_gcnlayer2_lr0.01_seed{seed}"


def released_copy(path, nodes, label, generator):
    """The released file next to the current one (same folder: the scripts find the repository from their own path)."""
    text = subprocess.run(["git", "show", f"{RELEASED}:{path}"], cwd=REPO, capture_output=True, check=True).stdout.decode("utf-8")
    line = 'print(f"Test nodes number: {len(target_node_list)}, incorrect: {len(target_node_list1)}")\n'
    assert text.count(line) == 1, path
    indent = "    " if generator else ""
    text = text.replace(line, line + f"{indent}target_node_list = target_node_list[:{nodes}]  # added for this check\n")
    stamp = 'time_name = datetime.now().strftime("%Y-%m-%d")' if generator else "time_name = '2025-11-20'"
    assert text.count(stamp) == 1, path
    text = text.replace(stamp, f"time_name = '{label}'  # added for this check")
    copy = (REPO / path).with_name("released_copy_" + Path(path).name)
    copy.write_text(text, encoding="utf-8")
    return copy


def run_sampled(cmd, env, log, limit_mb):
    """Run ``cmd``; sample its memory whenever another target is finished.  Returns (code, seconds, samples, peak)."""
    try:
        import psutil
    except ImportError:
        psutil = None
    samples, peak = [], 0.0
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)

        def watch():
            nonlocal peak
            handle = psutil.Process(proc.pid) if psutil else None
            done = 0
            while proc.poll() is None:
                time.sleep(0.2)
                if handle is None:
                    continue
                try:
                    rss = handle.memory_info().rss / 2 ** 20
                except Exception:
                    break
                peak = max(peak, rss)
                finished = Path(log).read_text(encoding="utf-8", errors="replace").count("Time for one example")
                if finished > done:
                    done = finished
                    samples.append((done, round(rss, 1)))
                if rss > limit_mb:
                    proc.kill()

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        code = proc.wait()
        thread.join()
    return code, time.time() - t0, samples, peak


def slope(samples):
    """Memory growth in MB per target (least squares over the second half of the run, after the warm-up)."""
    tail = samples[len(samples) // 2:]
    if len(tail) < 3:
        return None
    x, y = np.array([s[0] for s in tail], float), np.array([s[1] for s in tail], float)
    return float(np.polyfit(x, y, 1)[0])


def dense(matrix):
    return np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix)


def compare(released, fixed):
    """Number of targets whose stored result differs between the two pickles, and the fields that differ."""
    a, b = pickle.load(open(released, "rb")), pickle.load(open(fixed, "rb"))
    assert len(a) == len(b)
    different, fields = 0, set()
    for ra, rb in zip(a, b):
        da, db = ra["data"], rb["data"]
        bad = [k for k in ("success", "target_node", "new_idx", "added_edges", "removed_edges", "explanation_size",
                           "original_pred", "new_pred") if da[k] != db[k]]
        if not np.array_equal(dense(da["cf_adj"]), dense(db["cf_adj"])):
            bad.append("cf_adj")
        if not np.array_equal(da["y_new_output"].detach().numpy(), db["y_new_output"].detach().numpy()):
            bad.append("y_new_output")
        if float(da["L_plau"]) != float(db["L_plau"]):
            bad.append("L_plau")
        different += bool(bad)
        fields.update(bad)
    return len(a), different, sorted(fields)


def metric_lines(log):
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    return [line for line in text.splitlines() if line.startswith(("Num of", "Metric")) and "Time Cost" not in line]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=104)
    ap.add_argument("--limit-mb", type=float, default=5000, help="a run is stopped above this memory")
    ap.add_argument("--out", default=str(REPO / "baselines" / "memory_fix"))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    use_model(REPO / "batched" / "full_eval", "cora", args.seed)
    env = dict(base_env(), ATEX_DATA="cora", ATEX_SEED=str(args.seed), MPLBACKEND="Agg", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    memory_file = out / "memory.json"
    rows = json.loads(memory_file.read_text(encoding="utf-8")) if memory_file.exists() else []
    rows = [r for r in rows if (r["seed"], r["targets"]) == (args.seed, args.nodes)]  # finished attacks of this setting are kept
    for attack, (generator, evaluator) in ATTACKS.items():
        if any(r["attack"] == attack for r in rows):
            continue
        row = dict(attack=attack, seed=args.seed, targets=args.nodes)
        labels = {"released": f"memcheck_released_{args.nodes}n", "fixed": f"memcheck_fixed_{args.nodes}n"}
        copies = [released_copy(generator, args.nodes, labels["released"], True),
                  released_copy(evaluator, args.nodes, labels["released"], False)]
        scripts = {"released": copies, "fixed": [REPO / generator, REPO / evaluator]}
        try:
            for version in ("released", "fixed"):
                run_env = dict(env)
                if version == "fixed":
                    run_env.update(ATEX_RESULTS_DATE=labels["fixed"], ATEX_BASELINE_NODES=str(args.nodes))
                log = out / "logs" / f"{attack}_{version}_generate.log"
                code, seconds, samples, peak = run_sampled([sys.executable, str(scripts[version][0])], run_env, log, args.limit_mb)
                if code != 0:
                    raise RuntimeError(f"{attack} {version}: generating script ended with {code} (peak {peak:.0f} MB, limit "
                                       f"{args.limit_mb:.0f} MB), see {log}")
                result = REPO / PICKLE.format(label=labels[version], attack=attack, seed=args.seed)
                log2 = out / "logs" / f"{attack}_{version}_evaluate.log"
                code2, seconds2, _, peak2 = run_sampled([sys.executable, str(scripts[version][1])], run_env, log2, args.limit_mb)
                if code2 != 0:
                    raise RuntimeError(f"{attack} {version}: evaluator ended with {code2}, see {log2}")
                row[version] = dict(generate_s=round(seconds, 1), generate_peak_mb=round(peak), mb_per_target=slope(samples),
                                    samples=samples, pickle_mb=round(result.stat().st_size / 2 ** 20, 1),
                                    evaluate_peak_mb=round(peak2), metrics=metric_lines(log2), pickle=str(result))
        finally:
            for copy in copies:
                copy.unlink(missing_ok=True)
        n, different, fields = compare(row["released"]["pickle"], row["fixed"]["pickle"])
        row.update(compared=n, different_targets=different, different_fields=fields,
                   same_metrics=row["released"]["metrics"] == row["fixed"]["metrics"])
        for version in ("released", "fixed"):
            del row[version]["pickle"]
        rows.append(row)
        memory_file.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        print(f"{attack}: {different} of {n} targets differ, evaluator output identical: {row['same_metrics']}; "
              f"generating run {row['released']['generate_peak_mb']} -> {row['fixed']['generate_peak_mb']} MB peak, "
              f"result file {row['released']['pickle_mb']} -> {row['fixed']['pickle_mb']} MB", flush=True)
    (out / ".gitignore").write_text("logs/\n", encoding="utf-8")
    summarise(out)


def summarise(out, all_targets=516):
    rows = json.loads((out / "memory.json").read_text(encoding="utf-8"))
    lines = ["# Memory fix of the Nettack and GOttack baselines (Cora)", "",
             f"Released files (authors' commit `{RELEASED}`) against the files of this branch, on the first "
             f"{rows[0]['targets']} targets of seed {rows[0]['seed']}.", "",
             "| Attack | Version | Peak memory, generating run (MB) | Growth per target (MB) | Result file (MB) | "
             f"Projected for {all_targets} targets (GB) | Peak memory, evaluator (MB) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        for version in ("released", "fixed"):
            v = r[version]
            growth = v["mb_per_target"]
            first = v["samples"][0][1] if v["samples"] else None
            projected = "–" if growth is None or first is None else f"{(first + max(growth, 0) * all_targets) / 1024:.1f}"
            lines.append(f"| {r['attack']} | {version} | {v['generate_peak_mb']} | {'–' if growth is None else f'{round(growth, 1) + 0.0:.1f}'} | "
                         f"{v['pickle_mb']} | {projected} | {v['evaluate_peak_mb']} |")
    lines += ["", "Same results:", ""]
    for r in rows:
        lines.append(f"- {r['attack']}: {r['different_targets']} of {r['compared']} stored target results differ"
                     + (f" ({', '.join(r['different_fields'])})" if r["different_fields"] else "")
                     + f"; the evaluator prints {'the same' if r['same_metrics'] else 'DIFFERENT'} metrics for both versions.")
    lines += ["", "The projection is the memory after the first target plus the measured growth per target; it leaves out",
              "the pickling at the end of the run, which needs the stored results once more."]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'memory.json'} and {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
