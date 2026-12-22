"""Table 7 baselines on Cora: CF-GNNExplainer, Nettack and GOttack on the seeds of the paper.

For every seed the script puts the seed's GCN in place (the stored model that ``batched/full_eval.py`` uses,
so that all methods are evaluated on the same model and the same targets), runs the released generating
script of each baseline and then its released evaluator, and collects the five metrics the evaluator prints.
Run time and peak memory of every step are recorded.

    python baselines/run_table7.py                         # seeds 102 103 104, all three baselines
    python baselines/run_table7.py --seeds 104 --methods Nettack --nodes 20     # smoke test on 20 targets

Finished steps are kept and not repeated.  Results: ``baselines/table7/metrics.json``, ``SUMMARY.md`` and the
evaluator outputs under ``out/``.  The result pickles go to ``results/table7/`` (not under version control).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from batched.full_eval import base_env, use_model  # noqa: E402

METHODS = {  # name -> (generating script, evaluator)
    "CF-GNNExplainer": ("counterfactual_explanation_subgraph/CFExplainer_subgraph/cfexplainer_subgraph.py",
                        "evaluator_cf_gnnexplainer.py"),
    "Nettack": ("evasion_attack_subgraph/Nettack_subgraph/evasion_Nettack_sbgraph.py", "evaluator_Nettack.py"),
    "GOttack": ("evasion_attack_subgraph/GOttack_subgraph/evasion_GOttack_sbgraph.py", "evaluator_GOttack.py"),
}
# Table 7 of the paper (Cora, GCN): misclassification, fidelity, explanation size, plausibility, seconds per node
PAPER = {}
PAPER_FILE = Path(__file__).with_name("paper_table7.json")
if PAPER_FILE.exists():
    PAPER = json.loads(PAPER_FILE.read_text(encoding="utf-8"))
LABEL = "table7"


def run(cmd, env, log):
    """Run a command with its output in ``log``.  Returns (exit code, seconds, peak memory in MB or None)."""
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if hasattr(os, "wait4"):  # Linux and macOS: the peak memory of exactly this child
            _, status, usage = os.wait4(proc.pid, 0)
            code = os.waitstatus_to_exitcode(status)
            peak = usage.ru_maxrss / (1024 if sys.platform != "darwin" else 1024 * 1024)
        else:
            code, peak = proc.wait(), None
    return code, time.time() - t0, peak


def evaluate_output(text):
    def find(pattern, cast=float):
        m = re.search(pattern, text)
        if not m:
            raise ValueError(f"not found in the evaluator output: {pattern}")
        return cast(m.group(1))

    targets = find(r"Num of target nodes:\s*(\d+)", int)
    flips = find(r"Num of misclassification:\s*(\d+)", int)
    return dict(targets=targets, misclassified=flips, misclassification=flips / targets,
                fidelity=find(r"Metric 2 - Fidelity:\s*(-?[\d.]+)"),
                size=find(r"Metric 3 - Average Explanation Size:\s*([\d.]+)"),
                added=find(r"E\+:\s*([\d.]+)"), removed=find(r"E-:\s*([\d.]+)"),
                plausibility=find(r"Metric 4 - Average Plausibility:\s*([\d.]+)"),
                seconds_per_node=find(r"Metric 5 - Average Time Cost:\s*([\d.]+)"))


FOLDER = {"CF-GNNExplainer": "CFExplainer", "Nettack": "_Nettack_", "GOttack": "_GOttack_"}  # part of the result folder name


def result_file_mb(method, seed, label):
    """Size of the pickle that the generating script wrote (MB), or None."""
    files = [p for p in (REPO / "results" / label).glob("*/*/cora_cf_examples_*") if FOLDER[method] in p.parent.name
             and p.parent.name.endswith(f"-{seed}")]
    return round(files[0].stat().st_size / 2 ** 20, 1) if len(files) == 1 else None


def one(out, method, seed, nodes):
    generator, evaluator = METHODS[method]
    name = f"{method}_seed{seed}" + (f"_{nodes}n" if nodes else "")
    info_path, eval_path = out / "out" / f"{name}.info.json", out / "out" / f"{name}_eval.txt"
    if info_path.exists() and eval_path.exists():
        return json.loads(info_path.read_text(encoding="utf-8"))
    for folder in ("out", "logs"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    env = dict(base_env(), ATEX_DATA="cora", ATEX_SEED=str(seed), ATEX_RESULTS_DATE=LABEL + (f"_{nodes}n" if nodes else ""),
               MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if nodes:
        env["ATEX_BASELINE_NODES"] = str(nodes)
    use_model(REPO / "batched" / "full_eval", "cora", seed)
    code, seconds, peak = run([sys.executable, str(REPO / generator)], env, out / "logs" / f"{name}_generate.log")
    if code != 0:
        raise RuntimeError(f"{method} seed {seed}: generating script failed ({code}), see logs/{name}_generate.log")
    code2, seconds2, peak2 = run([sys.executable, str(REPO / evaluator)], env, out / "logs" / f"{name}_evaluate.log")
    text = (out / "logs" / f"{name}_evaluate.log").read_text(encoding="utf-8", errors="replace")
    if code2 != 0:
        raise RuntimeError(f"{method} seed {seed}: evaluator failed ({code2}), see logs/{name}_evaluate.log")
    kept = [line for line in text.splitlines() if line.startswith(("Test nodes", "Num of", "Metric"))]
    eval_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    info = dict(method=method, seed=seed, **evaluate_output(text), generate_s=round(seconds, 1),
                generate_peak_mb=None if peak is None else round(peak), evaluate_s=round(seconds2, 1),
                evaluate_peak_mb=None if peak2 is None else round(peak2), result_file_mb=result_file_mb(method, seed, env["ATEX_RESULTS_DATE"]))
    info_path.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return info


def mean_sd(values, digits=3):
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.{digits}f} ± {sd:.{digits}f}"


def summarise(out, rows):
    columns = [("Misclassification", "misclassification", 3), ("Fidelity", "fidelity", 3), ("Explanation size", "size", 2),
               ("Plausibility", "plausibility", 2), ("Time per node (s)", "seconds_per_node", 2)]
    lines = ["# Table 7 baselines on Cora (GCN), seeds 102, 103 and 104", "",
             "Released generating scripts and released evaluators, on the same models and targets as",
             "`batched/full_eval`. Mean ± standard deviation over the seeds; the paper's value in brackets. The times were",
             "measured on a shared machine while other jobs were running and are not comparable with the paper's.", "",
             "| Method | Seeds | Targets | " + " | ".join(c[0] for c in columns) + " | Peak memory, generate / evaluate (MB) |",
             "|---|---|---|" + "---|" * (len(columns) + 1)]
    for method in METHODS:
        sel = sorted((r for r in rows if r["method"] == method), key=lambda r: r["seed"])
        if not sel:
            continue
        cells = []
        for _, key, digits in columns:
            paper = PAPER.get(method, {}).get(key)
            cells.append(mean_sd([r[key] for r in sel], digits) + (f" [{paper:g}]" if paper is not None else ""))
        memory = "–"
        if sel[0].get("generate_peak_mb") is not None:
            memory = f"{max(r['generate_peak_mb'] for r in sel)} / {max(r['evaluate_peak_mb'] for r in sel)}"
        lines.append(f"| {method} | {', '.join(str(r['seed']) for r in sel)} | {', '.join(str(r['targets']) for r in sel)} | "
                     + " | ".join(cells) + f" | {memory} |")
    lines += ["", "Per seed:", "", "| Method | Seed | Targets | Misclassified | " + " | ".join(c[0] for c in columns[1:]) + " | Generate (min) |",
              "|---|---|---|---|" + "---|" * len(columns)]
    for r in sorted(rows, key=lambda r: (list(METHODS).index(r["method"]), r["seed"])):
        lines.append(f"| {r['method']} | {r['seed']} | {r['targets']} | {r['misclassified']} ({r['misclassification']:.3f}) | "
                     + " | ".join(f"{r[key]:.{digits}f}" for _, key, digits in columns[1:]) + f" | {r['generate_s'] / 60:.1f} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[102, 103, 104])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--nodes", type=int, default=0, help="only the first N targets (smoke test); 0 = all targets")
    ap.add_argument("--out", default=str(REPO / "baselines" / "table7"))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    for seed in args.seeds:
        for method in args.methods:
            info = one(out, method, seed, args.nodes)
            print(f"{method:16s} seed {seed}: {info['misclassified']}/{info['targets']} misclassified, fidelity {info['fidelity']:.4f}, "
                  f"size {info['size']:.2f}, plausibility {info['plausibility']:.2f}, {info['generate_s'] / 60:.1f} min, "
                  f"peak {info['generate_peak_mb']} MB", flush=True)
    (out / ".gitignore").write_text("logs/\n", encoding="utf-8")
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "out").glob("*.info.json"))
            if not re.search(r"_\d+n\.info\.json$", p.name)]
    if rows:
        (out / "metrics.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        summarise(out, rows)
        print(f"wrote {out / 'metrics.json'} and {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
