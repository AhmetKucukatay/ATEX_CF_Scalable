# ATEX-CF: Reproduction, Scaling and LF-ATEX (CS 58010 Group 6)

This repository is the group project of **Group 6, CS 58010 Scalable Learning Systems
(Sabancı University, Fall 2026)**: Mehmet Berkay Çatak, Ahmet Emre Küçükatay, Kadir Burak Tandoğan.

It builds on the authors' implementation of
**ATEX-CF: Attack-Informed Counterfactual Explanations for Graph Neural Networks**
(Zhang, Yang, Khan, Akcora, ICLR 2026, [arXiv:2602.06240](https://arxiv.org/abs/2602.06240)),
taken from [github.com/zhangyuo/ATEX_CF](https://github.com/zhangyuo/ATEX_CF), master branch, commit `9121fcf`.
All commits by Yu Zhang are the authors' code; our work is in the commits by the group members,
on the branches below. The authors' original README follows after our section.

## Branches

| Branch | Content | Author |
|---|---|---|
| `ahmet-atex-reproduction` | Reproduction scripts and evaluation fixes (Table 7, Figures 3 and 6 of the paper) | Ahmet Emre Küçükatay |
| `feature/profiling` | Per-stage and per-target profiling | Ahmet Emre Küçükatay |
| `feature/parallel-execution` | Process-parallel explainer, worker start-up fix, benchmark | Ahmet Emre Küçükatay |
| `staged-local-cf` (default) | Validity analysis, LF-ATEX, ablations, plausibility evaluation | Ahmet Emre Küçükatay |
| `feature/stagnation-aware-early-stopping` | Stagnation-aware early stopping, patience experiments and reproducible per-target benchmarking | Mehmet Berkay Çatak |
| `feature/gpu-batched-explainer` | CUDA acceleration of the batched explainer, GPU-aware batch and chunk sizing, lazy GOttack candidate generation, performance benchmarks and explanation equivalence checks | Mehmet Berkay Çatak |
| `feature/batched-explainer` | Batched explainer (`ATEX_MODE=batched`) for ATEX-CF and LF-ATEX with a fast candidate step, benchmark and equivalence check; ATEX-CF and LF-ATEX on all targets of three seeds, budgets and pruning; the paper's metrics in closed form; the attack baselines of Table 7 (Nettack, GOttack) on Cora and their memory fix (`baselines/`) | Kadir Burak Tandoğan |
| `lite-package`, `master`, `main` | The authors' original code, unchanged | Yu Zhang (authors) |

## LF-ATEX (branch `staged-local-cf`)

LF-ATEX (local-first ATEX-CF) evaluates every addition candidate exactly (it adds the candidate's
2-hop neighbourhood to the subgraph) and tries the target's 2-hop non-neighbours, ranked by common
neighbours, before GOttack's attack candidates. The loss, the budget and the pruning are unchanged.
The candidate set is selected with the environment variable `ATEX_CAND`:

| `ATEX_CAND` | Run |
|---|---|
| unset or `attack` | original ATEX-CF |
| `staged` | LF-ATEX |
| `attack_exact` | ablation A: attack candidates, exact evaluation |
| `local_only` | ablation B: local candidates only (no fallback) |
| `joint` | ablation C: local and attack candidates in one stage |
| `local` | ablation D: one stage with a link-plausibility loss (weight `ATEX_LINK`, default 0.5) |

`ATEX_NLOCAL` (default 20) sets the number of local candidates. Example (PowerShell, 50 Cora
targets, seed 104, one process):

```powershell
$env:ATEX_DATA = "cora"        # or "BA-SHAPES"
$env:ATEX_NODES = "50"
$env:ATEX_MODE = "sequential"
$env:ATEX_SEQ_THREADS = "1"
$env:ATEX_CAND = "staged"
$env:ATEX_TAG = "staged_r2"
python counterfactual_explanation_subgraph\ACExplainer_subgraph\acexplainer_subgraph.py
```

Per-target results are written to `profiling/results_<data>_50n_seed104_seq_t1_<tag>.json`.
The scripts in `analysis/` compute every number reported for this part; their outputs are in
`analysis/out/`:

| Script | Output |
|---|---|
| `paper_metrics.py` | the paper's metrics on the full graph (`paper_metrics_*.txt`) |
| `addition_reach.py` | distance, degree and weight error of added edges (`addition_reach_*.txt`) |
| `cf_edge_plausibility.py` | common neighbours, distance, class, endpoints of added edges (`edgeplaus_*.txt`) |
| `local_flip_check.py` | targets flippable by one local addition (`local_flip_check_cora.txt`) |
| `success_sets.py` | targets explained by each run (`success_sets_*.txt`) |
| `plausibility_eval.py` | calibration of the paper's plausibility score and MMD (`plaus_eval_*.txt`) |
| `plausibility_learned.py` | graph auto-encoder edge probabilities (`gae_*.txt`) |

## Batched explainer (branch `feature/batched-explainer`)

`ATEX_MODE=batched` is a third run mode next to `sequential` and `parallel`. It explains many targets per
optimisation step and returns the explanations of the sequential mode, record for record. It works with every
candidate mode that only changes the candidates and the sub-graph (`ATEX_CAND` unset, `staged`, `attack_exact`,
`local_only`, `joint`), so it runs the original ATEX-CF and LF-ATEX. `ATEX_CAND=local` (ablation D) adds a loss
term and is not supported.

What the mode does (`batched/runner.py`):

1. **Set-up with the repository's own code.** For every target the unchanged `generate_acexplainer_subgraph`
   builds the sub-graph, the candidates and the initial mask, with the per-target seed of `run_parallel_node`.
   Only `ACExplainer.explain` is replaced during this step, by a function that keeps the explainer object and
   reports "no counterfactual", so that all stages of the current `ATEX_CAND` mode are built.
2. **Optimisation and pruning in batches** (`batched/engine.py`). The targets of a batch are padded and stacked;
   the loss of a target depends only on its own mask, so one backward pass gives every target the gradient it
   would get alone. Gradient clipping, momentum, the learning-rate schedule, early stopping, the budget selection
   and pruning stay per target.
   - *Reachable block.* An edit joins the target, its neighbours and the candidates, so only these rows of the
     adjacency matrix change, and only in the columns of these nodes and their neighbours. The prediction, the
     edit count and both plausibility terms are computed on this block and not on the whole sub-graph.
   - *Batches by size.* The largest target of a batch is at most 4 times its smallest one, so that small targets
     are not padded to the size of a very large one.
   - *Shrinking.* Targets that have stopped are taken out of the running batch.
   - *Stage by stage.* With staged candidates all targets take stage 1 together, and only the targets without a
     counterfactual go on to stage 2, as in the sequential loop.
   - *Ties.* All addition entries of a mask start from one value, so the budget selection often has to choose
     among equal scores (on BA-SHAPES at the first step of every target). The engine then makes the same
     `torch.sort` call as the released code; without this, 40 of 50 BA-SHAPES explanations differed.
3. **Fast candidate step** (`batched/candidates.py`). The released GOttack step renormalises and squares the whole
   graph in each of its 20 greedy steps, for every target. The scores need only the target's row; the fast routine
   computes that row directly with the same formulas and returns the same lists in the same order
   (`batched/check_candidates.py`). Cases outside the short-cut are handed to the released routine. On all targets
   of seed 104 with the models of this benchmark (516 on Cora, 196 on BA-SHAPES) the lists are identical; the
   step takes 16 instead of 860 ms per target on Cora and 37 instead of 761 ms on BA-SHAPES, and
   2 Cora targets were handed to the released routine (`batched/benchmark/candidates_*.json`).
4. **Dense adjacency once.** `data.adj.toarray()` (49 MB on Cora) is cached and not rebuilt for every target.

The changes to existing code are the mode switch in `acexplainer_subgraph.py` (9 lines) and three lines of `config/config.py`: `ATEX_SEED`, `ATEX_KAPPA` and `ATEX_PRUNING` (0 or 1) override the seed, the budget and pruning; the defaults are unchanged.

### Running it

```powershell
$env:ATEX_DATA = "cora"         # or "BA-SHAPES"
$env:ATEX_NODES = "50"
$env:ATEX_SEQ_THREADS = "1"
$env:ATEX_MODE = "sequential"; $env:ATEX_TAG = "ref"
python counterfactual_explanation_subgraph\ACExplainer_subgraph\acexplainer_subgraph.py
$env:ATEX_MODE = "batched"; $env:ATEX_TAG = "b"
python counterfactual_explanation_subgraph\ACExplainer_subgraph\acexplainer_subgraph.py
python compare_results.py profiling\results_cora_50n_seed104_seq_t1_ref.json profiling\results_cora_50n_seed104_batched_t1_b.json
```

`compare_results.py` must print `different: 0`. Set `$env:ATEX_CAND = "staged"` for LF-ATEX. The whole benchmark
below is repeated with

```
python batched/bench.py --data cora BA-SHAPES --cand attack staged --nodes 50 --reps 3
```

which runs the sequential reference and the batched variants, compares every result file with the reference and
writes `batched/benchmark/` (`runs.json`, `SUMMARY.md`, `records/`).

| Variable | Default | Meaning |
|---|---|---|
| `ATEX_BATCH` | 64 | largest number of targets optimised together |
| `ATEX_BATCH_ELEMS` | 8e6 | cap on batch size × padded matrix entries per target |
| `ATEX_BATCH_RATIO` | 4 | largest / smallest target of a batch (0 = no limit) |
| `ATEX_BATCH_LOCAL` | 1 | 1: reachable block; 0: whole sub-graph |
| `ATEX_BATCH_SHRINK` | 1 | 1: finished targets leave the running batch |
| `ATEX_FASTCAND` | 1 | 1: fast candidate step; 0: released routine |
| `ATEX_DENSE_ONCE` | 1 | 1: dense adjacency built once |
| `ATEX_BATCH_CHUNK` | 256 | targets set up before their batches are solved (bounds the memory) |
| `ATEX_BATCH_VERBOSE` | 0 | 1: one line of statistics per batch |

### Results

Sampled targets of seed 104 (`ATEX_NODES`), budget 5, 200 explainer steps, pruning on, one PyTorch thread. The time is the
wall-clock time of the explanation phase as in the group's benchmark (from its start to the last result, without
loading the data and the model), mean ± standard deviation of three runs. All runs were made on one machine: a
shared cloud machine with 2 CPU cores, Linux, Python 3.11, PyTorch 2.2.2, no GPU. The two GCNs were trained on this
machine with `gnn_model_train.py`; trained models are not in the repository, so the sampled targets are not those of
the Windows benchmark in `profiling/` (10 of the 50 Cora targets coincide) and the times of the two benchmarks cannot
be compared. Every batched run is compared with a sequential run on the same machine and model.

| Data | Candidates | Targets | Sequential (s) | Batched (s) | Speed-up | Records that differ |
|---|---|---|---|---|---|---|
| cora | original ATEX-CF | 50 | 210.2 ± 15.6 | 3.95 ± 0.36 | 53× | 0 |
| cora | LF-ATEX (`staged`) | 50 | 511.0 (one run) | 8.28 ± 0.50 | 62× | 0 |
| BA-SHAPES | original ATEX-CF | 50 | 76.8 ± 2.4 | 4.11 ± 0.61 | 19× | 0 |
| BA-SHAPES | LF-ATEX (`staged`) | 50 | 134.1 (one run) | 5.65 ± 0.68 | 24× | 0 |
| cora | original ATEX-CF | 150 | 371.0 (one run) | 15.48 ± 0.96 | 24× | 0 |
| BA-SHAPES | original ATEX-CF | 196 | 292.0 (one run) | 10.40 ± 1.01 | 28× | 0 |
| BA-SHAPES | LF-ATEX (`staged`) | 196 | 627.1 (one run) | 21.07 ± 0.96 | 30× | 0 |
| cora | original ATEX-CF | 516 (all targets) | 1438.7 (one run) | 38.1 (one run) | 38× | 0 |

In all 104 batched runs of this benchmark and of the further settings below (6,522 target records over all variants, settings and repetitions) no
record differs from the sequential reference in success, explanation size, predictions, added edges, removed edges or
number of optimisation steps. Sequentially, LF-ATEX takes 2.4 (Cora) and
1.7 (BA-SHAPES) times as long as ATEX-CF on the 50 targets; in the batched mode LF-ATEX is 25
and 14 times faster than sequential ATEX-CF. The speed-up depends on the sample: the 50 Cora targets
contain a few very expensive ones, which the sequential mode pays in full. The candidate routine is compiled by Numba
on its first call on a machine (about 10 s here, cached afterwards); this one-off cost is not in the table.

Ablations of the batched mode on the original candidates (one thing changed at a time; these are ablations of
our speed method, not of ATEX-CF):

| Variant (`batched/bench.py --variants`) | Cora (s) | Speed-up | BA-SHAPES (s) | Speed-up |
|---|---|---|---|---|
| full method (`batched`) | 3.95 ± 0.36 | 53.2× | 4.11 ± 0.61 | 18.7× |
| finished targets stay in their batch (`no_shrink`) | 4.40 ± 0.54 | 47.8× | 5.33 ± 0.71 | 14.4× |
| dense adjacency rebuilt for every target (`no_dense_once`) | 4.97 ± 0.28 | 42.3× | 4.30 ± 0.20 | 17.9× |
| batches of mixed sizes (`no_ratio`) | 29.74 ± 0.73 | 7.1× | 3.54 ± 0.37 | 21.7× |
| whole sub-graph instead of the reachable block (`dense`) | 34.37 ± 0.76 | 6.1× | 15.09 ± 0.54 | 5.1× |
| released candidate routine (`released_cand`) | 47.08 ± 4.08 | 4.5× | 37.68 ± 1.93 | 2.0× |
| one target per batch (`b1`) | 10.89 ± 0.91 | 19.3× | 6.62 ± 1.67 | 11.6× |
| at most 8 targets per batch (`b8`) | 4.91 ± 0.31 | 42.8× | 4.37 ± 0.64 | 17.6× |
| at most 32 targets per batch (`b32`) | 3.94 ± 0.17 | 53.4× | 3.35 ± 0.14 | 22.9× |
| at most 128 targets per batch (`b128`) | 3.89 ± 0.66 | 54.1× | 3.88 ± 0.15 | 19.8× |
| two threads (`t2`) | 3.95 ± 0.34 | 53.3× | 3.88 ± 0.47 | 19.8× |

Three parts carry the result. With the released candidate routine the candidate step alone takes about 0.9 s (Cora)
and 0.7 s (BA-SHAPES) per target. Without the reachable block the optimisation works on whole sub-graphs. Without
size-aware batches one Cora target with a block of 189 × 458 entries sets the padding for all others; on BA-SHAPES
the targets are similar in size and the rule has no effect. One target per batch is still 19 (Cora) and 12
(BA-SHAPES) times faster than the sequential mode, so most of the gain comes from removing repeated work and the rest
from batching. Shrinking, the dense-once cache and a second thread change little: a batch runs until its last target
stops, and for small batches a step has a fixed cost of about 2 ms, so the time follows the number of batches and
steps rather than their size.

### All targets of three seeds (`batched/full_eval.py`)

The sequential mode needs hours for the targets of one seed, so the group's comparison of ATEX-CF with LF-ATEX on all targets rests on seed 104. `batched/full_eval.py` repeats it in the batched mode for the seeds 102, 103 and 104 of the paper. For every seed it trains the GCN of the seed (the model path of the repository has no seed in it, so the models are kept under `batched/full_eval/models/` and the model of the seed is copied to that path before its runs), explains every target that the code selects for the seed, once with the original candidates and once with the staged candidates, and evaluates every explanation on the full graph.

```
python batched/full_eval.py --data cora BA-SHAPES --seeds 102 103 104
```

Budget 5, pruning on, 200 explainer steps; mean ± standard deviation over the three seeds. *Recorded*: the explainer reports a counterfactual, which it checks on its sub-graph. *Full graph*: the prediction of the target changes when the recorded edits are applied to the full graph; as in the paper's evaluator this counts every target, also one whose record says that no counterfactual was found. *Recorded and holds*: a recorded counterfactual that also changes the prediction on the full graph.

| | Cora: ATEX-CF | Cora: LF-ATEX | BA-SHAPES: ATEX-CF | BA-SHAPES: LF-ATEX |
|---|---|---|---|---|
| Targets of seed 102, 103, 104 | 533, 506, 516 | same targets | 171, 198, 196 | same targets |
| Misclassification as recorded (on the sub-graph) | 0.725 ± 0.014 | 0.767 ± 0.015 | 0.830 ± 0.072 | 0.901 ± 0.017 |
| Misclassification on the full graph | 0.595 ± 0.006 | 0.767 ± 0.015 | 0.523 ± 0.049 | 0.901 ± 0.017 |
| Recorded and holds on the full graph (share of targets) | 0.595 ± 0.006 | 0.767 ± 0.015 | 0.475 ± 0.023 | 0.901 ± 0.017 |
| Recorded counterfactuals without a flip on the full graph, per seed | 67.0 ± 8.2 | 0.0 ± 0.0 | 67.3 ± 14.6 | 0.0 ± 0.0 |
| Fidelity (full graph) | 0.200 ± 0.006 | 0.208 ± 0.003 | 0.158 ± 0.089 | 0.323 ± 0.097 |
| Explanation size (edits) | 1.68 ± 0.06 | 1.83 ± 0.09 | 1.71 ± 0.60 | 1.35 ± 0.11 |
| Added / removed edges per explanation | 0.70 / 0.98 | 0.50 / 1.32 | 1.59 / 0.12 | 1.14 / 0.20 |
| Plausibility score of the paper (released code) | 0.610 ± 0.017 | 0.622 ± 0.012 | 0.648 ± 0.079 | 0.678 ± 0.043 |
| GAE probability of the added edges | 0.478 ± 0.006 | 0.612 ± 0.008 | 0.534 ± 0.038 | 0.736 ± 0.072 |
| Share of added edges without a common neighbour | 1.000 ± 0.000 | 0.511 ± 0.027 | 1.000 ± 0.000 | 0.152 ± 0.202 |
| Wall-clock time of the batched run (s) | 37.3 ± 1.9 | 71.7 ± 8.0 | 14.2 ± 0.7 | 29.3 ± 7.9 |

- **The result of seed 104 holds on all three seeds.** On the full graph LF-ATEX changes more predictions than ATEX-CF in every seed of both data sets (ATEX-CF → LF-ATEX; Cora: seed 102: 0.598 → 0.784; seed 103: 0.589 → 0.755; seed 104: 0.599 → 0.762; BA-SHAPES: seed 102: 0.579 → 0.901; seed 103: 0.500 → 0.884; seed 104: 0.490 → 0.918).
- **Recorded and full-graph rates.** ATEX-CF records 0.725 (Cora) and 0.830 (BA-SHAPES) on its sub-graphs; evaluated on the full graph the rates are 0.595 and 0.523. Per seed 76, 65, 60 (Cora) and 51, 72, 79 (BA-SHAPES) of its recorded counterfactuals do not change the prediction on the full graph, and every one of them contains an added edge. For LF-ATEX this number is 0 in all six runs, so its recorded and full-graph rates coincide. On BA-SHAPES the edits of some targets that ATEX-CF records as failed change the prediction on the full graph (22, 1, 2 per seed; none on Cora), which is why its full-graph rate there (0.523) is above the share of recorded counterfactuals that hold (0.475).
- **Added edges.** The graph auto-encoder of `analysis/plausibility_learned.py` gives the added edges of LF-ATEX a higher probability on both data sets (reference values on Cora: held-out real edges 0.827 ± 0.015, random non-edges 0.499 ± 0.007; on BA-SHAPES 0.713 ± 0.015 and 0.490 ± 0.008). Every added edge of ATEX-CF joins two nodes without a common neighbour.
- **Agreement with the sequential runs of seed 104.** The group's sequential runs on all targets of seed 104 were made on another machine with its own trained model (`analysis/out/paper_metrics_*_all.txt`): 0.595 and 0.756 on Cora, 0.492 and 0.910 on BA-SHAPES (ATEX-CF and LF-ATEX on the full graph). The batched runs of seed 104 here give 0.599 and 0.762, and 0.490 and 0.918.
- **Cost.** The 12 runs explain 4,240 targets in 7.6 minutes of explanation time, on one thread and with no other job on the machine.

### Budgets and pruning on three seeds

The paper's budget figure (Figure 3) and pruning ablation (Figure 6) were reproduced on seed 104 of Cora with the sequential code. The same runs on all targets of the three seeds, both data sets and both methods (budgets 1, 3, 5, 7, 10, 15; budget 5 also without pruning):

```
python batched/full_eval.py --data cora BA-SHAPES --seeds 102 103 104 --sweep 1 3 7 10 15 --no-pruning
```

Cora (mean ± standard deviation over the seeds; for LF-ATEX the recorded rate, the rate on the full graph and the share that holds coincide in every run):

| Budget | Pruning | ATEX-CF recorded | ATEX-CF full graph | ATEX-CF recorded and holds | ATEX-CF size | LF-ATEX | LF-ATEX size |
|---|---|---|---|---|---|---|---|
| 1 | on | 0.479 ± 0.027 | 0.422 ± 0.010 | 0.422 ± 0.010 | 1.00 ± 0.00 | 0.473 ± 0.021 | 1.00 ± 0.00 |
| 3 | on | 0.671 ± 0.020 | 0.547 ± 0.013 | 0.547 ± 0.013 | 1.42 ± 0.02 | 0.699 ± 0.025 | 1.52 ± 0.03 |
| 5 | on | 0.725 ± 0.014 | 0.595 ± 0.006 | 0.595 ± 0.006 | 1.68 ± 0.06 | 0.767 ± 0.015 | 1.83 ± 0.09 |
| 7 | on | 0.743 ± 0.010 | 0.609 ± 0.002 | 0.609 ± 0.002 | 1.81 ± 0.10 | 0.789 ± 0.015 | 1.97 ± 0.09 |
| 10 | on | 0.750 ± 0.008 | 0.613 ± 0.003 | 0.613 ± 0.003 | 1.86 ± 0.12 | 0.795 ± 0.012 | 2.03 ± 0.13 |
| 15 | on | 0.750 ± 0.008 | 0.613 ± 0.003 | 0.613 ± 0.003 | 1.88 ± 0.13 | 0.797 ± 0.011 | 2.05 ± 0.14 |
| 5 | off | 0.725 ± 0.014 | 0.658 ± 0.002 | 0.658 ± 0.002 | 2.01 ± 0.07 | 0.767 ± 0.015 | 2.18 ± 0.07 |

BA-SHAPES (mean ± standard deviation over the seeds; for LF-ATEX the recorded rate, the rate on the full graph and the share that holds coincide in every run):

| Budget | Pruning | ATEX-CF recorded | ATEX-CF full graph | ATEX-CF recorded and holds | ATEX-CF size | LF-ATEX | LF-ATEX size |
|---|---|---|---|---|---|---|---|
| 1 | on | 0.694 ± 0.084 | 0.592 ± 0.049 | 0.583 ± 0.055 | 1.00 ± 0.00 | 0.811 ± 0.045 | 1.00 ± 0.00 |
| 3 | on | 0.756 ± 0.103 | 0.582 ± 0.152 | 0.501 ± 0.075 | 1.31 ± 0.05 | 0.882 ± 0.019 | 1.20 ± 0.07 |
| 5 | on | 0.830 ± 0.072 | 0.523 ± 0.049 | 0.475 ± 0.023 | 1.71 ± 0.60 | 0.901 ± 0.017 | 1.35 ± 0.11 |
| 7 | on | 0.834 ± 0.070 | 0.525 ± 0.062 | 0.473 ± 0.020 | 1.73 ± 0.59 | 0.911 ± 0.024 | 1.44 ± 0.19 |
| 10 | on | 0.832 ± 0.075 | 0.532 ± 0.080 | 0.463 ± 0.026 | 1.72 ± 0.60 | 0.920 ± 0.040 | 1.55 ± 0.36 |
| 15 | on | 0.833 ± 0.077 | 0.536 ± 0.100 | 0.454 ± 0.026 | 1.73 ± 0.60 | 0.936 ± 0.061 | 1.73 ± 0.69 |
| 5 | off | 0.830 ± 0.072 | 0.551 ± 0.116 | 0.503 ± 0.167 | 4.42 ± 0.33 | 0.901 ± 0.017 | 3.40 ± 0.24 |

![Recorded and valid counterfactuals against the budget, three seeds](batched/full_eval/budget_three_seeds.svg)

*Share of targets against the budget; mean over the seeds, bars: standard deviation (`python batched/plot_budget.py`).*

Three things hold in every seed:

- **LF-ATEX is ahead at every budget.** On the full graph it changes more predictions than ATEX-CF in 36 of the 36 combinations of data set, seed and budget, and in none of its 42 runs does a recorded counterfactual fail on the full graph.
- **A larger budget adds counterfactuals to ATEX-CF that do not hold.** On Cora its recorded rate rises from 0.48 at budget 1 to 0.75 at budget 15 (the paper's Figure 3: 0.46 and 0.76) and its rate on the full graph from 0.42 to 0.61; the number of recorded counterfactuals without a flip on the full graph grows in every seed (43, 25, 22 at budget 1; 79, 70, 65 at budget 15). On BA-SHAPES the recorded rate rises between budget 1 and 5 in every seed (0.694 → 0.830 on average), while the share of targets whose recorded counterfactual holds on the full graph falls in every seed (0.583 → 0.475 on average).
- **Pruning on the sub-graph costs ATEX-CF validity on Cora.** Pruning shortens its explanations from 2.01 to 1.68 edits and leaves the recorded rate unchanged (an edit stays whenever its removal would undo the flip on the sub-graph). On the full graph 0.658 of the targets have a recorded counterfactual that holds without pruning and 0.595 with it, and the order is the same in every seed (0.660 and 0.598; 0.656 and 0.589; 0.657 and 0.599): pruning tests each removal on the sub-graph, and the number of recorded counterfactuals that fail on the full graph is 43, 31, 30 without pruning and 76, 65, 60 with it. LF-ATEX loses 0.35 edits per explanation to pruning and no counterfactual. On BA-SHAPES pruning shortens the explanations from 4.4 to 1.7 edits (ATEX-CF) and from 3.4 to 1.3 (LF-ATEX); its effect on the validity of ATEX-CF differs between the seeds there (0.339 without and 0.450 with pruning; 0.495 without and 0.495 with pruning; 0.673 without and 0.480 with pruning).

All 84 runs of this section and the previous one explain 29,680 targets. The runs with other budgets and without pruning shared the machine with other jobs, so their times are not reported.

### The paper's metrics on the full graph in closed form (`batched/fast_metrics.py`)

`analysis/paper_metrics.py` applies the edits of an explanation to the dense adjacency matrix, runs the GCN on the full graph and calls the paper's plausibility functions, which multiply two N × N matrices twice per explanation. On Cora this takes minutes for the targets of one seed. The same numbers follow from the neighbourhood of the target: the output of a 2-layer GCN at the target needs the rows of the target and of its neighbours; `compute_deg_diff` uses the total of the adjacency matrix, which changes by two per edit; and `clustering_coefficient`, as coded, depends on the degree of a node only (the diagonal of A² of a symmetric 0/1 matrix is the degree), so `compute_motif_viol` needs the nodes whose degree changes. `batched/fast_metrics.py` computes the metrics this way; `--check` runs the group's script as well and compares every printed value.

| Data | Pairs of result files compared | Printed values | Values that differ |
|---|---|---|---|
| Cora | 2 | 40 | 0 |
| BA-SHAPES | 21 | 420 | 0 |

For the two result files of seed 102 on Cora (1,066 explanations) the group's script took 16.5 minutes, measured while other jobs were running on the machine; the closed form takes 1.4 s. Over all 84 result files of the evaluation (29,680 explanations) the closed form takes 52 s. It covers the 2-layer GCN and a symmetric 0/1 adjacency matrix without self-loops, which it checks when it loads the data; the corrected plausibility terms that `analysis/paper_metrics.py` also prints are not part of it.

### The batched mode in the other settings

The full evaluation uses budgets, a pruning setting and seeds that the benchmark above does not cover, so the batched mode was compared with the sequential mode there as well (sampled targets, both data sets, original and staged candidates, same fields as `compare_results.py`):

| Setting | Runs compared | Target records | Records that differ |
|---|---|---|---|
| seed 102, budget 5, pruning on | 4 | 120 | 0 |
| seed 104, budget 1, pruning on | 4 | 120 | 0 |
| seed 104, budget 5, pruning off | 4 | 120 | 0 |
| seed 104, budget 15, pruning on | 4 | 120 | 0 |

```
$env:ATEX_KAPPA = "15"      # ATEX_KAPPA, ATEX_PRUNING (0/1) and ATEX_SEED override config/config.py
python batched/bench.py --data cora BA-SHAPES --cand attack staged --nodes 30 --reps 1
```

On all 516 Cora targets of seed 104 with the original candidates the sequential mode takes 24.0 minutes and the batched mode 38.1 s (38 times faster, one run each); 0 of the 516 records differ.

### Limits

- **Hardware.** The benchmarks in this section were conducted on a CPU-only
  machine. A separate CUDA implementation was subsequently evaluated on
  an NVIDIA TITAN X (Pascal) on Nebula. See
  [GPU acceleration and lazy candidate generation](#gpu-acceleration-and-lazy-candidate-generation).
- **Scope of the equivalence check.** GCN only. The batched mode is compared with the sequential mode on seed 104 with budget 5 and pruning (50 to 196 sampled targets, and all 516 Cora targets with the original candidates) and, on 30 targets each, in 4 further settings (seed 102; budget 1; no pruning; budget 15). The evaluation of all targets on three seeds has no sequential counterpart, which would take hours; it rests on these checks.
- **Timings.** The machine is shared: single timings vary by about 15%. The benchmark reports three repetitions, with single runs where it says so; the runs of the full evaluation are single runs. The two Cora runs of seed 103 were repeated and gave the same records.
- **Same machine, same model.** The explanations are compared with the sequential mode of the machine and model of
  this benchmark. On another machine the two commands above repeat the check.
- **Linux only so far.** The group's benchmark machine runs Windows; the batched mode has not been run there. The fast
  candidate step switches itself off, and the released routine is used, whenever its bit-for-bit preconditions do not
  hold, so the candidates stay those of the released code, but the speed on Windows is not measured.
- **Identical results are an empirical finding.** They rest on equal outcomes of discrete decisions (threshold
  crossings, the budget selection, the pruning order) under floating-point arithmetic. Ties are handled explicitly;
  no other mismatch occurred in the runs listed here.
- **Per-target times.** In the batched mode a target has no time interval of its own: `start_s` and `end_s` of a record span the wait from its set-up to the end of its batch. The per-target time that `analysis/paper_metrics.py` prints does not apply to batched records; the wall-clock time of the run does.
- **One model path.** The scripts load the model from a path without the seed. `batched/full_eval.py` and `baselines/run_table7.py` copy the model of the seed to that path, so runs for different seeds of one data set must not overlap in time within one copy of the repository.
- **Next step.** The batched mode is bound by the fixed cost per optimisation step and, on larger samples, by the
  candidate step; merging the remaining targets of different batches while they run (continuous batching) and a
  cheaper candidate step are open.

### Files

| Path | Content |
|---|---|
| `batched/engine.py` | batched optimisation, budget selection, pruning; reachable block; shrinking |
| `batched/candidates.py` | fast candidate step |
| `batched/runner.py` | the `ATEX_MODE=batched` run: set-up, stage-wise batches, records |
| `batched/bench.py` | benchmark and equivalence check against the sequential mode |
| `batched/check_candidates.py`, `batched/harness.py` | candidate lists of the fast and the released routine, target by target |
| `batched/benchmark/` | `runs.json` (every run), `SUMMARY.md`, `records/` (result files of the runs), `candidates_*.json` (candidate check) |
| `batched/full_eval.py` | all targets of several seeds, budgets and pruning, with the metrics on the full graph |
| `batched/fast_metrics.py` | the paper's metrics on the full graph in closed form, with a check against `analysis/paper_metrics.py` |
| `batched/plot_budget.py` | the figure of the budget runs (`batched/full_eval/budget_three_seeds.svg` and `.pdf`; `--narrow` for one text column) |
| `batched/full_eval/` | `metrics.json` (one row per run), `SUMMARY.md`, `fast_metrics_check.json`, `records/` (result files), `out/` (outputs of the metric scripts), `models/` (the six trained GCNs and their test accuracies) |
| `baselines/run_table7.py`, `baselines/table7/` | Table 7 baselines on Cora: driver, evaluator outputs, `metrics.json`, `SUMMARY.md` |
| `baselines/check_memory_fix.py`, `baselines/memory_fix/` | released against fixed attack baselines: memory per target and equality of the results |
## Stagnation-aware early stopping

Branch: `feature/stagnation-aware-early-stopping`  
Author: Mehmet Berkay Çatak

Some targets exhaust the optimisation budget without finding a
counterfactual explanation. We introduced an optional stopping criterion
that terminates unsuccessful optimisation runs when the discrete
edge-edit matrix remains unchanged for a predefined number of
consecutive iterations.

The criterion is applied only when no successful counterfactual has
been found and the minimum number of epochs has been reached.
The original stopping behaviour remains the default.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `W7_ENABLED` | 0 | Enable stagnation-aware early stopping |
| `W7_PATIENCE` | 20 | Number of consecutive unchanged iterations |
| `W7_MIN_EPOCHS` | 40 | Minimum number of epochs before termination |
| `ATEX_NODES` | 50 | Number of target nodes |
| `ATEX_SEED` | 104 | Random seed |
| `ATEX_THREADS` | 1 | Number of CPU threads |

### Running it

Run from the repository root using the early-stopping branch.

```bash
export ATEX_DATASET=cora
export ATEX_SEED=104
export ATEX_NODES=50
export ATEX_THREADS=1

SCRIPT=counterfactual_explanation_subgraph/ACExplainer_subgraph/acexplainer_subgraph.py
```

Train the model if the seed-104 checkpoint is missing.

```bash
python gnn_model_train.py
```

Run the original sequential baseline.

```bash
W7_ENABLED=0 ATEX_RUN=baseline python "$SCRIPT"
```

Run the patience experiments.

```bash
for patience in 20 80 120
do
    W7_ENABLED=1 \
    W7_MIN_EPOCHS=40 \
    W7_PATIENCE="$patience" \
    ATEX_RUN="w7_p${patience}" \
    python "$SCRIPT"
done
```

### Results

Cora, 50 targets, seed 104, edit budget 5, sequential CPU execution,
one run per configuration. Speed-ups are relative to the original
sequential baseline (Report, Appendix I, Table XIV).

| Configuration | Wall time (s) | Speed-up | Successful explanations | Success rate |
|---|---:|---:|---:|---:|
| Baseline | 49.46 | 1.00× | 39/50 | 78% |
| Patience 20 | 34.34 | 1.44× | 26/50 | 52% |
| Patience 80 | 42.28 | 1.17× | 36/50 | 72% |
| Patience 120 | 45.95 | 1.08× | 38/50 | 76% |

A patience interval of 20 reduced execution time by 30.6% but lost
13 of the 39 successful explanations. Increasing patience to 120
retained 38 of the 39 successful explanations while achieving a
1.08× speed-up.

Given this trade-off between execution time and explanation quality,
stagnation-aware early stopping was disabled in the subsequent GPU
experiments.

### Output files

Each execution writes its results under
`results/benchmark/cora/seed_104/<run_name>/`.

| File | Content |
|---|---|
| `summary.csv` | Aggregate runtime, success rate and explanation metrics |
| `per_node.csv` | Per-target runtime, optimisation steps, stopping reason and explanation metrics |

## GPU acceleration and lazy candidate generation

Branch: `feature/gpu-batched-explainer`  
Author: Mehmet Berkay Çatak

We extended the CPU batched explainer with CUDA execution and
investigated how batch formation and candidate generation affect
end-to-end performance.

The implementation introduces three optimisations:

1. **CUDA acceleration.** Batched mask optimisation runs on the GPU,
   while subgraph construction, candidate generation and final pruning
   remain on the CPU.
2. **GPU-aware batching.** Larger batches and chunks reduce workload
   fragmentation. Dynamic shrinking and the batch size-ratio restriction
   are disabled in the optimised configuration.
3. **Lazy candidate generation.** LF-ATEX initially constructs only
   the local stage. GOttack candidates and second-stage subgraphs are
   generated exclusively for targets that fail the local stage.
   Per-target PyTorch and NumPy random states are preserved to maintain
   the original mask initialisation.

### Experimental setup

| Parameter | Value |
|---|---|
| Machine | Nebula |
| GPU | NVIDIA TITAN X (Pascal), 12 GB |
| Dataset | Cora |
| Model | 2-layer GCN |
| Candidate strategy | LF-ATEX (`staged`) |
| Targets | 516 |
| Seed | 104 |
| Edit budget | 5 |
| Pruning | Enabled |
| CPU threads | 1 |
| Stagnation-aware early stopping | Disabled |
| Warm-up runs | 1 per configuration |
| Timing statistic | Median |

Wall-clock time includes candidate generation, setup, optimisation,
discretisation and pruning. Data and model loading are excluded.
CUDA is synchronised before and after each timed execution.

### Running it

Run from the repository root using the GPU branch and a CUDA-enabled
PyTorch environment.

Check CUDA availability.

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Run the CPU batched baseline.

```bash
python lazy/bench.py \
    --device cpu \
    --data cora \
    --cand staged \
    --nodes 0 \
    --batch 64 \
    --chunk 256 \
    --ratio 4 \
    --max-elems 8000000 \
    --shrink 1 \
    --lazy 0 \
    --reps 3 \
    --out runs/full_cpu
```

Run the GPU batch-size sweep.

```bash
for batch in 32 64 128 256
do
    python lazy/bench.py \
        --device cuda \
        --data cora \
        --cand staged \
        --nodes 0 \
        --batch "$batch" \
        --chunk 256 \
        --ratio 0 \
        --max-elems 8000000 \
        --shrink 0 \
        --lazy 0 \
        --reps 3 \
        --out "runs/full_gpu_b${batch}"
done
```

Run the larger chunk experiments.

```bash
for batch in 256 384 516
do
    python lazy/bench.py \
        --device cuda \
        --data cora \
        --cand staged \
        --nodes 0 \
        --batch "$batch" \
        --chunk 516 \
        --ratio 0 \
        --max-elems 16000000 \
        --shrink 0 \
        --lazy 0 \
        --reps 3 \
        --out "runs/full_gpu_b${batch}_c516"
done
```

These commands reproduce the sweep using the updated benchmark
driver. Use fresh output directories for repeated experiments.

### Batch and chunk sizing results

All configurations use eager candidate generation. Median of three
runs after one warm-up. Speed-ups are relative to the CPU batched
LF-ATEX baseline on Nebula (Report, Appendix I, Table XV).

| Device | Batch | Chunk | Wall (s) | Optimise (s) | Speed-up |
|---|---:|---:|---:|---:|---:|
| CPU | 64 | 256 | 69.80 | 48.14 | 1.00× |
| GPU | 32 | 256 | 97.68 | 72.43 | 0.71× |
| GPU | 64 | 256 | 61.30 | 37.26 | 1.14× |
| GPU | 128 | 256 | 57.69 | 33.13 | 1.21× |
| GPU | 256 | 256 | 54.30 | 29.77 | 1.29× |
| GPU | 256 | 516 | 38.74 | 14.88 | 1.80× |
| GPU | 384 | 516 | 41.13 | 16.26 | 1.70× |
| GPU | 516 | 516 | **37.61** | **13.39** | **1.86×** |

Small GPU batches initially increased execution time. Increasing the
batch limit from 32 to 256 reduced wall time from 97.68 to 54.30 s.
At a batch limit of 256, processing all targets in a single chunk
reduced the number of batches from nine to five.

The fastest configuration used a batch and chunk limit of 516.
A cap of 16 million padded matrix entries resulted in four batches
across the two stages.

### Lazy candidate generation

Run the eager and lazy GPU implementations under identical
configurations.

```bash
bash lazy/run.sh 0 5
```

The first argument selects all targets and the second specifies
five measured repetitions per configuration.

Median of five runs after one warm-up (Report, Appendix I, Table XVI).

| Metric | GPU Eager | GPU Lazy |
|---|---:|---:|
| Total targets | 516 | 516 |
| GOttack candidate calls | 516 | 204 |
| Second-stage targets | 204 | 204 |
| Successful explanations | 392 | 392 |
| Candidate generation (s) | 11.569 | 4.067 |
| Total setup (s) | 18.985 | 9.210 |
| Optimisation (s) | 15.950 | 15.897 |
| Discretisation and pruning (s) | 3.875 | 4.554 |
| Wall time (s) | 40.270 | **31.103** |
| Throughput (targets/s) | 12.81 | **16.59** |
| Peak GPU memory (MiB) | 863.96 | 863.96 |
| Speed-up over eager | 1.00× | **1.295×** |

Candidate generation is included in setup time. The batch-size
sweep and lazy-generation comparison use separate benchmark runs.

The local stage successfully explained 312 of 516 targets.
Deferring GOttack candidate generation eliminated 60.5% of
candidate calls and reduced candidate generation time by 64.8%.
The fallback stage produced another 80 successful explanations.

### Overall performance

| Comparison | Baseline (s) | Optimised (s) | Speed-up |
|---|---:|---:|---:|
| CPU batched vs GPU lazy, wall time | 69.8026 | 31.1032 | **2.244×** |
| CPU batched vs GPU lazy, optimisation | 48.1393 | 15.8968 | **3.028×** |
| GPU eager vs GPU lazy, wall time | 40.2701 | 31.1032 | **1.295×** |

The final implementation reduced end-to-end execution time by
55.4% over the CPU batched baseline on the same machine.
The overall speed-up includes CUDA acceleration, batch and chunk
tuning, and lazy candidate generation.

### Explanation equivalence

The eager and lazy GPU implementations produced identical target
records across all ten measured runs. Initial masks and candidate
layouts also matched during warm-up.

To compare the CPU batched baseline with the final GPU implementation,
use the results directory printed by `lazy/run.sh`.

```bash
python kit/compare.py \
    runs/full_cpu \
    runs/lazy_n0_XXXXXX/lazy
```

Replace `XXXXXX` with the generated directory suffix.

| Compared field | Targets that differ (CPU vs GPU lazy) |
|---|---:|
| Success | 0 |
| Original prediction | 0 |
| New prediction | 0 |
| Added edges | 0 |
| Removed edges | 0 |
| Explanation size | 0 |
| Selected stage | 0 |
| Optimisation epochs | 1 |

All 516 targets produced identical explanations on Nebula.
Only the number of optimisation epochs differed for target 1142,
consistently across all five GPU repetitions.

Both CPU and GPU execution on Nebula produced 392 successful
explanations. The archived CPU evaluation on a different machine
reported 393. The cause of this discrepancy remains unresolved.

### Files

| Path | Content |
|---|---|
| `batched/engine.py` | CUDA-enabled batched mask optimisation |
| `batched/runner.py` | Batch construction and lazy stage scheduling |
| `kit/measure.py` | CPU and GPU benchmark driver |
| `kit/compare.py` | Runtime and per-target equivalence comparison |
| `lazy/bench.py` | Configurable eager and lazy benchmark driver |
| `lazy/check.py` | Initialisation and explanation equivalence checks |
| `lazy/run.sh` | Automated eager versus lazy GPU benchmark |
| `runs/<experiment>/config.json` | Experimental configuration |
| `runs/<experiment>/times.csv` | Per-run timing measurements |
| `runs/<experiment>/medians.json` | Median benchmark results |
| `runs/<experiment>/run*.json` | Per-target explanation records |
| `runs/<experiment>/stages*.json` | Per-stage timing and batch statistics |

## Table 7 baselines and the memory fix (folder `baselines/`)

**Memory.** The released scripts of the two attack baselines (`evasion_Nettack_sbgraph.py`, `evasion_GOttack_sbgraph.py`) keep, for every target, the dense N × N adjacency matrix of the edited graph and an output tensor with its whole autograd graph, and write all of it into one pickle at the end; the two evaluators add up fidelity terms that keep the autograd graph of every forward pass. On Cora (2,485 nodes) the memory therefore grows with every target. In this branch the edited graph is stored in sparse form (the evaluators already call `.toarray()` on it), the forward pass of the generating scripts runs without gradients, and the evaluators switch gradients off. `baselines/check_memory_fix.py` takes the released files from the authors' commit `9121fcf`, runs them and the files of this branch on the same first targets of seed 104, samples the memory after every target and compares the stored results and the evaluator outputs:

| Attack | Version | Peak memory of the generating run (MB) | Growth per target (MB) | Result file (MB) | Projected memory for the 516 targets of the seed (GB) |
|---|---|---|---|---|---|
| Nettack | released | 2,645 | 52.4 | 567.0 | 27.5 |
| Nettack | fixed | 1,146 | 0.2 | 3.7 | 1.1 |
| GOttack | released | 2,544 | 51.5 | 567.0 | 26.9 |
| GOttack | fixed | 1,027 | 0.0 | 3.7 | 1.0 |

On the 24 targets of the check the stored results of the two versions are equal target by target (success, edits, predictions, edited graph, output, plausibility loss) and the evaluators print the same metrics for both attacks (`baselines/memory_fix/`). The projection is the memory after the first target plus the measured growth per target.
The complete runs with the fixed scripts (6 runs over all targets of a seed, 506 to 533 targets) peak at 1,327 MB in the generating script and 1,110 MB in the evaluator, and their result files have 78 to 82 MB; the released version writes 23.6 MB per target, which is about 12 GB for 533 targets.

**Baselines.** `baselines/run_table7.py` runs the baselines of the paper's Table 7 on Cora with the released generating scripts and evaluators, for the seeds of the paper and on the models of the full evaluation above (`batched/full_eval/models/`), so that all methods are evaluated on the same model and the same targets. Mean ± standard deviation over the seeds, the paper's value in brackets:

```
python baselines/run_table7.py --seeds 102 103 104
```

| Method | Seeds | Misclassification | Fidelity | Explanation size | Plausibility | Peak memory, generating run (MB) |
|---|---|---|---|---|---|---|
| Nettack | 102, 103, 104 | 0.536 ± 0.009 [0.53] | 0.144 ± 0.007 [0.1484] | 5.00 ± 0.00 [5.00] | 0.14 ± 0.03 [0.13] | 1,327 |
| GOttack | 102, 103, 104 | 0.529 ± 0.022 [0.53] | 0.134 ± 0.016 [0.1466] | 5.00 ± 0.00 [5.00] | 0.15 ± 0.03 [0.10] | 1,232 |

The two attacks are evaluated on the full graph by their evaluators, as are ATEX-CF and LF-ATEX in the full evaluation above. On the same models and targets the share of targets whose prediction changes is 0.536 for Nettack and 0.529 for GOttack with five edits each, 0.595 for ATEX-CF with 1.68 edits and 0.767 for LF-ATEX with 1.83 edits.

CF-GNNExplainer is run by the same driver (`--methods CF-GNNExplainer`). It is the slowest of the three baselines (10.2 s per node in the paper's Table 7; 500 optimisation steps per target on dense sub-graph matrices) and has not been run on these models, so the table has the two attack baselines.

`ATEX_SEED` sets the seed of `config/config.py`, `ATEX_RESULTS_DATE` the result folder under `results/` (the evaluators had a fixed date), and `ATEX_BASELINE_NODES` restricts a baseline run to its first N targets for a quick test.

---

*The authors' original README:*


# ATEX-CF: Attack-Informed Counterfactual Explanations for Graph Neural Networks

<p align="center">
  <img src="figs/architectureDiagram.png.igr" alt="Method" width="800"/>
</p>

---

## Overview

**Paper Title:** ATEX-CF: Attack-Informed Counterfactual Explanations for Graph Neural Networks

**Authors:** Yu Zhang, Sean Bin Yang, Arijit Khan, Cuneyt Gurcan Akcora

**Published in:** ICLR 2026 (International Conference on Learning Representations)

**Citation:**  
If you use this work, please cite it as:

```bibtex
@inproceedings{zhang2026atex,
  title={ATEX-CF: Attack-Informed Counterfactual Explanations for Graph Neural Networks},
  author={Yu Zhang and Sean Bin Yang and Arijit Khan and Cuneyt Gurcan Akcora},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```
**ArXiv:** [Link to preprint](https://github.com/zhangyuo/GNN_graph_analysis)

ATEX-CF is a novel framework that unifies adversarial attack strategies with counterfactual explanation generation for Graph Neural Networks. By integrating both edge additions and deletions within a constrained budget, it produces minimal, plausible, and highly effective explanations that outperform deletion-only and attack-only baselines across multiple benchmarks.

This repository provides the implementation of ATEX-CF, including scripts for model training, explanation generation, and evaluation, to facilitate reproducibility and further research.  

---

## Abstract  

Counterfactual explanations offer an intuitive way to interpret graph neural networks (GNNs) by identifying minimal changes that alter a model’s prediction, thereby answering “what must differ for a different outcome?”. 

In this work, we propose a novel framework, ATEX-CF that unifies adversarial attack techniques with counterfactual explanation generation—a connection made feasible by their shared goal of flipping a node’s prediction, yet differing in perturbation strategy: adversarial attacks often rely on edge additions, while counterfactual methods typically use deletions.

Unlike traditional approaches that treat explanation and attack separately, our method efficiently integrates both edge additions and deletions, grounded in theory, leveraging adversarial insights to explore impactful counterfactuals.

In addition, by jointly optimizing fidelity, sparsity, and plausibility under a constrained perturbation budget, our method produces instance-level explanations that are both informative and realistic.
Experiments on synthetic and real-world node classification benchmarks demonstrate that ATEX-CF generates faithful, concise, and plausible explanations, highlighting the effectiveness of integrating adversarial insights into counterfactual reasoning for GNNs.

---

## Dataset  

We evaluate ATEX-CF on both synthetic and real-world benchmarks.

Synthetic datasets include BA-SHAPES and TREE-CYCLES, widely used in GNN explainability, and the Loan-Decision social graph. 

For real-world evaluation, we use the Cora citation network, the large-scale ogbn-arxiv dataset from OGB, and include the heterophilic Chameleon dataset, which is known for its low feature homophily and non-community structure, providing a challenging real-world setting for counterfactual explanations..

---


## Installation  

### Prerequisites  
- Python 3.10+  
- Libraries listed in `requirements.txt`  

### Steps  

1. Install PyTorch  
```bash
pip install torch==2.2.2
pip install torch-scatter torch-sparse torch-geometric -f https://pytorch-geometric.com/whl/torch-2.2.2+cpu.html
pip install torchvision==0.17.2
```

2. Install PyTorch Geometric
```bash
pip install torch-geometric==2.6.1
```

2. install deeprobust
```bash
pip install deeprobust==0.2.11
```

### Usage

1. Generate counterfactual and factual explanations (ATEX-CF, CF-GNNExplainer, INDUCE, C2Explainer, CFF, NSEG, GNNExplainer, PGExplainer) [counterfactual_explanation_subgraph](counterfactual_explanation_subgraph)
2. Generate adversarial attack subgraph (Nettack, GOttack) [evasion_attack_subgraph](evasion_attack_subgraph)
3. Model train: [gnn_model_train.py](gnn_model_train.py), [gcn_arxiv_batch.py](gcn_arxiv_batch.py)
4. GNN analysis: [gnn_graph_generate.py](gnn_graph_generate.py), [gnn_graph_analysis.py](gnn_graph_analysis.py)
5. Explanations evaluation: [evaluator_ac_gnnexplainer.py](evaluator_ac_gnnexplainer.py), [evaluator_c2explainer.py](evaluator_c2explainer.py), [evaluator_induce.py](counterfactual_explanation_subgraph%2FINDUCE_subgraph%2Fcora_test.py), [evaluator_cff.py](evaluator_cff.py), [evaluuator_nseg.py](evaluuator_nseg.py), [evaluator_cf_gnnexplainer.py](evaluator_cf_gnnexplainer.py), [evaluator_cf_gnnexplainer_budget.py](evaluator_cf_gnnexplainer_budget.py), [evaluator_gnnexplainer.py](evaluator_gnnexplainer.py), [evaluator_pgexplainer.py](evaluator_pgexplainer.py), [evaluator_Nettack.py](evaluator_Nettack.py), [evaluator_GOttack.py](evaluator_GOttack.py)
6. Parameters setting: [config](config)
