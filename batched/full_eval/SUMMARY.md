# ATEX-CF and LF-ATEX on all targets of several seeds (batched mode)

Every target that the code selects for a seed is explained in the batched mode. Every explanation is evaluated
on the full graph with the metrics of the paper's evaluator (`batched/fast_metrics.py`, the closed form of the
group's `analysis/paper_metrics.py`); the GAE probabilities and the neighbourhood statistics come from the group's
`analysis/plausibility_learned.py` and `analysis/cf_edge_plausibility.py`. Mean ± standard deviation over the seeds.

## cora: budget 5, pruning on

Seeds 102 (533 targets), 103 (506 targets), 104 (516 targets).

| Measure | ATEX-CF | LF-ATEX |
|---|---|---|
| Misclassification as recorded (sub-graph) | 0.725 ± 0.014 | 0.767 ± 0.015 |
| Misclassification on the full graph (every target that flips, as in the paper's evaluator) | 0.595 ± 0.006 | 0.767 ± 0.015 |
| Recorded counterfactuals that hold on the full graph (share of targets) | 0.595 ± 0.006 | 0.767 ± 0.015 |
| Recorded counterfactuals that do not flip on the full graph (per seed) | 67.0 ± 8.2 | 0.0 ± 0.0 |
| Targets recorded as failed whose edits flip on the full graph (per seed) | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Fidelity (full graph) | 0.200 ± 0.006 | 0.208 ± 0.003 |
| Explanation size | 1.68 ± 0.06 | 1.83 ± 0.09 |
| Added edges per explanation | 0.70 ± 0.02 | 0.50 ± 0.02 |
| Removed edges per explanation | 0.98 ± 0.07 | 1.32 ± 0.10 |
| Plausibility score of the paper (released code) | 0.610 ± 0.017 | 0.622 ± 0.012 |
| GAE probability of the added edges | 0.478 ± 0.006 | 0.612 ± 0.008 |
| Share of added edges without a common neighbour | 1.000 ± 0.000 | 0.511 ± 0.027 |
| Wall-clock time of the batched run (s) | 37.3 ± 1.9 | 71.7 ± 8.0 |

GAE references: held-out real edges 0.827 ± 0.015, random non-edges 0.499 ± 0.007.

Per seed (full-graph misclassification, ATEX-CF → LF-ATEX): 102: 0.598 → 0.784; 103: 0.589 → 0.755; 104: 0.599 → 0.762.

## cora: budgets and pruning

| Budget | Pruning | ATEX-CF recorded | ATEX-CF full graph | ATEX-CF holds on full graph | ATEX-CF size | LF-ATEX recorded | LF-ATEX full graph | LF-ATEX holds on full graph | LF-ATEX size |
|---|---|---|---|---|---|---|---|---|---|
| 1 | on | 0.479 ± 0.027 | 0.422 ± 0.010 | 0.422 ± 0.010 | 1.00 ± 0.00 | 0.473 ± 0.021 | 0.473 ± 0.021 | 0.473 ± 0.021 | 1.00 ± 0.00 |
| 3 | on | 0.671 ± 0.020 | 0.547 ± 0.013 | 0.547 ± 0.013 | 1.42 ± 0.02 | 0.699 ± 0.025 | 0.699 ± 0.025 | 0.699 ± 0.025 | 1.52 ± 0.03 |
| 5 | on | 0.725 ± 0.014 | 0.595 ± 0.006 | 0.595 ± 0.006 | 1.68 ± 0.06 | 0.767 ± 0.015 | 0.767 ± 0.015 | 0.767 ± 0.015 | 1.83 ± 0.09 |
| 7 | on | 0.743 ± 0.010 | 0.609 ± 0.002 | 0.609 ± 0.002 | 1.81 ± 0.10 | 0.789 ± 0.015 | 0.789 ± 0.015 | 0.789 ± 0.015 | 1.97 ± 0.09 |
| 10 | on | 0.750 ± 0.008 | 0.613 ± 0.003 | 0.613 ± 0.003 | 1.86 ± 0.12 | 0.795 ± 0.012 | 0.795 ± 0.012 | 0.795 ± 0.012 | 2.03 ± 0.13 |
| 15 | on | 0.750 ± 0.008 | 0.613 ± 0.003 | 0.613 ± 0.003 | 1.88 ± 0.13 | 0.797 ± 0.011 | 0.797 ± 0.011 | 0.797 ± 0.011 | 2.05 ± 0.14 |
| 5 | off | 0.725 ± 0.014 | 0.658 ± 0.002 | 0.658 ± 0.002 | 2.01 ± 0.07 | 0.767 ± 0.015 | 0.767 ± 0.015 | 0.767 ± 0.015 | 2.18 ± 0.07 |

## BA-SHAPES: budget 5, pruning on

Seeds 102 (171 targets), 103 (198 targets), 104 (196 targets).

| Measure | ATEX-CF | LF-ATEX |
|---|---|---|
| Misclassification as recorded (sub-graph) | 0.830 ± 0.072 | 0.901 ± 0.017 |
| Misclassification on the full graph (every target that flips, as in the paper's evaluator) | 0.523 ± 0.049 | 0.901 ± 0.017 |
| Recorded counterfactuals that hold on the full graph (share of targets) | 0.475 ± 0.023 | 0.901 ± 0.017 |
| Recorded counterfactuals that do not flip on the full graph (per seed) | 67.3 ± 14.6 | 0.0 ± 0.0 |
| Targets recorded as failed whose edits flip on the full graph (per seed) | 8.3 ± 11.8 | 0.0 ± 0.0 |
| Fidelity (full graph) | 0.158 ± 0.089 | 0.323 ± 0.097 |
| Explanation size | 1.71 ± 0.60 | 1.35 ± 0.11 |
| Added edges per explanation | 1.59 ± 0.58 | 1.14 ± 0.18 |
| Removed edges per explanation | 0.12 ± 0.11 | 0.20 ± 0.09 |
| Plausibility score of the paper (released code) | 0.648 ± 0.079 | 0.678 ± 0.043 |
| GAE probability of the added edges | 0.534 ± 0.038 | 0.736 ± 0.072 |
| Share of added edges without a common neighbour | 1.000 ± 0.000 | 0.152 ± 0.202 |
| Wall-clock time of the batched run (s) | 14.2 ± 0.7 | 29.3 ± 7.9 |

GAE references: held-out real edges 0.713 ± 0.015, random non-edges 0.490 ± 0.008.

Per seed (full-graph misclassification, ATEX-CF → LF-ATEX): 102: 0.579 → 0.901; 103: 0.500 → 0.884; 104: 0.490 → 0.918.

## BA-SHAPES: budgets and pruning

| Budget | Pruning | ATEX-CF recorded | ATEX-CF full graph | ATEX-CF holds on full graph | ATEX-CF size | LF-ATEX recorded | LF-ATEX full graph | LF-ATEX holds on full graph | LF-ATEX size |
|---|---|---|---|---|---|---|---|---|---|
| 1 | on | 0.694 ± 0.084 | 0.592 ± 0.049 | 0.583 ± 0.055 | 1.00 ± 0.00 | 0.811 ± 0.045 | 0.811 ± 0.045 | 0.811 ± 0.045 | 1.00 ± 0.00 |
| 3 | on | 0.756 ± 0.103 | 0.582 ± 0.152 | 0.501 ± 0.075 | 1.31 ± 0.05 | 0.882 ± 0.019 | 0.882 ± 0.019 | 0.882 ± 0.019 | 1.20 ± 0.07 |
| 5 | on | 0.830 ± 0.072 | 0.523 ± 0.049 | 0.475 ± 0.023 | 1.71 ± 0.60 | 0.901 ± 0.017 | 0.901 ± 0.017 | 0.901 ± 0.017 | 1.35 ± 0.11 |
| 7 | on | 0.834 ± 0.070 | 0.525 ± 0.062 | 0.473 ± 0.020 | 1.73 ± 0.59 | 0.911 ± 0.024 | 0.911 ± 0.024 | 0.911 ± 0.024 | 1.44 ± 0.19 |
| 10 | on | 0.832 ± 0.075 | 0.532 ± 0.080 | 0.463 ± 0.026 | 1.72 ± 0.60 | 0.920 ± 0.040 | 0.920 ± 0.040 | 0.920 ± 0.040 | 1.55 ± 0.36 |
| 15 | on | 0.833 ± 0.077 | 0.536 ± 0.100 | 0.454 ± 0.026 | 1.73 ± 0.60 | 0.936 ± 0.061 | 0.936 ± 0.061 | 0.936 ± 0.061 | 1.73 ± 0.69 |
| 5 | off | 0.830 ± 0.072 | 0.551 ± 0.116 | 0.503 ± 0.167 | 4.42 ± 0.33 | 0.901 ± 0.017 | 0.901 ± 0.017 | 0.901 ± 0.017 | 3.40 ± 0.24 |

Check of the closed form: on 23 pairs of result files `batched/fast_metrics.py` and `analysis/paper_metrics.py` print 460 values; 0 of them differ. Where both were timed (1 pairs): 16.5 minutes for the group's script, 1 seconds for the closed form.

The 12 runs of the main comparison together: 4,240 explained targets in 7.6 minutes of explanation time (one thread, no other job on the machine).
All 84 runs, with the other budgets and without pruning: 29,680 explained targets (their times are not reported: other jobs were using the second core).
