# Table 7 baselines on Cora (GCN), seeds 102, 103 and 104

Released generating scripts and released evaluators, on the same models and targets as
`batched/full_eval`. Mean ± standard deviation over the seeds; the paper's value in brackets. The times were
measured on a shared machine while other jobs were running and are not comparable with the paper's.

| Method | Seeds | Targets | Misclassification | Fidelity | Explanation size | Plausibility | Time per node (s) | Peak memory, generate / evaluate (MB) |
|---|---|---|---|---|---|---|---|---|
| Nettack | 102, 103, 104 | 533, 506, 516 | 0.536 ± 0.009 [0.53] | 0.144 ± 0.007 [0.1484] | 5.00 ± 0.00 [5] | 0.14 ± 0.03 [0.13] | 2.38 ± 0.77 [3.36] | 1327 / 1110 |
| GOttack | 102, 103, 104 | 533, 506, 516 | 0.529 ± 0.022 [0.53] | 0.134 ± 0.016 [0.1466] | 5.00 ± 0.00 [5] | 0.15 ± 0.03 [0.1] | 1.48 ± 0.34 [2.24] | 1232 / 1095 |

Per seed:

| Method | Seed | Targets | Misclassified | Fidelity | Explanation size | Plausibility | Time per node (s) | Generate (min) |
|---|---|---|---|---|---|---|---|---|
| Nettack | 102 | 533 | 283 (0.531) | 0.138 | 5.00 | 0.12 | 1.98 | 17.8 |
| Nettack | 103 | 506 | 277 (0.547) | 0.151 | 5.00 | 0.14 | 1.89 | 16.0 |
| Nettack | 104 | 516 | 274 (0.531) | 0.143 | 5.00 | 0.17 | 3.27 | 28.4 |
| GOttack | 102 | 533 | 285 (0.535) | 0.135 | 5.00 | 0.12 | 1.32 | 11.9 |
| GOttack | 103 | 506 | 277 (0.547) | 0.150 | 5.00 | 0.15 | 1.87 | 15.9 |
| GOttack | 104 | 516 | 260 (0.504) | 0.118 | 5.00 | 0.17 | 1.26 | 10.9 |
