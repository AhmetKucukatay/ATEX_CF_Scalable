# Batched explainer: benchmark and equivalence check

Wall-clock time of the explanation phase (as in the group's benchmark), mean ± standard deviation over the
repetitions.  `different`: targets whose record differs from the sequential reference in success, explanation
size, predictions, added edges, removed edges or number of optimisation steps (summed over the repetitions).

| Data | Candidates | Seed | Budget | Pruning | Targets | Variant | Runs | Wall-clock (s) | Speed-up | Different | Set-up (s) | Optimise (s) | Steps computed / needed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BA-SHAPES | attack | 102 | 5 | on | 30 | sequential | 1 | 74.41 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | attack | 102 | 5 | on | 30 | batched | 1 | 3.68 ± 0.00 | 20.2 | 0 | 1.54 | 2.04 | 2084 / 2084 |
| BA-SHAPES | attack | 104 | 1 | on | 30 | sequential | 1 | 58.41 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | attack | 104 | 1 | on | 30 | batched | 1 | 2.70 ± 0.00 | 21.6 | 0 | 1.27 | 1.36 | 2424 / 2299 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | sequential | 3 | 76.76 ± 2.39 | 1.0 | 0 | – | – | – |
| BA-SHAPES | attack | 104 | 5 | on | 50 | b1 | 3 | 6.62 ± 1.67 | 11.6 | 0 | 2.28 | 4.14 | 2124 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | b128 | 3 | 3.88 ± 0.15 | 19.8 | 0 | 2.16 | 1.57 | 2131 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | b32 | 3 | 3.35 ± 0.14 | 22.9 | 0 | 1.97 | 1.24 | 2145 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | b8 | 3 | 4.37 ± 0.64 | 17.6 | 0 | 2.31 | 1.87 | 2124 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | batched | 3 | 4.11 ± 0.61 | 18.7 | 0 | 2.39 | 1.53 | 2131 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | dense | 3 | 15.09 ± 0.54 | 5.1 | 0 | 2.13 | 12.68 | 2294 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | no_dense_once | 3 | 4.30 ± 0.20 | 17.9 | 0 | 2.50 | 1.64 | 2131 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | no_ratio | 3 | 3.54 ± 0.37 | 21.7 | 0 | 1.94 | 1.44 | 2294 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | no_shrink | 3 | 5.33 ± 0.71 | 14.4 | 0 | 2.33 | 2.84 | 10000 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | released_cand | 3 | 37.68 ± 1.93 | 2.0 | 0 | 36.36 | 1.20 | 2131 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 50 | t2 | 3 | 3.88 ± 0.47 | 19.8 | 0 | 2.21 | 1.52 | 2131 / 2124 |
| BA-SHAPES | attack | 104 | 5 | on | 196 | sequential | 1 | 291.96 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | attack | 104 | 5 | on | 196 | batched | 3 | 10.40 ± 1.01 | 28.1 | 0 | 6.93 | 3.05 | 9606 / 9357 |
| BA-SHAPES | attack | 104 | 5 | off | 30 | sequential | 1 | 48.30 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | attack | 104 | 5 | off | 30 | batched | 1 | 2.38 ± 0.00 | 20.3 | 0 | 1.25 | 1.07 | 1128 / 1128 |
| BA-SHAPES | attack | 104 | 15 | on | 30 | sequential | 1 | 42.72 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | attack | 104 | 15 | on | 30 | batched | 1 | 3.14 ± 0.00 | 13.6 | 0 | 1.43 | 1.48 | 1082 / 1082 |
| BA-SHAPES | staged | 102 | 5 | on | 30 | sequential | 1 | 106.98 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | staged | 102 | 5 | on | 30 | batched | 1 | 4.11 ± 0.00 | 26.0 | 0 | 1.41 | 2.58 | 2382 / 2382 |
| BA-SHAPES | staged | 104 | 1 | on | 30 | sequential | 1 | 113.56 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | staged | 104 | 1 | on | 30 | batched | 1 | 4.45 ± 0.00 | 25.5 | 0 | 1.42 | 2.93 | 3141 / 3081 |
| BA-SHAPES | staged | 104 | 5 | on | 50 | sequential | 1 | 134.06 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | staged | 104 | 5 | on | 50 | b1 | 3 | 9.49 ± 1.10 | 14.1 | 0 | 2.51 | 6.80 | 3983 / 3983 |
| BA-SHAPES | staged | 104 | 5 | on | 50 | batched | 3 | 5.65 ± 0.68 | 23.7 | 0 | 2.28 | 3.19 | 4355 / 3983 |
| BA-SHAPES | staged | 104 | 5 | on | 196 | sequential | 1 | 627.11 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | staged | 104 | 5 | on | 196 | batched | 3 | 21.07 ± 0.96 | 29.8 | 0 | 7.28 | 13.21 | 18531 / 17048 |
| BA-SHAPES | staged | 104 | 5 | off | 30 | sequential | 1 | 99.99 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | staged | 104 | 5 | off | 30 | batched | 1 | 4.47 ± 0.00 | 22.4 | 0 | 1.49 | 2.89 | 2375 / 2375 |
| BA-SHAPES | staged | 104 | 15 | on | 30 | sequential | 1 | 101.89 ± 0.00 | 1.0 | 0 | – | – | – |
| BA-SHAPES | staged | 104 | 15 | on | 30 | batched | 1 | 4.72 ± 0.00 | 21.6 | 0 | 1.56 | 3.01 | 2345 / 2345 |
| cora | attack | 102 | 5 | on | 30 | sequential | 1 | 131.03 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | attack | 102 | 5 | on | 30 | batched | 1 | 3.31 ± 0.00 | 39.6 | 0 | 1.08 | 2.09 | 3380 / 3183 |
| cora | attack | 104 | 1 | on | 30 | sequential | 1 | 99.58 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | attack | 104 | 1 | on | 30 | batched | 1 | 3.29 ± 0.00 | 30.3 | 0 | 0.95 | 2.23 | 4836 / 4506 |
| cora | attack | 104 | 5 | on | 50 | sequential | 3 | 210.16 ± 15.63 | 1.0 | 0 | – | – | – |
| cora | attack | 104 | 5 | on | 50 | b1 | 3 | 10.89 ± 0.91 | 19.3 | 0 | 1.24 | 9.49 | 5973 / 5973 |
| cora | attack | 104 | 5 | on | 50 | b128 | 3 | 3.89 ± 0.66 | 54.1 | 0 | 1.36 | 2.38 | 6446 / 5973 |
| cora | attack | 104 | 5 | on | 50 | b32 | 3 | 3.94 ± 0.17 | 53.4 | 0 | 1.21 | 2.59 | 6535 / 5973 |
| cora | attack | 104 | 5 | on | 50 | b8 | 3 | 4.91 ± 0.31 | 42.8 | 0 | 1.37 | 3.40 | 6140 / 5973 |
| cora | attack | 104 | 5 | on | 50 | batched | 3 | 3.95 ± 0.36 | 53.2 | 0 | 1.28 | 2.54 | 6446 / 5973 |
| cora | attack | 104 | 5 | on | 50 | dense | 3 | 34.37 ± 0.76 | 6.1 | 0 | 1.35 | 32.52 | 6226 / 5973 |
| cora | attack | 104 | 5 | on | 50 | no_dense_once | 3 | 4.97 ± 0.28 | 42.3 | 0 | 1.74 | 3.07 | 6446 / 5973 |
| cora | attack | 104 | 5 | on | 50 | no_ratio | 3 | 29.74 ± 0.73 | 7.1 | 0 | 1.51 | 27.79 | 6480 / 5973 |
| cora | attack | 104 | 5 | on | 50 | no_shrink | 3 | 4.40 ± 0.54 | 47.8 | 0 | 1.39 | 2.86 | 9867 / 5973 |
| cora | attack | 104 | 5 | on | 50 | released_cand | 3 | 47.08 ± 4.08 | 4.5 | 0 | 44.01 | 2.91 | 6446 / 5973 |
| cora | attack | 104 | 5 | on | 50 | t2 | 3 | 3.95 ± 0.34 | 53.3 | 0 | 1.40 | 2.41 | 6446 / 5973 |
| cora | attack | 104 | 5 | on | 150 | sequential | 1 | 370.98 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | attack | 104 | 5 | on | 150 | batched | 3 | 15.48 ± 0.96 | 24.0 | 0 | 9.25 | 5.81 | 18647 / 16949 |
| cora | attack | 104 | 5 | on | 516 | sequential | 1 | 1438.71 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | attack | 104 | 5 | on | 516 | batched | 1 | 38.08 ± 0.00 | 37.8 | 0 | 17.04 | 19.65 | 64459 / 59298 |
| cora | attack | 104 | 5 | off | 30 | sequential | 1 | 98.07 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | attack | 104 | 5 | off | 30 | batched | 1 | 2.61 ± 0.00 | 37.6 | 0 | 1.03 | 1.51 | 3975 / 3685 |
| cora | attack | 104 | 15 | on | 30 | sequential | 1 | 89.23 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | attack | 104 | 15 | on | 30 | batched | 1 | 2.07 ± 0.00 | 43.0 | 0 | 0.84 | 1.16 | 3975 / 3685 |
| cora | staged | 102 | 5 | on | 30 | sequential | 1 | 307.09 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | staged | 102 | 5 | on | 30 | batched | 1 | 4.97 ± 0.00 | 61.7 | 0 | 1.19 | 3.60 | 5096 / 4876 |
| cora | staged | 104 | 1 | on | 30 | sequential | 1 | 320.82 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | staged | 104 | 1 | on | 30 | batched | 1 | 5.14 ± 0.00 | 62.4 | 0 | 1.40 | 3.60 | 8678 / 7945 |
| cora | staged | 104 | 5 | on | 50 | sequential | 1 | 511.01 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | staged | 104 | 5 | on | 50 | b1 | 3 | 17.65 ± 1.31 | 29.0 | 0 | 2.02 | 15.30 | 9061 / 9061 |
| cora | staged | 104 | 5 | on | 50 | batched | 3 | 8.28 ± 0.50 | 61.7 | 0 | 1.84 | 6.14 | 9931 / 9061 |
| cora | staged | 104 | 5 | off | 30 | sequential | 1 | 245.78 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | staged | 104 | 5 | off | 30 | batched | 1 | 4.57 ± 0.00 | 53.7 | 0 | 1.17 | 3.27 | 5654 / 5422 |
| cora | staged | 104 | 15 | on | 30 | sequential | 1 | 214.25 ± 0.00 | 1.0 | 0 | – | – | – |
| cora | staged | 104 | 15 | on | 30 | batched | 1 | 5.33 ± 0.00 | 40.2 | 0 | 1.33 | 3.82 | 5615 / 5383 |
