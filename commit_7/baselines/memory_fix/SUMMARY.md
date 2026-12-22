# Memory fix of the Nettack and GOttack baselines (Cora)

Released files (authors' commit `9121fcf`) against the files of this branch, on the first 24 targets of seed 104.

| Attack | Version | Peak memory, generating run (MB) | Growth per target (MB) | Result file (MB) | Projected for 516 targets (GB) | Peak memory, evaluator (MB) |
|---|---|---|---|---|---|---|
| Nettack | released | 2645 | 52.4 | 567.0 | 27.5 | 2516 |
| Nettack | fixed | 1146 | 0.2 | 3.7 | 1.1 | 997 |
| GOttack | released | 2544 | 51.5 | 567.0 | 26.9 | 2351 |
| GOttack | fixed | 1027 | 0.0 | 3.7 | 1.0 | 1008 |

Same results:

- Nettack: 0 of 24 stored target results differ; the evaluator prints the same metrics for both versions.
- GOttack: 0 of 24 stored target results differ; the evaluator prints the same metrics for both versions.

The projection is the memory after the first target plus the measured growth per target; it leaves out
the pickling at the end of the run, which needs the stored results once more.
