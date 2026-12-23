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
| `feature/batched-explainer` | Batched explainer (fast candidate step, batched LF-ATEX), benchmark, equivalence checks and ablations; three-seed evaluation; Nettack/GOttack baselines with the memory fix (`batched/`, `baselines/`) | Kadir Burak Tandoğan |
| `feature/stagnation-aware-early-stopping` | Stagnation-aware early stopping and reproducible benchmarking setup (`results/benchmark/`) | Mehmet Berkay Çatak |
| `feature/gpu-batched-explainer` | CUDA batched explainer, GPU batch and chunk sizing, lazy GOttack candidate generation, GPU benchmarks (`kit/`, `lazy/`, `results/gpu/`) | Mehmet Berkay Çatak |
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