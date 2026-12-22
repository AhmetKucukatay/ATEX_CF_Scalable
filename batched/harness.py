"""Load the data, the model and the target nodes as ``acexplainer_subgraph.py`` does (Cora and BA-SHAPES, GCN).

The main script does this in its ``__main__`` block, which cannot be imported.  The steps below repeat
that block for the two data sets of the project, in the same order and with the same seeds, so that the
check scripts in this folder see the targets of a normal run.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]


def load(dataset=None, nodes=0):
    """Return ``(main, state, targets)``; ``nodes`` > 0 samples that many targets as ATEX_NODES does."""
    if dataset is not None:
        os.environ["ATEX_DATA"] = dataset
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    main = importlib.import_module("counterfactual_explanation_subgraph.ACExplainer_subgraph.acexplainer_subgraph")
    cfg = importlib.import_module("config.config")
    name = cfg.DATA_NAME
    np.random.seed(cfg.SEED_NUM)
    torch.manual_seed(cfg.SEED_NUM)
    dataset_path = str(REPO / "dataset")
    if name == "cora":
        data = main.Dataset(root=dataset_path, name=name)
        pyg_data = main.dr_data_to_pyg_data(data.adj, data.features, data.labels)
    elif name == "BA-SHAPES":
        with open(dataset_path + "/BAShapes.pickle", "rb") as f:
            pyg_data = main.CPU_Unpickler(f).load()
        data = main.BAShapesDataset(pyg_data)
    else:
        raise NotImplementedError("batched.harness: cora and BA-SHAPES only")
    adj, features, labels, idx_test = data.adj, data.features, data.labels, data.idx_test
    model_path = REPO / "model_save" / cfg.TEST_MODEL / name / f"{cfg.GCN_LAYER}-layer" / "gcn_model.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path}: train the model first (python gnn_model_train.py)")
    gnn_model = main.load_GCN_model(str(model_path), features, labels, cfg.HIDDEN_CHANNELS, cfg.DROPOUT, cfg.DEVICE,
                                    cfg.LEARNING_RATE, cfg.WEIGHT_DECAY, cfg.WITH_BIAS, cfg.GCN_LAYER)
    norm_adj = main.normalize_adj(torch.tensor(adj.toarray()))
    pre_output = gnn_model.forward(torch.tensor(features.toarray()), norm_adj)
    correct, wrong = main.select_test_nodes(name, cfg.ATTACK_TYPE, idx_test, pre_output, labels)
    targets = sorted(correct + wrong)
    if nodes and len(targets) > nodes:  # the sampling of the main script (PROFILE_NODES)
        targets = sorted(np.random.default_rng(2026).choice(targets, size=nodes, replace=False).tolist())
    df_orbit = main.OrbitTableGenerator(name).generate_orbit_table()
    state = dict(df_orbit=df_orbit, data=data, pyg_data=pyg_data, gnn_model=gnn_model, surrogate=gnn_model,
                 pre_output=pre_output.detach(), gcn_layer=cfg.GCN_LAYER, attack_method=cfg.ATTACK_METHOD,
                 top_t=cfg.MAX_ATTACK_NODES_NUM, device=cfg.DEVICE, nhid=cfg.HIDDEN_CHANNELS, dropout=cfg.DROPOUT,
                 with_bias=cfg.WITH_BIAS, test_model=cfg.TEST_MODEL, heads_num=None, dataset_name=name,
                 idx_test=idx_test, output_dir=None, seed=cfg.SEED_NUM)
    return main, state, [int(t) for t in targets]
