#!/usr/bin/env python
# coding:utf-8
"""
# @Time     : 2025/8/27 20:19
# @Author   : **
# @Email    : **@**
# @File     : acexplainer_subgraph.py
# @Software : PyCharm
# @Desc     :
"""
import psutil
import json
import os
import csv
import pickle
import sys
import warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")
res = os.path.abspath(__file__)  # acquire absolute path of current file
base_path = os.path.dirname(
    os.path.dirname(os.path.dirname(res)))  # acquire the parent path of current file's parent path
sys.path.insert(0, base_path)
from model.GAT import load_GATNet_model
from model.GraphConv import load_GraphConv_model
import time
from datetime import datetime
from ogb.nodeproppred import PygNodePropPredDataset
import torch
import numpy as np
from deeprobust.graph.data import Dataset
import networkx as nx
from torch_geometric.utils import k_hop_subgraph, to_dense_adj, dense_to_sparse, to_undirected
from tqdm import tqdm
from torch_geometric.loader import NeighborSampler
from attack.GOttack.OrbitAttack import OrbitAttack
from attack.GOttack.orbit_table_generator import OrbitTableGenerator
from config.config import *
from explainer.ac_explanation.ac_explainer import ACExplainer
from model.GCN import GCN_model, dr_data_to_pyg_data, GCNtoPYG, load_GCN_model
from utilty.cfexplanation_visualization import visualize_cfexp_subgraph
from utilty.utils import safe_open, get_neighbourhood, normalize_adj, select_test_nodes, CPU_Unpickler, BAShapesDataset, \
    TreeCyclesDataset, LoanDecisionDataset, OGBNArxivDataset, edge_index_to_adj, tensor_to_sparse, tensor_to_numpy, \
    ChameleonDataset
import torch.nn.functional as F
from evasion_attack_subgraph.GOttack_subgraph.evasion_GOttack import set_up_surrogate_model
from model.GraphTransformer import load_GraphTransforer_model
from deeprobust.graph.defense import GCN
from deeprobust.graph.targeted_attack import Nettack


def generate_acexplainer_subgraph(df_orbit,
                                  target_node: int,
                                  data,
                                  pyg_data,
                                  gnn_model,
                                  surrogate,
                                  output,
                                  gcn_layer: int = 2,
                                  attack_method: str = "GOttack",
                                  top_t: int = 10,
                                  device: str = "cuda",
                                  nhid: int = 16,
                                  dropout: float = 0.5,
                                  with_bias: bool = True,
                                  test_model: str = "GCN",
                                  heads: int = 2,
                                  dataset_name: str = "cora",
                                  output_idx=None,
                                  output_dir=None, *, setup_stage=None, setup_rng=None):
    """
    Generate AC-Explainer explanation
    """
    # Batched staged mode can request a single untrained explainer.
    if setup_stage is not None:
        if (setup_stage not in ("local", "fallback") or CAND_MODE != "staged"
                or attack_method != "GOttack" or dataset_name not in ("cora", "BA-SHAPES")
                or str(device) != "cpu" or test_model != "GCN"):
            raise ValueError("Lazy setup requires staged GOttack with CPU GCN setup on Cora or BA-SHAPES")
        if setup_stage == "fallback" and setup_rng is None:
            raise ValueError("Missing post-local RNG state")
    start = time.time()
    profile_start = time.perf_counter()
    # 1. Extract the l-hop subgraph of the target node
    node_index, edge_index, mapping, _ = k_hop_subgraph(
        node_idx=target_node,
        num_hops=gcn_layer + 1,  # Cover the receptive field of GCN
        edge_index=pyg_data.edge_index,
        relabel_nodes=True,
        num_nodes=pyg_data.edge_index.max() + 1
    )

    # construct new subgraph: l+1 hop and attack nodes
    new_idx_map_tgt_node = None
    if dataset_name == "ogbn-arxiv":
        # because of big graph, sampling part of orbit nodes
        df_orbit = df_orbit.loc[df_orbit['two_Orbit_type'] == '1518']
        df_orbit = df_orbit.sample(n=1000, random_state=102)  # Fixed random seed, results can be reproduced
        # df_orbit = pd.DataFrame(df_orbit.to_numpy()[node_index], columns=df_orbit.columns)
        orbit_nodes_series = df_orbit['node_number']
        orbit_nodes = torch.tensor(orbit_nodes_series.astype(int).values, dtype=torch.long, device=node_index.device)
        new_nodes = torch.cat([node_index, orbit_nodes], dim=0)
        new_nodes = torch.unique(new_nodes, sorted=False)
        # Record the index of the target node in the new subgraph (for subsequent reference)
        if isinstance(target_node, torch.Tensor):
            target_node_val = int(target_node.item())
        else:
            target_node_val = int(target_node)
        tgt_pos_mask = (new_nodes == target_node_val).nonzero(as_tuple=True)[0]
        tgt_node_map_new_idx = int(tgt_pos_mask.item()) if tgt_pos_mask.numel() > 0 else None

        # To renumber, build full->new mapping array (vectorized, avoid Python loops)
        num_global_nodes = int(pyg_data.num_nodes) if hasattr(pyg_data, 'num_nodes') else int(pyg_data.x.size(0))
        mapping_array = torch.full((num_global_nodes,), -1, dtype=torch.long, device=new_nodes.device)
        mapping_array[new_nodes] = torch.arange(new_nodes.size(0), dtype=torch.long, device=new_nodes.device)

        # Filter the entire graph edge_index: only keep edges with both ends in new_nodes
        global_edge_index = pyg_data.edge_index.to(new_nodes.device)  # [2, E]

        # Create a boolean mask marking which nodes are in new_nodes
        node_mask = torch.zeros(num_global_nodes, dtype=torch.bool, device=new_nodes.device)
        node_mask[new_nodes] = True

        # Filter edges: require both end nodes to be in new_nodes
        mask = node_mask[global_edge_index[0]] & node_mask[global_edge_index[1]]
        sub_edge_index = global_edge_index[:, mask]

        # The re-numbering is [0 .. n_sub-1]
        sub_edge_index = mapping_array[sub_edge_index]  # shape [2, E_sub]
        # Optional: If you want to ensure no self-loops/no duplications, you can remove_self_loops/ coalesce (optional)

        # Generate dense adjacencies
        n_sub = new_nodes.size(0)
        data.adj = edge_index_to_adj(sub_edge_index, n_sub)

        # data.features: features corresponds to new_nodes (converted to scipy csr)
        data.features = tensor_to_sparse(pyg_data.x[new_nodes.cpu()])

        # data.labels: numpy array corresponds to new_nodes
        data.labels = tensor_to_numpy(pyg_data.y[new_nodes.cpu()])

        # Record new mapping (optional) to facilitate mapping back to the full graph node id from new-subgraph-index
        # new_idx_map_tgt_node: If you want to find the global id from the new index
        new_idx_map_tgt_node = {int(i): int(new_nodes[i].item()) for i in range(n_sub)}
        target_node = tgt_node_map_new_idx

        # Convert node_number of df_orbit to tensor
        orbit_old_ids = torch.tensor(
            df_orbit['node_number'].astype(int).values,
            dtype=torch.long,
            device=mapping_array.device
        )
        # Use mapping_array to check new IDs
        orbit_new_ids = mapping_array[orbit_old_ids].cpu().numpy()
        # Update node_number in df_orbit to the new index
        df_orbit = df_orbit.copy()
        df_orbit['node_number'] = orbit_new_ids
        df_orbit.index = orbit_new_ids

        node_index_old = node_index.tolist()
        node_index_tensor = torch.tensor(node_index_old, dtype=torch.long, device=mapping_array.device)

        # Map to new subgraph ID
        node_index = mapping_array[node_index_tensor].cpu()
    t_subgraph = time.perf_counter()
    # 2. Get the attack node and map it to the original graph index
    if setup_stage == "local":
        attack_nodes = []
    elif attack_method == "Nettack":
        attack_model = Nettack(surrogate, nnodes=data.adj.shape[0], attack_structure=True,
                               attack_features=False)  # initialize the attack model
        attack_model = attack_model.to(device)
        attack_model.attack(data.features, data.adj, data.labels, target_node, ll_cutoff=0.1, n_perturbations=top_t)
        best_edges = attack_model.structure_perturbations
        print("best edges: ", len(best_edges))
        attack_nodes = [node[1] for node in best_edges]
        attack_nodes = list(set(attack_nodes))
    elif attack_method == "Random_Sampling":
        # attack_nodes = np.random.choice(range(pyg_data.num_nodes), size=top_t, replace=False)
        # attack_nodes = list(set(attack_nodes))
        attack_model = OrbitAttack(surrogate, df_orbit, nnodes=data.adj.shape[0],
                                   device=device, top_t=top_t, gcn_layer=gcn_layer)  # initialize the attack model
        attack_nodes = get_attack_nodes(dataset_name, attack_model, df_orbit, target_node, data, attack_method, top_t)
    else:  # GOttack
        attack_model = OrbitAttack(surrogate, df_orbit, nnodes=data.adj.shape[0],
                                   device=device, top_t=top_t, gcn_layer=gcn_layer)  # initialize the attack model
        attack_nodes = get_attack_nodes(dataset_name, attack_model, df_orbit, target_node, data, attack_method, top_t)
    t_attack = time.perf_counter()
    node_index = node_index.tolist()

    # 3. Build an extended node set (l-hop node + attack node)
    # Our extension (ATEX_CAND): "attack" = original ATEX-CF; "local" = attack + 2-hop candidates
    # with link loss; "staged" = stage 1 uses only the target's 2-hop non-neighbours as addition
    # candidates; stage 2 (only if stage 1 fails) uses GOttack's attack nodes together with their
    # 2-hop neighbourhoods, so that the effect of every candidate is computed exactly.
    # Ablations: "attack_exact" = stage 2 alone, "local_only" = stage 1 alone,
    # "joint" = local and attack candidates in one stage (exact, no link loss).
    mode = {"local": "local_only", "fallback": "attack_exact"}.get(setup_stage, CAND_MODE)
    if mode in ("staged", "local_only", "joint") and dataset_name != "ogbn-arxiv":
        local_nodes = two_hop_candidates(data.adj, target_node, N_LOCAL_CAND)
    if mode == "staged" and dataset_name != "ogbn-arxiv":
        stages = [("local", local_nodes, k_hop_nodes(data.adj, local_nodes, 2)),
                  ("attack_exact", attack_nodes, k_hop_nodes(data.adj, attack_nodes, 2))]
    elif mode == "attack_exact" and dataset_name != "ogbn-arxiv":
        stages = [("attack_exact", attack_nodes, k_hop_nodes(data.adj, attack_nodes, 2))]
    elif mode == "local_only" and dataset_name != "ogbn-arxiv":
        stages = [("local", local_nodes, k_hop_nodes(data.adj, local_nodes, 2))]
    elif mode == "joint" and dataset_name != "ogbn-arxiv":
        joint_nodes = list(dict.fromkeys(local_nodes + list(attack_nodes)))
        stages = [("joint", joint_nodes, k_hop_nodes(data.adj, joint_nodes, 2))]
    else:
        stages = [("attack", attack_nodes, [])]
    stage_used = None
    for stage_name, stage_cands, stage_extra in stages:
        extended_nodes = list(set(node_index + stage_cands + stage_extra))
        extended_nodes.sort()

        # 4. Efficiently create the adjacency matrix and original mask matrix of the extended subgraph
        adj_dense = data.adj.toarray()
        extended_adj = adj_dense[np.ix_(extended_nodes, extended_nodes)]
        extended_adj = torch.tensor(extended_adj, dtype=torch.float, requires_grad=True)

        # 5. Extract features of extended subgraphs
        if dataset_name == "ogbn-arxiv":
            extended_global_nodes = [new_idx_map_tgt_node[i] for i in extended_nodes]
            extended_feat = pyg_data.x[extended_global_nodes]
        else:
            extended_feat = pyg_data.x[extended_nodes]

        # 6. Find the new index of the target node in the extended subgraph
        target_node_idx = extended_nodes.index(target_node)
        node_dict = {int(orig_id): idx for idx, orig_id in enumerate(extended_nodes)}
        if dataset_name == "ogbn-arxiv":
            node_index_1, _, _, _ = k_hop_subgraph(
                node_idx=target_node,
                num_hops=1,
                edge_index=sub_edge_index,
                relabel_nodes=True,
                num_nodes=sub_edge_index.max() + 1
            )
        else:
            node_index_1, _, _, _ = k_hop_subgraph(
                node_idx=target_node,
                num_hops=1,
                edge_index=pyg_data.edge_index,
                relabel_nodes=True,
                num_nodes=pyg_data.edge_index.max() + 1
            )
        node_index_1 = node_index_1.tolist()
        add_candidates = list(stage_cands)
        link_w = None
        if CAND_MODE == "local" and dataset_name != "ogbn-arxiv":
            add_candidates, link_w = local_addition_candidates(
                data.adj, target_node, attack_nodes, extended_nodes, N_LOCAL_CAND)
        node_num_l_hop = [node_index_1, add_candidates, node_dict, link_w]

        # 7. Create an interpreter
        if dataset_name == "ogbn-arxiv":
            y_pred_orig = output.argmax(dim=1)[output_idx.index(target_node_val)]
        else:
            y_pred_orig = output.argmax(dim=1)[target_node]

        if setup_stage == "fallback":
            # Eager construction draws the local mask before the attack mask.
            torch.set_rng_state(setup_rng[0])
            np.random.set_state(setup_rng[1])
        explainer = ACExplainer(
            model=gnn_model,
            target_node=target_node,
            node_idx=target_node_idx,
            node_num_l_hop=node_num_l_hop,
            extended_sub_adj=extended_adj,
            sub_feat=extended_feat,
            sub_labels=data.labels[extended_nodes],
            y_pred_orig=y_pred_orig,
            nclass=data.labels.max().item() + 1,
            nhid=nhid,
            dropout=dropout,
            lambda_pred=LAMBDA_PRED,
            lambda_dist=LAMBDA_DIST,
            lambda_plau=LAMBDA_PLAU,
            epoch=NUM_EPOCHS_AC,
            optimizer=OPTIMIZER_AC,
            n_momentum=N_Momentum_AC,
            lr=LEARNING_RATE_AC,
            top_k=MAX_EDITS,
            C=C,
            tau_plus=TAU_PLUS,
            tau_minus=TAU_MINUS,
            α1=α1,
            α2=α2,
            α3=α3,
            α4=α4,
            tau_c=TAU_C,
            device=device,
            gcn_layer=gcn_layer,
            with_bias=with_bias,
            test_model=test_model,
            heads=heads,
            dataset_name=dataset_name
        )
        if setup_stage is not None:
            return explainer
        t_setup = time.perf_counter()
        # 8. Training the interpreter
        print(f"Start cf generating! (stage: {stage_name}, candidates: {len(add_candidates)}, "
              f"subgraph nodes: {len(extended_nodes)})")
        result = explainer.explain()
        stage_used = stage_name
        if result['success']:
            break
    t_explain = time.perf_counter()
    print(f"Finish cf generating! (stage used: {stage_used})")

    profile = {
        "subgraph": t_subgraph - profile_start,
        "attack": t_attack - t_subgraph,
        "setup": t_setup - t_attack,
        "explain": t_explain - t_setup,
        "total": t_explain - profile_start,
    }

    print(f"\n[PROFILE] Target {target_node}")
    for stage, duration in profile.items():
        print(f"  {stage:12s}: {duration:.4f} s")
    print(f"  {'TOTAL':12s}: {t_explain - profile_start:.4f} s")

    time_cost = time.time() - start

    # 9. Map back to original graph index
    added_edges = []
    removed_edges = []

    print("Start index mapping!")
    delta_A = result["delta_A"]
    # for i in range(delta_A.size(0)):
    #     for j in range(i + 1, delta_A.size(1)):
    #         if delta_A[i, j] > TAU_PLUS and extended_adj[i, j] == 0: # Added edges
    #             orig_i = extended_nodes[i]
    #             orig_j = extended_nodes[j]
    #             added_edges.append((orig_i, orig_j))
    #         elif delta_A[i, j] < TAU_MINUS and extended_adj[i, j] == 1: # Delete edges
    #             orig_i = extended_nodes[i]
    #             orig_j = extended_nodes[j]
    #             removed_edges.append((orig_i, orig_j))

    triu_mask = torch.triu(torch.ones_like(delta_A, dtype=torch.bool), diagonal=1)
    add_mask = (delta_A > TAU_PLUS) & (extended_adj == 0) & triu_mask
    add_indices = add_mask.nonzero(as_tuple=False)
    remove_mask = (delta_A < TAU_MINUS) & (extended_adj == 1) & triu_mask
    remove_indices = remove_mask.nonzero(as_tuple=False)
    added_edges = [(extended_nodes[i.item()], extended_nodes[j.item()])
                   for i, j in add_indices]
    removed_edges = [(extended_nodes[i.item()], extended_nodes[j.item()])
                     for i, j in remove_indices]

    print("Finish index mapping!")

    # 10. generate subgraph
    print("Start subgraph visualizing!")
    subgraph = {
        "subgraph": None,
        "true_subgraph": None,
        "E_type": None,
    }
    sub_labels = data.labels[extended_nodes]
    if result['success']:
        modified_sub_adj = result["cf_adj"].detach().numpy()
        changed_label = result["new_pred"].item()
        subgraph, true_subgraph, E_type = visualize_cfexp_subgraph(
            modified_sub_adj,
            extended_adj.detach().numpy(),
            data.labels,
            sub_labels,
            extended_feat.numpy(),
            changed_label,
            target_node_idx,
            cfexp_name='ACExplanation',
            title="Visualization for counterfactual explanation subgraph",
            pic_path=output_dir,
            full_mapping=node_dict
        )
        print("Visualize ok for counterfactual explanation subgraph")
        subgraph = {
            "subgraph": subgraph,
            "true_subgraph": true_subgraph,
            "E_type": E_type,
        }

    profile_end = time.perf_counter()
    profile["postprocess"] = profile_end - t_explain
    profile["end_to_end"] = profile_end - profile_start
    print(f"  {'postprocess':12s}: {profile['postprocess']:.4f} s")
    print(f"  {'END_TO_END':12s}: {profile['end_to_end']:.4f} s")

    return {
        "success": result['success'],
        "target_node": target_node,
        "new_idx": target_node_idx,
        "added_edges": added_edges,
        "removed_edges": removed_edges,
        "explanation_size": len(added_edges) + len(removed_edges),
        "plau_loss": result["plau_loss"],
        "original_pred": result["original_pred"],
        "new_pred": result["new_pred"],
        "extended_adj": extended_adj,
        "cf_adj": result["cf_adj"],
        "extended_feat": extended_feat,
        "sub_labels": sub_labels,
        "new_idx_map_tgt_node": new_idx_map_tgt_node,
        "profile_metrics": {**profile, **result["profile_metrics"]},
    }, time_cost, subgraph


# Process-local state for parallel execution
_worker_state = None


def init_parallel_worker(state):
    global _worker_state

    init_start = time.perf_counter()

    torch.set_num_threads(1)
    _worker_state = state
    if state.get("rebuild_worker_data", False):
        with open(state["worker_data_path"], "rb") as f:
            (_worker_state["data"], _worker_state["df_orbit"],
             _worker_state["idx_test"]) = pickle.load(f)
    init_end = time.perf_counter()

    print(
        f"[INIT] PID {os.getpid()} | "
        f"Before initializer: {init_start - state['benchmark_start']:.3f}s | "
        f"Initializer: {init_end - init_start:.3f}s",
        flush=True
    )
    init_uss_mb = psutil.Process().memory_full_info().uss / (1024 ** 2)

    print(
        f"[MEM-INIT] PID {os.getpid()} | "
        f"USS: {init_uss_mb:.2f} MB",
        flush=True
    )


def run_parallel_node(target_node):
    state = _worker_state

    if state is None:
        raise RuntimeError("Parallel worker is not initialized")

    target_node = int(target_node)

    # Reproducible randomness independent of scheduling order
    node_seed = state["seed"] + target_node
    np.random.seed(node_seed)
    torch.manual_seed(node_seed)
    task_start = time.perf_counter()
    cf_example, time_cost, _ = generate_acexplainer_subgraph(
        state["df_orbit"],
        target_node,
        state["data"],
        state["pyg_data"],
        state["gnn_model"],
        state["surrogate"],
        state["pre_output"],
        state["gcn_layer"],
        state["attack_method"],
        state["top_t"],
        state["device"],
        state["nhid"],
        state["dropout"],
        state["with_bias"],
        state["test_model"],
        state["heads_num"],
        state["dataset_name"],
        output_idx=state["idx_test"],
        output_dir=state["output_dir"]
    )
    task_end = time.perf_counter()
    return {
        "worker_pid": os.getpid(),
        "task_start": task_start,
        "task_end": task_end,
        "target_node": target_node,
        "success": bool(cf_example["success"]),
        "explanation_size": cf_example["explanation_size"],
        "original_pred": int(cf_example["original_pred"]),
        "new_pred": (
            int(cf_example["new_pred"])
            if cf_example["new_pred"] is not None
            else None
        ),
        "added_edges": cf_example["added_edges"],
        "removed_edges": cf_example["removed_edges"],
        "time_cost": time_cost,
        "uss_mb": psutil.Process().memory_full_info().uss / (1024 ** 2),
        "profile_metrics": cf_example["profile_metrics"]
    }
def run_static_chunk(node_ids):
    results = []

    for node_id in node_ids:
        result = run_parallel_node(node_id)
        results.append(result)

    return results

def get_attack_nodes(dataset_name, attack_model, df_orbit, target_node, data, method="GOttack", top_t=10):
    """Obtain the list of attack nodes"""

    if method == "GOttack":

        # Candidate selection
        if dataset_name == "BA-SHAPES":
            top_orbits = df_orbit[
                ["Orbit_type_I", "Orbit_type_II"]
            ].astype(int)

            matching_index = df_orbit.index[
                top_orbits.isin([15, 18]).any(axis=1)
            ].tolist()

            attack_model.matching_index = matching_index

        else:
            matching_index = df_orbit.index[
                df_orbit["two_Orbit_type"] == "1518"
            ].tolist()

            if len(matching_index) < top_t:
                matching_index += df_orbit.index[
                    df_orbit["two_Orbit_type"] == "1519"
                ].tolist()

        print("Orbit candidate count:", len(matching_index))

        # Feature similarity filtering
        similarities = []
        feat_target = torch.tensor(
            data.features[target_node].todense(),
            dtype=torch.float32
        ).flatten()

        for i in matching_index:
            if i != target_node:
                feat_i = torch.tensor(
                    data.features[i].todense(),
                    dtype=torch.float32
                ).flatten()

                sim = F.cosine_similarity(
                    feat_target.unsqueeze(0),
                    feat_i.unsqueeze(0),
                    dim=1
                ).item()

                if sim > 0.1:
                    similarities.append((i, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        high_sim_node = [node for node, sim in similarities]

        if dataset_name == "chameleon":
            high_sim_node = matching_index

        # Domain Rules
        pass

        # High Impact Prioritization
        attack_model.attack_cf(
            data.features,
            data.adj,
            data.labels,
            target_node,
            top_t,
            high_sim_node=high_sim_node
        )

        best_edges = attack_model.best_edge_list
        print("best edges:", len(best_edges))

        attack_nodes = [node[1] for node in best_edges]
        attack_nodes = list(set(attack_nodes))

        return attack_nodes

    elif method == "Random_Sampling":
        attack_model.random_sampling(
            data.features,
            data.adj,
            data.labels,
            target_node,
            top_t
        )

        best_edges = attack_model.best_edge_list
        print("best edges:", len(best_edges))

        attack_nodes = [node[1] for node in best_edges]
        attack_nodes = list(set(attack_nodes))

        return attack_nodes

    else:
        return list(range(top_t))


def local_addition_candidates(adj, target_node, attack_nodes, extended_nodes, n_local):
    """Our extension. Adds the target's 2-hop non-neighbours as edge-addition candidates.
    Their neighbours lie inside the (l+1)-hop subgraph, so the effect of adding an edge to
    them is computed exactly on the subgraph. They are ranked by the number of common
    neighbours (CN) with the target in the full graph and at most n_local are kept.
    Also returns a link-implausibility weight w_i = 1 / (1 + CN(target, i)) for every
    node of the extended subgraph (1 for GOttack's far attack nodes, smaller for local ones)."""
    import scipy.sparse as sp
    A = sp.csr_matrix(adj)
    A.data = np.ones_like(A.data)
    neighbours = set(A.indices[A.indptr[target_node]:A.indptr[target_node + 1]].tolist())
    cn = np.asarray(A[target_node].dot(A).todense()).ravel()  # common neighbours with the target
    two_hop = [i for i in np.nonzero(cn > 0)[0].tolist()
               if i != target_node and i not in neighbours]
    two_hop.sort(key=lambda i: (-cn[i], i))
    candidates = list(dict.fromkeys(list(attack_nodes) + two_hop[:n_local]))
    link_w = torch.tensor([1.0 / (1.0 + cn[i]) for i in extended_nodes], dtype=torch.float32)
    return candidates, link_w


def two_hop_candidates(adj, target_node, n_local):
    """Our extension. The target's 2-hop non-neighbours, ranked by the number of common
    neighbours with the target in the full graph (ties by node id); at most n_local."""
    import scipy.sparse as sp
    A = sp.csr_matrix(adj)
    A.data = np.ones_like(A.data)
    neighbours = set(A.indices[A.indptr[target_node]:A.indptr[target_node + 1]].tolist())
    cn = np.asarray(A[target_node].dot(A).todense()).ravel()
    two_hop = [i for i in np.nonzero(cn > 0)[0].tolist()
               if i != target_node and i not in neighbours]
    two_hop.sort(key=lambda i: (-cn[i], i))
    return two_hop[:n_local]


def k_hop_nodes(adj, nodes, k):
    """Our extension. All nodes within k hops of any node in `nodes` (full graph)."""
    import scipy.sparse as sp
    A = sp.csr_matrix(adj)
    seen = set(int(n) for n in nodes)
    frontier = set(seen)
    for _ in range(k):
        nxt = set()
        for u in frontier:
            nxt.update(A.indices[A.indptr[u]:A.indptr[u + 1]].tolist())
        frontier = nxt - seen
        seen |= frontier
    return sorted(seen)


def has_edge(edge_index, node_i, node_j):
    """Check whether there is an edge between the two nodes"""
    edges = edge_index.t().tolist()
    return [node_i, node_j] in edges or [node_j, node_i] in edges


def networkx_create_extended_adj(extended_nodes, edge_index):
    """
    Efficiently create an extended adjacency matrix using NetworkX
    """
    # Create NetworkX diagram object
    G = nx.Graph()

    # Add all extension nodes
    G.add_nodes_from(extended_nodes)

    # Add edge
    # Filter out only edges containing extended nodes
    node_to_idx = {node: idx for idx, node in enumerate(extended_nodes)}
    filtered_edges = []
    for i in range(edge_index.size(1)):
        src, dst = edge_index[0, i].item(), edge_index[1, i].item()
        if src in node_to_idx and dst in node_to_idx:
            filtered_edges.append((src, dst))

    # edges = edge_index.t().tolist()
    G.add_edges_from(filtered_edges)

    # Generate adjacency matrix
    adj_matrix = nx.adjacency_matrix(G, nodelist=extended_nodes)

    # Convert to PyTorch tensor
    extended_adj = torch.tensor(adj_matrix.todense(), dtype=torch.float)

    # The original mask matrix is the same as the adjacency matrix
    original_adj_mask = extended_adj.clone()

    return extended_adj, original_adj_mask


def sample_subgraph_edges_by_hop(edge_index, target_node, hop_neighbors={1: 10, 2: 5}):
    """
    Replace the manually written sampling function with NeighborSampler
    Return the sampled_edge_index and sampled_nodes after sampling edge_index: [2, num_edges]
    target_node: int, the identifier of the target node
    hop_neighbors: dictionary {hop layer: the number of sampled neighbors at each layer}
    """
    # Generate sizes in hop order
    max_hop = max(hop_neighbors.keys())
    sizes = [hop_neighbors.get(h + 1, 0) for h in range(max_hop)]

    sampler = NeighborSampler(
        edge_index,
        sizes=sizes,
        batch_size=1,
        shuffle=False,
        num_nodes=edge_index.max().item() + 1
    )

    for batch_size, n_id, adjs in sampler:
        all_edges = []
        for edge_index_hop, _, _ in adjs:
            if edge_index_hop.numel() > 0:
                all_edges.append(edge_index_hop)
        if len(all_edges) > 0:
            sampled_edge_index = torch.cat(all_edges, dim=1)
            sampled_nodes = n_id
        else:
            sampled_edge_index = torch.empty((2, 0), dtype=torch.long)
            sampled_nodes = n_id
        break  # Only take target node batch

    # Ensure sampled_nodes is one-dimensional
    sampled_nodes = sampled_nodes.view(-1)

    # Ensure that the target node is in the subgraph
    target_node_tensor = torch.tensor([target_node], dtype=sampled_nodes.dtype, device=sampled_nodes.device)
    if (sampled_nodes == target_node_tensor).sum() == 0:
        sampled_nodes = torch.cat([sampled_nodes, target_node_tensor])

    return sampled_edge_index, sampled_nodes


def evaluate_test_data(gnn_model, data, pyg_data, gcn_layer):
    logits = []
    target_node_id = []
    num_count = 0
    for idx, node_id in enumerate(tqdm(data.idx_test)):
        # if idx > 2000:
        #     break
        if num_count > 2000:
            break
        target_node = node_id.item()
        node_index, sub_edge_index, mapping, _ = k_hop_subgraph(
            node_idx=target_node,
            num_hops=gcn_layer + 1,
            edge_index=pyg_data.edge_index,
            relabel_nodes=True,
            num_nodes=pyg_data.edge_index.max() + 1
        )
        if len(node_index) < 500:
            print(len(node_index))
            target_node_id.append(target_node)
            num_count += 1
        else:
            continue

        # sampled_edge_index, sampled_nodes = sample_subgraph_edges_by_hop(
        #     sub_edge_index, target_node, hop_neighbors={1: 10, 2: 5}
        # )

        # if sampled_edge_index is None or sampled_nodes is None:
        #     continue

        # Subgraph features & labels
        x_sub = pyg_data.x[node_index].to(device)

        # Subgraph adjacency matrix (dense)
        sub_adj = to_dense_adj(sub_edge_index, max_num_nodes=x_sub.size(0)).squeeze(0).to(device)
        norm_sub_adj = normalize_adj(sub_adj)

        # forward propagation
        out = gnn_model(x_sub, norm_sub_adj)

        # mapping is the position of the original node_id in the subgraph
        # mapping = (sampled_nodes == target_node).nonzero(as_tuple=True)[0]
        logit = out[mapping]  # Single node prediction
        logits.append(logit.squeeze(0).cpu())

    output = torch.stack(logits, dim=0)  # [num_test_nodes, num_classes]
    return output, target_node_id


if __name__ == '__main__':

    ######################### initialize random state  #########################
    dataset_name = DATA_NAME
    test_model = TEST_MODEL
    device = DEVICE
    nhid = HIDDEN_CHANNELS
    dropout = DROPOUT
    lr = LEARNING_RATE
    weight_decay = WEIGHT_DECAY
    with_bias = WITH_BIAS
    gcn_layer = GCN_LAYER
    attack_type = ATTACK_TYPE
    explanation_type = EXPLANATION_TYPE
    attack_method = ATTACK_METHOD
    attack_budget_list = ATTACK_BUDGET_LIST
    explainer_method = "ACExplainer"
    top_t = MAX_ATTACK_NODES_NUM
    heads_num = HEADS_NUM if TEST_MODEL in ["GraphTransformer", "GAT"] else None

    np.random.seed(SEED_NUM)
    torch.manual_seed(SEED_NUM)
    PROFILE_MODE = True
    PROFILE_NODES = int(os.environ.get("ATEX_NODES", "12"))
    RUN_MODE = os.environ.get("ATEX_MODE", "parallel")  # "parallel", "sequential" or "batched"
    PARALLEL_MODE = True  # both modes run through the block below
    NUM_WORKERS = int(os.environ.get("ATEX_WORKERS", "4"))
    SCHEDULING = os.environ.get("ATEX_SCHED", "dynamic")
    SEQ_THREADS = int(os.environ.get("ATEX_SEQ_THREADS", "1"))  # 0 = PyTorch default
    RUN_TAG = os.environ.get("ATEX_TAG", "r0")

    time_name = datetime.now().strftime("%Y-%m-%d")
    # counterfactual explanation subgraph path
    counterfactual_explanation_subgraph_path = base_path + f'/results/{time_name}/counterfactual_subgraph_{test_model}/{attack_type}_{attack_method}_{explanation_type}_{explainer_method}_{dataset_name}_budget{[MAX_EDITS]}-{SEED_NUM}'
    if dataset_name == "BA-SHAPES":
        counterfactual_explanation_subgraph_path += "_orbit15or18"
    if PROFILE_MODE:
        counterfactual_explanation_subgraph_path += "_profiling_" + datetime.now().strftime("%H%M%S_%f")
    if not os.path.exists(counterfactual_explanation_subgraph_path):
        os.makedirs(counterfactual_explanation_subgraph_path)

    ######################### Loading dataset  #########################
    data = None
    # dataset path
    dataset_path = base_path + '/dataset'
    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)
    # adjacency matrix is a high compressed sparse row format
    if dataset_name == 'cora':
        data = Dataset(root=dataset_path, name=dataset_name)
        adj, features, labels = data.adj, data.features, data.labels
        idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
        # Create PyG Data object
        pyg_data = dr_data_to_pyg_data(adj, features, labels)
    elif dataset_name == 'BA-SHAPES':
        # Create PyG Data object
        with open(dataset_path + "/BAShapes.pickle", "rb") as f:
            pyg_data = CPU_Unpickler(f).load()
            if test_model == "GAT":
                # because of no features of nodes
                pyg_data.x = F.one_hot(pyg_data.y).float()
        data = BAShapesDataset(pyg_data)
        # Create deeprobust Data object
        adj, features, labels = data.adj, data.features, data.labels
        idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    elif dataset_name == 'TREE-CYCLES':
        # Create PyG Data object
        with open(dataset_path + "/TreeCycle.pickle", "rb") as f:
            pyg_data = CPU_Unpickler(f).load()
            if test_model == "GAT":
                # because of no features of nodes
                pyg_data.x = F.one_hot(pyg_data.y).float()
        # Create deeprobust Data object
        data = TreeCyclesDataset(pyg_data)
        adj, features, labels = data.adj, data.features, data.labels
        idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    elif dataset_name == 'Loan-Decision':
        # Create PyG Data object
        with open(dataset_path + "/LoanDecision.pickle", "rb") as f:
            pyg_data = CPU_Unpickler(f).load()
        # Create deeprobust Data object
        data = LoanDecisionDataset(pyg_data)
        adj, features, labels = data.adj, data.features, data.labels
        idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    elif dataset_name == 'chameleon':
        # Create PyG Data object
        from torch_geometric.datasets import WikipediaNetwork
        chameleon_data = WikipediaNetwork(name="chameleon", root=dataset_path)
        pyg_data = chameleon_data[0]
        pyg_data.y = pyg_data.y.view(-1).long()
        # Create deeprobust Data object
        data = ChameleonDataset(chameleon_data)
        pyg_data.edge_index = data.pyg_data.edge_index
        adj, features, labels = data.adj, data.features, data.labels
        idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    elif dataset_name == 'ogbn-arxiv':
        # Create PyG Data object
        ogbn_arxiv_data = PygNodePropPredDataset(name="ogbn-arxiv", root=dataset_path)
        pyg_data = ogbn_arxiv_data[0]
        pyg_data.edge_index = to_undirected(pyg_data.edge_index)
        pyg_data.y = pyg_data.y.view(-1).long()
        # Create deeprobust Data object
        data = OGBNArxivDataset(ogbn_arxiv_data)
        adj, features, labels = data.adj, data.features, data.labels
        idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    else:
        adj, features, labels = None, None, None
        idx_train, idx_val, idx_test = None, None, None

    ######################### Loading GCN model  #########################
    model_save_path = f'{base_path}/model_save/{test_model}/{dataset_name}/{gcn_layer}-layer/'

    if test_model == 'GCN':
        file_path = os.path.join(model_save_path, 'gcn_model.pth')
        gnn_model = load_GCN_model(file_path, features, labels, nhid, dropout, device, lr, weight_decay,
                                   with_bias, gcn_layer)
        if dataset_name != "ogbn-arxiv":
            dense_adj = torch.tensor(adj.toarray())
            norm_adj = normalize_adj(dense_adj)
            pre_output = gnn_model.forward(torch.tensor(features.toarray()), norm_adj)
        else:
            output_path = os.path.join(model_save_path, 'pre_output.pikle')
            if os.path.exists(output_path):
                with open(output_path, "rb") as fr:
                    result = pickle.load(fr)
                    pre_output, target_node_id = result["pre_output"], result["target_node_id"]
            else:
                pre_output, target_node_id = evaluate_test_data(gnn_model, data, pyg_data, gcn_layer)
                result = {"pre_output": pre_output, "target_node_id": target_node_id}
                with open(output_path, "wb") as fw:
                    pickle.dump(result, fw)
    elif test_model == 'GraphTransformer':
        file_path = os.path.join(model_save_path, 'graphTransformer_model.pth')
        gnn_model = load_GraphTransforer_model(file_path, data, nhid, dropout, device, lr, weight_decay, gcn_layer,
                                               heads_num)
        dense_adj = torch.tensor(adj.toarray())
        norm_adj = normalize_adj(dense_adj)
        edge_index, edge_weight = dense_to_sparse(norm_adj)
        pre_output = gnn_model.forward(torch.tensor(features.toarray()), edge_index, edge_weight=edge_weight)
    elif test_model == 'GraphConv':
        file_path = os.path.join(model_save_path, 'graphConv_model.pth')
        gnn_model = load_GraphConv_model(file_path, data, nhid, dropout, device, lr, weight_decay, gcn_layer)
        dense_adj = torch.tensor(adj.toarray())
        norm_adj = normalize_adj(dense_adj)
        edge_index, edge_weight = dense_to_sparse(norm_adj)
        pre_output = gnn_model.forward(torch.tensor(features.toarray()), edge_index, edge_weight=edge_weight)
    elif test_model == 'GAT':
        file_path = os.path.join(model_save_path, 'gat_model.pth')
        gnn_model = load_GATNet_model(file_path, data, nhid, dropout, device, lr, weight_decay, gcn_layer, heads_num)
        dense_adj = torch.tensor(adj.toarray())
        norm_adj = normalize_adj(dense_adj)
        edge_index, edge_weight = dense_to_sparse(norm_adj)
        pre_output = gnn_model.forward(torch.tensor(features.toarray()), edge_index, edge_weight=edge_weight)

    if gcn_layer != 2:
        # surrogate = set_up_surrogate_model(features, adj, labels, idx_train, idx_val, device=device) # Agent loss: gnn model
        surrogate = gnn_model
    else:
        surrogate = gnn_model

    if test_model != "GCN":
        file_path = base_path + f"/model_save/surrogate/{dataset_name}/"
        if os.path.exists(file_path):
            surrogate = GCN(nfeat=features.shape[1], nclass=labels.max().item() + 1, nhid=16, dropout=0,
                            with_relu=False, with_bias=False, device=device)
            surrogate.load_state_dict(torch.load(file_path + 'surrogate.model', map_location=device))
            surrogate.to(device)
        else:
            os.makedirs(file_path)
            surrogate = set_up_surrogate_model(features, adj, labels, idx_train, idx_val, device=device)
            torch.save(surrogate.state_dict(), file_path + 'surrogate.model')

    ######################### select test nodes  #########################
    if dataset_name == "ogbn-arxiv":
        idx_test = target_node_id
    target_node_list, target_node_list1 = select_test_nodes(dataset_name, attack_type, idx_test, pre_output, labels)
    target_node_list = target_node_list + target_node_list1
    target_node_list.sort()
    if PROFILE_MODE:
        rng = np.random.default_rng(2026)

        if len(target_node_list) > PROFILE_NODES:
            target_node_list = sorted(
                rng.choice(
                    target_node_list,
                    size=PROFILE_NODES,
                    replace=False
                ).tolist()
            )

        print(
            f"[PROFILE] Sampling {len(target_node_list)} "
            f"targets from the selected test nodes"
        )

    print(f"Test nodes number: {len(target_node_list)}, incorrect: {len(target_node_list1)}")
    # target_node_list = target_node_list[10:20]

    ######################### GNN explainer generate  #########################
    df_orbit = OrbitTableGenerator(dataset_name).generate_orbit_table()
    if PARALLEL_MODE:
        parallel_nodes = [int(node) for node in target_node_list]

        worker_state = {
            "df_orbit": df_orbit,
            "data": data,
            "pyg_data": pyg_data,
            "gnn_model": gnn_model,
            "surrogate": surrogate,
            "pre_output": pre_output.detach(),
            "gcn_layer": gcn_layer,
            "attack_method": attack_method,
            "top_t": top_t,
            "device": device,
            "nhid": nhid,
            "dropout": dropout,
            "with_bias": with_bias,
            "test_model": test_model,
            "heads_num": heads_num,
            "dataset_name": dataset_name,
            "idx_test": idx_test,
            "output_dir": counterfactual_explanation_subgraph_path,
            "seed": SEED_NUM,
        }
        USE_WORKER_LOCAL_DATA = (RUN_MODE == "parallel"
                                 and os.environ.get("ATEX_LOCAL", "1") == "1")

        start_parallel = time.perf_counter()

        if USE_WORKER_LOCAL_DATA:
            worker_data_path = os.path.join(
                counterfactual_explanation_subgraph_path,
                "worker_data.pkl"
            )

            with open(worker_data_path, "wb") as f:
                pickle.dump(
                    (data, df_orbit, idx_test),
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL
                )

            worker_state.pop("data")
            worker_state.pop("df_orbit")
            worker_state.pop("idx_test")
            worker_state["worker_data_path"] = worker_data_path
            worker_state["rebuild_worker_data"] = True
        

        print(f"[PARALLEL] Nodes: {parallel_nodes}")
       
        worker_state["benchmark_start"] = start_parallel
        if RUN_MODE == "parallel":
            from multiprocessing.reduction import ForkingPickler
            print(
                f"[SIZE] worker_state total: "
                f"{len(ForkingPickler.dumps(worker_state)) / 1024:.1f} KB",
                flush=True
            )
        results_by_node = {}

        if RUN_MODE == "sequential":
            if SEQ_THREADS > 0:
                torch.set_num_threads(SEQ_THREADS)
            _worker_state = worker_state
            for node in parallel_nodes:
                result = run_parallel_node(node)
                results_by_node[node] = result
                print(
                    f"[DONE] Node {node} | "
                    f"Success: {result['success']} | "
                    f"Time: {result['time_cost']:.3f}s"
                )
        elif RUN_MODE == "batched":
            # Many targets per optimisation step, same explanations as the sequential mode (batched/runner.py)
            if SEQ_THREADS > 0:
                torch.set_num_threads(SEQ_THREADS)
            from batched.runner import run_batched
            results_by_node = run_batched(sys.modules[__name__], worker_state, parallel_nodes)
        else:
            context = mp.get_context("spawn")

            with ProcessPoolExecutor(
                max_workers=NUM_WORKERS,
                mp_context=context,
                initializer=init_parallel_worker,
                initargs=(worker_state,)
            ) as executor:

                if SCHEDULING == "dynamic":
                    futures = [
                        executor.submit(run_parallel_node, node)
                        for node in parallel_nodes
                    ]

                elif SCHEDULING == "static":
                    chunks = [
                        parallel_nodes[i::NUM_WORKERS]
                        for i in range(NUM_WORKERS)
                    ]

                    print(f"[STATIC] Chunk sizes: {[len(c) for c in chunks]}")

                    futures = [
                        executor.submit(run_static_chunk, chunk)
                        for chunk in chunks if chunk
                    ]

                else:
                    raise ValueError(f"Unknown scheduling: {SCHEDULING}")

                for future in as_completed(futures):
                    batch = future.result()

                    if SCHEDULING == "dynamic":
                        batch = [batch]

                    for result in batch:
                        node = result["target_node"]
                        results_by_node[node] = result

                        print(
                            f"[DONE] Node {node} | "
                            f"Success: {result['success']} | "
                            f"Time: {result['time_cost']:.3f}s"
                        )
        if USE_WORKER_LOCAL_DATA:
            os.remove(worker_data_path)
        elapsed = time.perf_counter() - start_parallel

        print(f"[PARALLEL] Wall-clock time: {elapsed:.3f}s")
        print(f"[PARALLEL] Completed: {len(results_by_node)} nodes")
        print(
            f"[PARALLEL] Successes: "
            f"{sum(r['success'] for r in results_by_node.values())}"
            f"/{len(results_by_node)}"
        )
        worker_results = {}

        for result in results_by_node.values():
            pid = result["worker_pid"]
            worker_results.setdefault(pid, []).append(result)

        overall_end = max(
            result["task_end"]
            for result in results_by_node.values()
        )
        earliest_start = min(
            result["task_start"]
            for result in results_by_node.values()
        )

        print("\n[WORKER SUMMARY]")

        for pid, tasks in sorted(worker_results.items()):
            busy_time = sum(
                task["task_end"] - task["task_start"]
                for task in tasks
            )

            last_finish = max(task["task_end"] for task in tasks)
            tail_idle = overall_end - last_finish
            first_start = min(task["task_start"] for task in tasks)
            start_lag = first_start - earliest_start

            active_span = last_finish - first_start
            internal_idle = max(0.0, active_span - busy_time)

            print(
                f"PID {pid} | "
                f"Nodes: {len(tasks)} | "
                f"Start lag: {start_lag:.3f}s | "
                f"Busy: {busy_time:.3f}s | "
                f"Internal idle: {internal_idle:.3f}s | "
                f"Tail idle: {tail_idle:.3f}s"
            )
            max_uss = max(task["uss_mb"] for task in tasks)

            print(
                f"[MEM-WORKER] PID {pid} | "
                f"Max sampled USS: {max_uss:.2f} MB"
            )
        if RUN_MODE == "sequential":
            mode_name = f"seq_t{SEQ_THREADS}"
        elif RUN_MODE == "batched":
            mode_name = f"batched_t{SEQ_THREADS}"
        else:
            mode_name = (f"{SCHEDULING}_{NUM_WORKERS}w_"
                         f"local{int(USE_WORKER_LOCAL_DATA)}")
        run_name = (f"{dataset_name}_{len(parallel_nodes)}n_seed{SEED_NUM}_"
                    f"{mode_name}_{RUN_TAG}")
        result_path = os.path.join(base_path, "profiling",
                                   f"results_{run_name}.json")

        records = []

        for node, result in sorted(results_by_node.items()):
            records.append({
                "target_node": int(node),
                "success": result["success"],
                "explanation_size": result["explanation_size"],
                "original_pred": result["original_pred"],
                "new_pred": result["new_pred"],
                "added_edges": [
                    [int(u), int(v)]
                    for u, v in result["added_edges"]
                ],
                "removed_edges": [
                    [int(u), int(v)]
                    for u, v in result["removed_edges"]
                ],
                "epochs": result["profile_metrics"]["epochs"],
                "worker_pid": result["worker_pid"],
                "start_s": result["task_start"] - start_parallel,
                "end_s": result["task_end"] - start_parallel,
            })

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        print(f"[RESULTS] Saved: {result_path}")
        workers_started = max(
            min(t["task_start"] for t in tasks)
            for tasks in worker_results.values()
        ) - start_parallel
        summary = {
            "run": run_name,
            "dataset": dataset_name,
            "nodes": len(parallel_nodes),
            "mode": RUN_MODE,
            "workers": NUM_WORKERS if RUN_MODE == "parallel" else 1,
            "scheduling": SCHEDULING if RUN_MODE == "parallel" else "-",
            "local_data": int(USE_WORKER_LOCAL_DATA),
            "torch_threads": torch.get_num_threads(),
            "tag": RUN_TAG,
            "wall_clock_s": round(elapsed, 3),
            "first_task_start_s": round(earliest_start - start_parallel, 3),
            "all_workers_started_s": round(workers_started, 3),
            "total_busy_s": round(sum(r["task_end"] - r["task_start"]
                                      for r in results_by_node.values()), 3),
            "successes": sum(r["success"] for r in results_by_node.values()),
            "max_uss_mb": round(max(r["uss_mb"]
                                    for r in results_by_node.values()), 1),
            "process_total_s": round(time.time()
                                     - psutil.Process().create_time(), 3),
        }
        summary_path = os.path.join(base_path, "profiling", "benchmark_runs.csv")
        new_file = not os.path.exists(summary_path)
        with open(summary_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary))
            if new_file:
                writer.writeheader()
            writer.writerow(summary)
        print(f"[SUMMARY] {summary}", flush=True)

        sys.exit(0)
    # Get CF examples in test set
    start_0 = time.time()
    test_cf_examples = []
    cfexp_subgraph = {}
    time_list = []
    mis_cases = 0
    if PROFILE_MODE:
        profile_csv_path = os.path.join(counterfactual_explanation_subgraph_path, "profiling.csv")
        profile_fields = [
            "dataset", "seed", "device", "target_node", "success", "epochs",
            "explanation_size", "subgraph_s", "attack_s", "setup_s",
            "optimization_s", "pruning_s", "explain_s",
            "postprocess_s", "core_total_s", "end_to_end_s"
        ]
        with open(profile_csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=profile_fields).writeheader()
        print(f"[PROFILE] CSV: {profile_csv_path}")

    checkpoint_dir = os.path.join(
        base_path, "progress",
        f"{dataset_name}_{test_model}_seed{SEED_NUM}_k{MAX_EDITS}_e{NUM_EPOCHS_AC}_pr{int(PRUNING)}"
    )
    if dataset_name == "BA-SHAPES":
        checkpoint_dir += "_orbit15or18"
    os.makedirs(checkpoint_dir, exist_ok=True)
    for target_node in tqdm(target_node_list):
        checkpoint = os.path.join(
            checkpoint_dir, f"node_{int(target_node)}.pkl"
        )

        if not PROFILE_MODE and os.path.exists(checkpoint):
            with open(checkpoint, "rb") as f:
                saved = pickle.load(f)
            cf_example = saved["data"]
            time_cost = saved["time_cost"]
            subgraph = saved["subgraph"]
        else:
            cf_example, time_cost, subgraph = generate_acexplainer_subgraph(
                df_orbit, target_node, data, pyg_data,
                gnn_model, surrogate, pre_output,
                gcn_layer, attack_method, top_t,
                device, nhid, dropout, with_bias,
                test_model, heads_num, dataset_name,
                output_idx=idx_test,
                output_dir=counterfactual_explanation_subgraph_path
            )

            if not PROFILE_MODE:
                temporary = checkpoint + ".tmp"
                with open(temporary, "wb") as f:
                    pickle.dump({
                        "data": cf_example,
                        "time_cost": time_cost,
                        "subgraph": subgraph
                    }, f)
                os.replace(temporary, checkpoint)
        print("Time for {} epochs of one example: {:.4f}s".format(NUM_EPOCHS_AC, time_cost))
        time_list.append(time_cost)
        cfexp_subgraph[target_node] = subgraph if cf_example['success'] else None
        test_cf_examples.append({"data": cf_example, "time_cost": time_cost})
        if cf_example['success']:
            mis_cases += 1

        if PROFILE_MODE:
            metrics = cf_example["profile_metrics"]
            row = {
                "dataset": dataset_name,
                "seed": SEED_NUM,
                "device": str(device),
                "target_node": int(target_node),
                "success": int(bool(cf_example["success"])),
                "epochs": metrics["epochs"],
                "explanation_size": cf_example["explanation_size"],
                "subgraph_s": metrics["subgraph"],
                "attack_s": metrics["attack"],
                "setup_s": metrics["setup"],
                "optimization_s": metrics["optimization_s"],
                "pruning_s": metrics["pruning_s"],
                "explain_s": metrics["explain"],
                "postprocess_s": metrics["postprocess"],
                "core_total_s": metrics["total"],
                "end_to_end_s": metrics["end_to_end"],
            }
            # Append each completed target so partial runs retain measured data.
            with open(profile_csv_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=profile_fields).writerow(row)
    print("Total time elapsed: {:.4f}min".format((time.time() - start_0) / 60))
    print("Number of CF examples found: {}/{}".format(mis_cases, len(target_node_list)))

    with open(counterfactual_explanation_subgraph_path + "/cfexp_subgraph.pickle", "wb") as fw:
        pickle.dump(cfexp_subgraph, fw)

    # Save CF examples in test set
    with open(
            counterfactual_explanation_subgraph_path + f"/{DATA_NAME}_cf_examples_gcnlayer{GCN_LAYER}_lr{LEARNING_RATE}_epochs{NUM_EPOCHS_AC}_seed{SEED_NUM}",
            "wb") as f:
        pickle.dump(test_cf_examples, f)
