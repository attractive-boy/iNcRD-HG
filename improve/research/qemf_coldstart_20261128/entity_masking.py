"""Exact leave-one-entity-out states for the pinned two-layer encoder.

Each returned row is computed in its own graph with all target edges incident
to that entity removed. It is not a simultaneous removal of all entities.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[3] / "outputs/m123_experiments_20261007"
sys.path.insert(0, str(REFERENCE))
from incrd_hg_m123.encoder import QueryHollowEncoder


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def entity_masked_features(kind, dataset, fold, graph, train_ids, device, expert="qemf"):
    if expert == "qemf":
        stem = REFERENCE / "results" / f"cold_{kind}_111_{dataset}_f{fold}_s42"
    else:
        assert expert == "coldmask" and kind == "drug"
        stem = REFERENCE.parent / "m123_strengthening_20261007/results" / f"coldmask_{dataset}_f{fold}_s42"
    checkpoint = stem.with_suffix(".pt")
    split = REFERENCE / "splits" / f"cold_{kind}_{dataset}_f{fold}.npz"
    hashes = dict(checkpoint_sha256=sha(checkpoint), split_sha256=sha(split), source_sha256=sha(__file__))
    cache = HERE / "cache" / f"entity_mask_v3_{expert}_{kind}_{dataset}_f{fold}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            assert all(str(saved[key]) == value for key, value in hashes.items())
            return saved["features"].copy(), json.loads(str(saved["audit"]))
    metadata = json.loads(stem.with_suffix(".json").read_text())
    assert metadata["checkpoint_sha256"] == hashes["checkpoint_sha256"]
    assert metadata["split_sha256"] == hashes["split_sha256"]
    config = metadata["config"].get("model_config", {"hidden": 256, "layers": 2})
    graph = graph.clone().to(device)
    encoder = QueryHollowEncoder(graph, config["hidden"], config["layers"]).to(device)
    with torch.no_grad():
        encoder.original(graph.x_dict, graph.edge_index_dict)
    state = torch.load(checkpoint, map_location=device)
    encoder.load_state_dict({key[len("encoder."):]: value for key, value in state.items()
                             if key.startswith("encoder.")})
    encoder.eval()
    node, partner = ("miRNA", "drug") if kind == "rna" else ("drug", "miRNA")
    incoming = ("drug", "rev_MiDrug", "miRNA") if kind == "rna" else ("miRNA", "MiDrug", "drug")
    side = 0 if kind == "rna" else 1
    with torch.no_grad():
        p1 = encoder.layer(encoder.original.conv1, graph.x_dict)
        h1 = {key: F.leaky_relu(value, .1) for key, value in p1.items()}
        z = encoder.layer(encoder.original.conv2, h1)
        c1 = encoder.original.conv1["__".join(incoming)]
        c2 = encoder.original.conv2["__".join(incoming)]
        count = encoder.counts[node]
        removed_first = torch.sparse.mm(encoder.adj[incoming], c1.lin_msg(graph[partner].x))
        change = F.leaky_relu(p1[node] - removed_first / count, .1) - h1[node]
        self_change = torch.zeros_like(change)
        for relation in graph.edge_types:
            if relation[2] != node:
                continue
            conv = encoder.original.conv2["__".join(relation)]
            self_change += F.linear(change, conv.lin_self.weight)
            if relation[0] == node:
                adjacency = encoder.adj[relation].coalesce()
                index, value = adjacency.indices(), adjacency.values()
                loop = index[0] == index[1]
                multiplicity = torch.zeros(graph[node].num_nodes, device=device)
                multiplicity.index_add_(0, index[0, loop], value[loop])
                self_change += multiplicity[:, None] * F.linear(change, conv.lin_msg.weight)
        removed_second = torch.sparse.mm(encoder.adj[incoming], c2.lin_msg(h1[partner]))
        cold = z[node] + (self_change - removed_second) / count
        assert torch.isfinite(cold).all()
        # Check the derived states against physical removal and the original
        # PyG encoder, using positive-degree training entities.
        target = graph["miRNA", "MiDrug", "drug"].edge_index
        positive = [int(i) for i in train_ids if bool((target[side] == int(i)).any())]
        sample = [positive[i] for i in sorted(set([0, len(positive) // 2, len(positive) - 1]))]
        errors = []
        for entity in sample:
            alternate = graph.clone()
            edge = target[:, target[side] != entity]
            alternate["miRNA", "MiDrug", "drug"].edge_index = edge
            alternate["drug", "rev_MiDrug", "miRNA"].edge_index = edge.flip(0)
            explicit = encoder.original(alternate.x_dict, alternate.edge_index_dict)[node][entity]
            error = float((explicit - cold[entity]).abs().max())
            assert error < 3e-4, (kind, dataset, fold, entity, error)
            errors.append(dict(entity=entity, absolute_error=error))
        no_target = torch.sparse.sum(encoder.adj[incoming], dim=1).to_dense() == 0
        assert torch.equal(cold[no_target], z[node][no_target])
        features = cold.cpu().numpy().astype(np.float64)
    audit = dict(expert=expert, physical_deletion_comparisons=errors, tolerance=3e-4,
                 absent_entity_states_equal_unmodified_encoder=True,
                 graph_target_edges=int(target.shape[1]), test_labels_read=False)
    np.savez_compressed(cache, features=features, audit=json.dumps(audit), **hashes)
    return features, audit
