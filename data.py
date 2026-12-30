import pickle
import urllib.request
from pathlib import Path

import numpy as np
import torch


def load_cora():
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn
    try:
        from torch_geometric.datasets import Planetoid
    except (ImportError, AttributeError) as error:
        print(f"torch-geometric unavailable: {error}; using raw Planetoid files.")
    else:
        try:
            graph = Planetoid(root="data", name="Cora")[0]
            x, edge_index, y = graph.x, graph.edge_index, graph.y
            train_mask = graph.train_mask
            val_mask, test_mask = graph.val_mask, graph.test_mask
            return clean_data(x, edge_index, y, train_mask, val_mask, test_mask)
        except (AttributeError, OSError, RuntimeError, urllib.error.URLError) as error:
            print(f"Cora download failed: {error}; using raw Planetoid files.")

    return load_raw_cora()


def clean_data(x, edge_index, y, train_mask, val_mask, test_mask):
    edge_index = edge_index.to(torch.long).cpu()
    keep = edge_index[0] != edge_index[1]
    edges = edge_index[:, keep]
    edges = torch.cat((edges, edges.flip(0)), dim=1)
    edges = torch.unique(edges, dim=1)
    return (
        x.float().cpu(), edges, y.long().cpu(), train_mask.bool().cpu(),
        val_mask.bool().cpu(), test_mask.bool().cpu(),
    )


def load_raw_cora():
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    names = ["x", "tx", "allx", "y", "ty", "ally", "graph", "test.index"]
    base = "https://github.com/kimiyoung/planetoid/raw/master/data/ind.cora."
    for name in names:
        path = raw_dir / f"ind.cora.{name}"
        if not path.exists():
            urllib.request.urlretrieve(base + name, path)

    objects = []
    for name in names[:-1]:
        with open(raw_dir / f"ind.cora.{name}", "rb") as file:
            objects.append(pickle.load(file, encoding="latin1"))
    _, tx, allx, _, ty, ally, graph = objects

    with open(raw_dir / "ind.cora.test.index", encoding="utf-8") as file:
        test_indices = [int(line) for line in file]
    features = np.vstack((allx.toarray(), tx.toarray()))
    labels = np.vstack((ally, ty))
    edges = set()
    for source, targets in graph.items():
        for target in targets:
            if source != target:
                edges.add((source, target))
                edges.add((target, source))
    edge_index = torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()
    y = torch.tensor(labels.argmax(axis=1), dtype=torch.long)
    train_mask = torch.zeros(2708, dtype=torch.bool)
    val_mask = torch.zeros(2708, dtype=torch.bool)
    test_mask = torch.zeros(2708, dtype=torch.bool)
    train_mask[:140] = True
    val_mask[140:640] = True
    test_mask[test_indices] = True
    return clean_data(
        torch.tensor(features.toarray() if hasattr(features, "toarray") else features),
        edge_index, y, train_mask, val_mask, test_mask,
    )


def make_adj(edge_index, num_nodes):
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    adj[edge_index[0], edge_index[1]] = 1
    adj.fill_diagonal_(1)
    degree = adj.sum(dim=1)
    inv_sqrt = degree.pow(-0.5)
    # A_hat = D^-0.5 (A + I) D^-0.5.
    return inv_sqrt[:, None] * adj * inv_sqrt[None, :]


if __name__ == "__main__":
    x, edge_index, y, train, val, test = load_cora()
    adj = make_adj(edge_index, x.size(0))
    assert x.shape == (2708, 1433)
    assert int(y.max()) + 1 == 7
    assert (train.sum().item(), val.sum().item(), test.sum().item()) == (140, 500, 1000)
    assert not torch.any(edge_index[0] == edge_index[1])
    assert torch.allclose(adj, adj.t())
    print("x:", tuple(x.shape), "edges:", tuple(edge_index.shape))
    print("y:", tuple(y.shape), "classes:", int(y.max()) + 1)
    print("mask sums:", train.sum().item(), val.sum().item(), test.sum().item())
    print("A_hat symmetric: True")
