import random

import numpy as np
import torch
from torch import nn

from models import GCN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dirichlet_energy(h, edge_index):
    source, target = edge_index
    return (h[source] - h[target]).square().mean().item()


def train_model(model, A_hat, x, y, train_mask, val_mask, test_mask,
                seed, epochs=200, lr=0.01, weight_decay=5e-4, energy=False):
    set_seed(seed)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()
    best_val = -1
    best_test = 0
    best_epoch = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        result = model(x, A_hat) if isinstance(model, GCN) else model(x)
        logits = result[0] if isinstance(model, GCN) else result
        loss = loss_fn(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            result = model(x, A_hat) if isinstance(model, GCN) else model(x)
            logits = result[0] if isinstance(model, GCN) else result
            train_acc = (logits[train_mask].argmax(1) == y[train_mask]).float().mean()
            val_acc = (logits[val_mask].argmax(1) == y[val_mask]).float().mean()
            test_acc = (logits[test_mask].argmax(1) == y[test_mask]).float().mean()
        if val_acc.item() > best_val:
            best_val = val_acc.item()
            best_test = test_acc.item()
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    energy_list = None
    if energy and isinstance(model, GCN):
        model.eval()
        with torch.no_grad():
            _, outputs = model(x, A_hat)
            edge_index = torch.nonzero(A_hat > 0, as_tuple=False).t()
            edge_index = edge_index[:, edge_index[0] != edge_index[1]]
            energy_list = [dirichlet_energy(h, edge_index) for h in outputs]
    depth = model.depth if isinstance(model, GCN) else "-"
    name = "GCN-residual" if isinstance(model, GCN) and model.residual else model.__class__.__name__
    print(
        f"{name} depth={depth} seed={seed} val={best_val:.4f} "
        f"test={best_test:.4f} best_epoch={best_epoch}"
    )
    return {
        "val_acc": best_val,
        "test_acc": best_test,
        "best_epoch": best_epoch,
        "energy_list": energy_list,
    }
