import torch
from torch import nn
from torch.nn import functional as F


class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, depth, residual=False):
        super().__init__()
        self.residual = residual
        self.depth = depth
        if depth < 1:
            raise ValueError("depth must be at least 1")
        dims = [in_dim] + [hidden_dim] * (depth - 1) + [out_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1], bias=False)
            for i in range(depth)
        )
        self.skips = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1], bias=False)
            for i in range(depth - 1)
        ) if residual else nn.ModuleList()

    def forward(self, x, adj):
        h = F.dropout(x, p=0.5, training=self.training)
        outputs = []
        for i, layer in enumerate(self.layers[:-1]):
            updated = torch.relu(adj @ layer(h))
            if self.residual:
                updated = updated + self.skips[i](h)
            h = updated
            outputs.append(h)
        h = F.dropout(h, p=0.5, training=self.training)
        logits = adj @ self.layers[-1](h)
        outputs.append(logits)
        return logits, outputs


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.first = nn.Linear(in_dim, hidden_dim)
        self.last = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        h = torch.relu(self.first(x))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.last(h)
