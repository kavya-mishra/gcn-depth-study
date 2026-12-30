import csv
from pathlib import Path

import numpy as np
import torch

from data import load_cora, make_adj
from models import GCN, MLP
from train import set_seed, train_model


DEPTHS = [1, 2, 3, 4, 6, 8]
SEEDS = [0, 1, 2, 3, 4]


def main():
    torch.set_num_threads(8)
    x, edge_index, y, train_mask, val_mask, test_mask = load_cora()
    adj = make_adj(edge_index, x.size(0))
    rows = []

    for seed in SEEDS:
        set_seed(seed)
        model = MLP(x.size(1), 16, int(y.max()) + 1)
        result = train_model(
            model, adj, x, y, train_mask, val_mask, test_mask, seed
        )
        rows.append({
            "model": "MLP", "depth": "", "seed": seed, **result,
        })

    for model_name, residual, measure_energy in [
        ("GCN", False, True), ("GCN-residual", True, False)
    ]:
        for depth in DEPTHS:
            for seed in SEEDS:
                set_seed(seed)
                model = GCN(
                    x.size(1), 16, int(y.max()) + 1, depth,
                    residual=residual,
                )
                result = train_model(
                    model, adj, x, y, train_mask, val_mask, test_mask, seed,
                    energy=measure_energy,
                )
                rows.append({
                    "model": model_name, "depth": depth, "seed": seed,
                    **result,
                })

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model", "depth", "seed", "val_acc", "test_acc",
                "best_epoch", "energy_last",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "model": row["model"],
                "depth": row["depth"],
                "seed": row["seed"],
                "val_acc": f"{row['val_acc']:.6f}",
                "test_acc": f"{row['test_acc']:.6f}",
                "best_epoch": row["best_epoch"],
                "energy_last": (
                    f"{row['energy_list'][-1]:.8f}"
                    if row["energy_list"] else ""
                ),
            })

    print("\nTest accuracy summary (mean +/- std)")
    for model_name, depth in sorted(
        {(row["model"], row["depth"]) for row in rows},
        key=lambda item: (item[0], item[1] or 0),
    ):
        scores = [
            row["test_acc"] for row in rows
            if row["model"] == model_name and row["depth"] == depth
        ]
        print(
            f"{model_name:12s} depth={depth or '-':>2} "
            f"{np.mean(scores):.4f} +/- {np.std(scores):.4f}"
        )
    mlp_scores = [row["test_acc"] for row in rows if row["model"] == "MLP"]
    print(f"MLP mean +/- std: {np.mean(mlp_scores):.4f} +/- {np.std(mlp_scores):.4f}")
    print(f"Saved {len(rows)} rows to {results_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
