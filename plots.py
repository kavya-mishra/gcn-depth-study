import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_results():
    with open("results/results.csv", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def values(rows, model, column):
    grouped = {}
    for row in rows:
        if row["model"] == model and row[column]:
            grouped.setdefault(int(row["depth"]), []).append(float(row[column]))
    depths = sorted(grouped)
    means = [np.mean(grouped[depth]) for depth in depths]
    stds = [np.std(grouped[depth]) for depth in depths]
    return depths, means, stds


def main():
    rows = read_results()
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)
    mlp_scores = [
        float(row["test_acc"]) for row in rows if row["model"] == "MLP"
    ]
    depths, means, stds = values(rows, "GCN", "test_acc")
    plt.errorbar(depths, means, yerr=stds, marker="o", label="Plain GCN")
    plt.axhline(np.mean(mlp_scores), linestyle="--", label="MLP")
    plt.xlabel("GCN depth")
    plt.ylabel("Test accuracy")
    plt.legend()
    plt.savefig(figures_dir / "accuracy_vs_depth.png")
    plt.close()

    depths, means, stds = values(rows, "GCN", "energy_last")
    plt.errorbar(depths, means, yerr=stds, marker="o")
    plt.xlabel("GCN depth")
    plt.ylabel("Last-layer Dirichlet energy")
    plt.savefig(figures_dir / "energy_vs_depth.png")
    plt.close()

    depths, means, stds = values(rows, "GCN", "test_acc")
    plt.errorbar(depths, means, yerr=stds, marker="o", label="Plain GCN")
    depths, means, stds = values(rows, "GCN-residual", "test_acc")
    plt.errorbar(depths, means, yerr=stds, marker="o", label="Residual GCN")
    plt.xlabel("GCN depth")
    plt.ylabel("Test accuracy")
    plt.legend()
    plt.savefig(figures_dir / "residual_comparison.png")
    plt.close()
    print(f"Saved figures to {figures_dir}")


if __name__ == "__main__":
    main()
