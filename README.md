# How Deep Should a GCN Be?

## What this is

I built this project to compare a graph-free MLP with GCNs of several depths on Cora.
The experiment checks how test accuracy changes from depth 1 through depth 8 and compares
plain GCN layers with a simple residual form. I also measure Dirichlet energy on the final
hidden or output representations to see whether the representations become smoother.

## Setup and run

```powershell
py -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" data.py
& ".\.venv\Scripts\python.exe" run_all.py
& ".\.venv\Scripts\python.exe" plots.py
```

## Method

I use Cora with 2708 nodes, 1433 features, 7 classes, and the standard 140/500/1000
train/validation/test split. The adjacency has self-loops and is symmetrically normalized
with `D^-0.5 (A + I) D^-0.5`.

The MLP has one hidden layer with 16 units. The GCN uses 16 hidden units, dropout 0.5,
Adam with learning rate 0.01, weight decay 0.0005, and 200 epochs. I select the best model
state by validation accuracy in each of 5 runs seeded 0 through 4. For plain GCN energy,
I measure mean squared differences between representations at adjacent nodes over Cora edges.

## Results

Test accuracy is reported as mean +/- standard deviation over 5 seeds.

| Model | Depth | Test accuracy |
|---|---:|---:|
| MLP | - | 0.5336 +/- 0.0201 |
| Plain GCN | 1 | 0.7610 +/- 0.0052 |
| Plain GCN | 2 | 0.8044 +/- 0.0069 |
| Plain GCN | 3 | 0.7962 +/- 0.0073 |
| Plain GCN | 4 | 0.7756 +/- 0.0140 |
| Plain GCN | 6 | 0.6978 +/- 0.0299 |
| Plain GCN | 8 | 0.3318 +/- 0.0313 |
| Residual GCN | 1 | 0.7610 +/- 0.0052 |
| Residual GCN | 2 | 0.7944 +/- 0.0104 |
| Residual GCN | 3 | 0.7834 +/- 0.0091 |
| Residual GCN | 4 | 0.7830 +/- 0.0107 |
| Residual GCN | 6 | 0.7796 +/- 0.0143 |
| Residual GCN | 8 | 0.7548 +/- 0.0222 |

- [Accuracy vs depth](figures/accuracy_vs_depth.png)
- [Dirichlet energy vs depth](figures/energy_vs_depth.png)
- [Plain vs residual GCN](figures/residual_comparison.png)

## What I observed

- The plain GCN peaked at depth 2 with 80.44% mean test accuracy, close to the 81.5%
  result reported for the standard Cora split.
- Plain GCN accuracy fell at depth 6 and sharply at depth 8. Residual GCN stayed above
  75.48% at depth 8, so it was much more stable in this run.
- Residual GCN was slightly below plain GCN at depth 2 and 3, but it exceeded plain GCN
  at depth 4 and especially depth 6 and 8.

## Limitations

This is one dataset and one split, with 5 seeds, a dense adjacency matrix, and no
hyperparameter search. Dirichlet energy is measured but is not proven to cause the accuracy
drop. The residual test covers only one simple residual form.

## References

- Thomas N. Kipf and Max Welling, "Semi-Supervised Classification with Graph
  Convolutional Networks," ICLR 2017.
- The authors' [Graph Convolutional Networks blog post](http://tkipf.github.io/graph-convolutional-networks/).
- Zhilin Yang, William Cohen, and Ruslan Salakhutdinov, "Revisiting Semi-Supervised
  Learning with Graph Embeddings," 2016. This describes the Planetoid Cora dataset setup.

Built with help from GitHub Copilot; I designed the experiments and reviewed all code.
