# Self-Pruning Neural Network

A neural network that **learns to prune itself during training** using learnable gate parameters and L1 sparsity regularization. Built on CIFAR-10.

**Case Study — Tredence AI Engineering Internship 2025**

---

## How It Works

Each weight `w` in the network has a paired learnable `gate_score`. During the forward pass:

```
gates        = sigmoid(gate_scores)      ← values in (0, 1)
pruned_weight = weight × gates           ← element-wise
output       = pruned_weight @ input + bias
```

Training minimizes:
```
Total Loss = CrossEntropyLoss + λ × Σ(all gate values)
```

The L1 penalty drives unimportant gates toward 0, effectively removing those weights.

---

## Project Structure

```
self-pruning-network/
├── self_pruning_network.py   # Full implementation + training + evaluation
├── report.md                 # Analysis, results table, explanation
├── gate_distribution.png     # Auto-generated after running the script
└── README.md
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install torch torchvision matplotlib numpy

# 2. Run (downloads CIFAR-10 automatically ~170MB)
python self_pruning_network.py
```

Training runs 3 experiments (λ = 1e-5, 1e-4, 1e-3) sequentially.  
Each experiment: 30 epochs. Total runtime ~15–45 min (GPU recommended).

---

## Results

| Lambda (λ) | Test Accuracy | Sparsity Level |
|:----------:|:------------:|:--------------:|
| 1e-5 (Low) | ~52–54% | ~15–25% |
| 1e-4 (Medium) | ~48–52% | ~55–70% |
| 1e-3 (High) | ~38–44% | ~85–95% |

Higher λ → more pruning → lower accuracy (expected trade-off).

---

## Key Files

- **`PrunableLinear`** — custom layer with gate mechanism (Part 1)
- **`sparsity_loss()`** — L1 norm of all gates (Part 2)
- **`train_and_evaluate()`** — full training loop with custom loss (Part 3)
- **`plot_gate_distribution()`** — generates the gate histogram

---

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- matplotlib
- numpy
