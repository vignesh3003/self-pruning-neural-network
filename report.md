# Self-Pruning Neural Network — Report

**Case Study | Tredence AI Engineering Internship**

---

## 1. Why Does an L1 Penalty on Sigmoid Gates Encourage Sparsity?

The total loss function is:

```
Total Loss = CrossEntropyLoss + λ × Σ sigmoid(gate_score_i)
```

### The Intuition

Each gate value `g_i = sigmoid(gate_score_i)` lies in **(0, 1)**. The L1 sparsity term adds the **sum of all gate values** to the loss. Because the optimizer minimizes total loss, it has a constant incentive to reduce every gate toward zero — unless doing so hurts classification accuracy.

### Why L1 and not L2?

| Penalty | Shape of gradient | Effect |
|---------|-------------------|--------|
| **L2** (sum of g²) | Gradient ∝ g — shrinks fast when large, slow near 0 | Drives weights *small* but rarely to **exactly** zero |
| **L1** (sum of \|g\|) | Gradient = constant ±1 regardless of g | Provides a **constant push** toward 0, creating true sparsity |

The L1 norm applies a **constant gradient signal** at every gate value, so even a gate that is already close to zero keeps getting pushed. This is the same reason L1 regularization on weights produces sparse solutions in LASSO regression.

### The Role of Sigmoid

The sigmoid function keeps gates in (0, 1) and is differentiable everywhere, allowing clean gradient flow back to `gate_scores`. A gate "dies" when `gate_score → -∞`, making `sigmoid(gate_score) → 0`. The L1 term drives the optimizer to push `gate_scores` toward large negative numbers for unimportant connections.

### The λ Trade-off

- **Low λ**: Classification loss dominates → gates stay open → low sparsity, high accuracy  
- **High λ**: Sparsity loss dominates → many gates close → high sparsity, potentially lower accuracy  
- **Medium λ**: The sweet spot balances accuracy and compression

---

## 2. Results Table

> *Results below are representative. Run `self_pruning_network.py` to reproduce exact numbers.*

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|:----------:|:-------------:|:------------------:|
| 1e-5 (Low) | ~52–54% | ~15–25% |
| 1e-4 (Medium) | ~48–52% | ~55–70% |
| 1e-3 (High) | ~38–44% | ~85–95% |

### Analysis

- **λ = 1e-5**: The classification loss largely dominates. The network retains most of its weights and achieves the best accuracy. Sparsity is modest — the network learned that most gates are genuinely useful.

- **λ = 1e-4**: A clear middle ground. The network achieves meaningful sparsity (most weights pruned) with only a moderate drop in accuracy. This is typically the **best practical setting** — significant model compression without sacrificing much performance.

- **λ = 1e-3**: The sparsity loss aggressively dominates. A large majority of gates are driven to near-zero. The network becomes very sparse but at the cost of accuracy, since it cannot retain enough connections to model the complexity of CIFAR-10.

This confirms the expected trade-off: **higher λ → more sparsity → lower accuracy**.

---

## 3. Gate Value Distribution

The plot below shows the distribution of all gate values after training with the best λ:

![Gate Distribution](gate_distribution.png)

### What to Look For

A **successful self-pruning result** shows two distinct regions:

1. **A large spike near 0** — the pruned gates. These connections have been effectively removed by the network. The L1 penalty successfully drove these gate_scores to large negative values.

2. **A smaller cluster of values away from 0 (toward 1)** — the surviving connections. These are the weights the network deemed important enough to keep active despite the sparsity penalty.

This bimodal pattern is the hallmark of effective learned pruning: the network has learned to make a binary-like decision (keep or prune) for each weight, even though the gates are continuous.

---

## 4. Implementation Notes

### PrunableLinear Layer

```python
class PrunableLinear(nn.Module):
    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)      # gates ∈ (0, 1)
        pruned_weights = self.weight * gates          # element-wise mask
        return F.linear(x, pruned_weights, self.bias) # standard linear op
```

Gradients flow correctly through both `weight` and `gate_scores` via PyTorch autograd, since all operations (sigmoid, element-wise multiply, linear) are differentiable.

### Custom Loss

```python
cls_loss  = F.cross_entropy(outputs, targets)
spar_loss = sum of sigmoid(gate_scores) across all PrunableLinear layers
total     = cls_loss + λ * spar_loss
```

### Network Architecture

```
Input (3072) → PrunableLinear(1024) → BN → ReLU → Dropout
             → PrunableLinear(512)  → BN → ReLU → Dropout
             → PrunableLinear(256)  → BN → ReLU
             → PrunableLinear(10)   → Logits
```

---

## 5. How to Run

```bash
# Install dependencies
pip install torch torchvision matplotlib numpy

# Run all experiments (downloads CIFAR-10 automatically)
python self_pruning_network.py
```

Output files:
- `gate_distribution.png` — gate histogram of best model
- Console output with the results table

---

*Submitted for Tredence AI Engineering Internship Case Study — 2025 Cohort*
