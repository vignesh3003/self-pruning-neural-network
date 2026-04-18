"""
Self-Pruning Neural Network on CIFAR-10
========================================
This script implements a neural network that learns to prune itself during training
using learnable gate parameters. Each weight has an associated gate (via sigmoid)
that is penalized by an L1 sparsity loss, encouraging gates to go to zero.

Author: [Your Name]
Case Study: Tredence AI Engineering Internship
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# ─────────────────────────────────────────────
# PART 1: PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gate parameters.

    Each weight has a paired gate_score. During the forward pass:
      1. gate_scores → sigmoid → gates (values in [0, 1])
      2. pruned_weights = weight * gates  (element-wise)
      3. output = input @ pruned_weights.T + bias

    When a gate approaches 0, its corresponding weight is effectively removed.
    Gradients flow through both `weight` and `gate_scores` via autograd.
    """

    def __init__(self, in_features: int, out_features: int):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias parameters (same as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Gate scores — same shape as weight, also learned by the optimizer
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        # Initialize weights with Kaiming uniform (good default for ReLU nets)
        nn.init.kaiming_uniform_(self.weight, a=0.01)
        # Initialize gate_scores near 0 → sigmoid ≈ 0.5 (all gates start half-open)
        nn.init.zeros_(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Convert gate_scores to gates in range (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: Element-wise multiply weights by gates
        pruned_weights = self.weight * gates

        # Step 3: Standard linear operation with pruned weights
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached, for analysis)."""
        return torch.sigmoid(self.gate_scores).detach()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────
# PART 1 (cont.): Neural Network Definition
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    A feed-forward network for CIFAR-10 classification using PrunableLinear layers.
    Input: 32x32x3 images → flattened to 3072
    Architecture: 3072 → 1024 → 512 → 256 → 10
    """

    def __init__(self):
        super(SelfPruningNet, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, 10)
        self.dropout = nn.Dropout(0.3)
        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

    def get_all_gates(self) -> torch.Tensor:
        """Collect all gate values from every PrunableLinear layer."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().view(-1))
        return torch.cat(all_gates)

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values (sum of sigmoid(gate_scores)).
        Since gates are always positive, L1 = sum of gates.
        This penalizes active (non-zero) gates, pushing them toward 0.
        """
        total = torch.tensor(0.0)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total = total + gates.sum()
        return total

    def get_sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Returns the fraction of gates below the given threshold.
        A high value means the network has pruned most of its weights.
        """
        all_gates = self.get_all_gates().numpy()
        return float((all_gates < threshold).mean()) * 100.0


# ─────────────────────────────────────────────
# PART 3: Data Loading
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    """Download and prepare CIFAR-10 train and test loaders."""
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    train_set = datasets.CIFAR10(root='./data', train=True,
                                 download=True, transform=transform_train)
    test_set = datasets.CIFAR10(root='./data', train=False,
                                download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256,
                             shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# PART 3: Training Loop
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, lam: float):
    """
    Train for one epoch.
    Total Loss = CrossEntropyLoss + λ * SparsityLoss
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)

        # Classification loss
        cls_loss = F.cross_entropy(outputs, targets)

        # Sparsity loss: L1 of all gate values
        spar_loss = model.sparsity_loss().to(device)

        # Total loss
        loss = cls_loss + lam * spar_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(targets).sum().item()
        total += inputs.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def evaluate(model, loader, device):
    """Evaluate model accuracy on the given loader."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(targets).sum().item()
            total += inputs.size(0)
    return 100.0 * correct / total


def train_and_evaluate(lam: float, epochs: int = 30, device_str: str = "auto"):
    """
    Full training and evaluation pipeline for a given lambda.
    Returns: (test_accuracy, sparsity_level, all_gate_values)
    """
    # Device setup
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"\n{'='*55}")
    print(f"  Training with λ = {lam} on {device}")
    print(f"{'='*55}")

    train_loader, test_loader = get_cifar10_loaders(batch_size=128)

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_test_acc = 0.0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, lam)
        test_acc = evaluate(model, test_loader, device)
        sparsity = model.get_sparsity_level()
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc:.2f}% | "
                  f"Test Acc: {test_acc:.2f}% | "
                  f"Sparsity: {sparsity:.1f}%")

        best_test_acc = max(best_test_acc, test_acc)

    # Final evaluation
    final_test_acc = evaluate(model, test_loader, device)
    final_sparsity = model.get_sparsity_level()
    all_gates = model.get_all_gates().numpy()

    print(f"\n  ✓ Final Test Accuracy : {final_test_acc:.2f}%")
    print(f"  ✓ Sparsity Level      : {final_sparsity:.2f}%")
    print(f"  ✓ Total gates         : {len(all_gates):,}")
    print(f"  ✓ Active gates (>0.01): {(all_gates >= 0.01).sum():,}")

    return final_test_acc, final_sparsity, all_gates


# ─────────────────────────────────────────────
# PART 3: Plot Gate Distribution
# ─────────────────────────────────────────────

def plot_gate_distribution(gate_values: np.ndarray, lam: float,
                           save_path: str = "gate_distribution.png"):
    """
    Plot the histogram of gate values for the best model.
    A successful pruning shows a large spike near 0 and a cluster away from 0.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Gate Value Distribution  (λ = {lam})", fontsize=15, fontweight='bold')

    # Full distribution
    axes[0].hist(gate_values, bins=100, color='steelblue', edgecolor='white', alpha=0.85)
    axes[0].set_xlabel("Gate Value", fontsize=12)
    axes[0].set_ylabel("Count", fontsize=12)
    axes[0].set_title("Full Distribution of Gate Values")
    axes[0].set_xlim(0, 1)

    # Zoomed view near 0 to highlight pruned gates
    near_zero = gate_values[gate_values < 0.1]
    axes[1].hist(near_zero, bins=60, color='tomato', edgecolor='white', alpha=0.85)
    axes[1].set_xlabel("Gate Value", fontsize=12)
    axes[1].set_ylabel("Count", fontsize=12)
    axes[1].set_title("Zoomed: Gates Below 0.1 (Pruned Region)")

    pct_pruned = 100.0 * (gate_values < 0.01).mean()
    axes[1].text(0.5, 0.92,
                 f"{pct_pruned:.1f}% of gates < 0.01",
                 transform=axes[1].transAxes,
                 ha='center', fontsize=11,
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────
# MAIN: Run experiments for 3 lambda values
# ─────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    # Three lambda values: low, medium, high
    lambdas = [1e-5, 1e-4, 1e-3]
    EPOCHS = 30  # Increase to 50+ for better accuracy

    results = {}
    best_lam = None
    best_acc = 0.0
    best_gates = None

    for lam in lambdas:
        test_acc, sparsity, gates = train_and_evaluate(lam, epochs=EPOCHS)
        results[lam] = {"test_acc": test_acc, "sparsity": sparsity, "gates": gates}
        if test_acc > best_acc:
            best_acc = test_acc
            best_lam = lam
            best_gates = gates

    # ── Results Table ──────────────────────────────────
    print("\n\n" + "="*55)
    print("  RESULTS SUMMARY")
    print("="*55)
    print(f"  {'Lambda':<12} {'Test Accuracy':>15} {'Sparsity Level':>16}")
    print(f"  {'-'*43}")
    for lam in lambdas:
        r = results[lam]
        print(f"  {lam:<12} {r['test_acc']:>14.2f}% {r['sparsity']:>15.2f}%")
    print("="*55)
    print(f"\n  Best model: λ = {best_lam} with {best_acc:.2f}% accuracy")

    # ── Gate Distribution Plot for Best Model ──────────
    plot_gate_distribution(
        gate_values=best_gates,
        lam=best_lam,
        save_path="gate_distribution.png"
    )

    print("\n  Done! Files created:")
    print("    gate_distribution.png  ← upload to GitHub repo")
