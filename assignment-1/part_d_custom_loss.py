"""
Part D: Custom Loss Function — Symmetric Huber Cross-Entropy (SHCE)

Mathematical Definition:
    L_SHCE = alpha * CE(y, p) + (1 - alpha) * SmoothL1(one_hot(y), softmax(logits))

where:
    CE(y, p) = -sum(y_i * log(p_i))        (standard cross-entropy)
    SmoothL1(a, b) = 0.5*(a-b)^2 / beta    if |a-b| < beta
                     |a-b| - 0.5*beta       otherwise
    p = softmax(logits)
    alpha in [0, 1] controls the blend (default: 0.7)
    beta controls the Huber transition (default: 0.1)

Conceptual Justification:
    - Cross-entropy provides strong gradients for misclassified examples and is
      the theoretically optimal loss for maximum-likelihood classification.
    - However, CE can produce very large gradients for confident wrong predictions
      (e.g., noisy labels), making training unstable.
    - The Huber (SmoothL1) component clips large gradients from outlier samples,
      acting as a robustness regularizer.
    - The combination preserves CE's fast convergence on clean data while gaining
      Huber's robustness to label noise and outliers.
    - Unlike Focal Loss (which only re-weights), SHCE fundamentally changes the
      loss surface by blending two different loss geometries.

We compare SHCE against standard CrossEntropy across ALL architectures from A, B, and C.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SymmetricHuberCE(nn.Module):
    """
    Symmetric Huber Cross-Entropy Loss (Custom).
    L = alpha * CE(y, logits) + (1 - alpha) * SmoothL1(one_hot(y), softmax(logits))

    Args:
        alpha: weight for CE component (default 0.7)
        beta: Huber transition threshold (default 0.1)
    """
    def __init__(self, alpha=0.7, beta=0.1):
        super().__init__()
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()
        self.huber = nn.SmoothL1Loss(beta=beta)

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        probs = F.softmax(logits, dim=1)
        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
        huber_loss = self.huber(probs, one_hot)
        return self.alpha * ce_loss + (1 - self.alpha) * huber_loss


# ========== Tabular Models (from Part A) ==========

class ShallowNet(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=128, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                  nn.Linear(hidden_dim, num_classes))
    def forward(self, x):
        return self.net(x)


class DeepNet(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=24, num_classes=10, num_layers=7):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


class TabularNet(nn.Module):
    """Same as Part B 3-layer MLP."""
    def __init__(self, input_dim=64, hidden_dim=64, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )
    def forward(self, x):
        return self.net(x)


# ========== CNN Models (from Part C) ==========

class ShallowCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128*4*4, 128), nn.ReLU(), nn.Linear(128, num_classes))
    def forward(self, x):
        return self.classifier(self.features(x))


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
                                    nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch))
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.block(x) + x)


class DeepCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        layers = []
        in_ch = 3
        channels = [32, 32, 32, 64, 64, 64, 128, 128, 128, 128]
        for i, out_ch in enumerate(channels):
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU()]
            if i in [2, 5, 8]:
                layers.append(nn.MaxPool2d(2))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))
    def forward(self, x):
        return self.classifier(self.features(x))


class ResidualCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.layer1 = nn.Sequential(ResidualBlock(32), nn.MaxPool2d(2))
        self.trans1 = nn.Sequential(nn.Conv2d(32, 64, 1), nn.BatchNorm2d(64), nn.ReLU())
        self.layer2 = nn.Sequential(ResidualBlock(64), nn.MaxPool2d(2))
        self.trans2 = nn.Sequential(nn.Conv2d(64, 128, 1), nn.BatchNorm2d(128), nn.ReLU())
        self.layer3 = nn.Sequential(ResidualBlock(128), ResidualBlock(128), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))
    def forward(self, x):
        x = self.stem(x); x = self.layer1(x); x = self.trans1(x)
        x = self.layer2(x); x = self.trans2(x); x = self.layer3(x)
        return self.classifier(x)


# ========== Data Loaders ==========

def get_digits(outlier_fraction=0.0, seed=42):
    X, y = load_digits(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    if outlier_fraction > 0:
        rng = np.random.RandomState(seed)
        n = int(len(y) * outlier_fraction)
        idx = rng.choice(len(y), n, replace=False)
        y[idx] = (y[idx] + rng.randint(1, 10, n)) % 10
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    X_v, X_te, y_v, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=seed, stratify=y_tmp)
    def mk(X, y, shuffle=True):
        return DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32),
                                        torch.tensor(y, dtype=torch.long)), batch_size=64, shuffle=shuffle)
    return mk(X_tr, y_tr), mk(X_v, y_v, False), mk(X_te, y_te, False)


def get_cifar10_small(size=10000):
    tr = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4),
                              transforms.ToTensor(), transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.2435,0.2616))])
    te = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.2435,0.2616))])
    train_full = datasets.CIFAR10(root="./data", train=True, download=True, transform=tr)
    test_full = datasets.CIFAR10(root="./data", train=False, download=True, transform=te)
    rng = np.random.RandomState(42)
    train_full = Subset(train_full, rng.choice(len(train_full), size, replace=False))
    n = len(train_full); nv = int(n * 0.15)
    tr_ds, v_ds = torch.utils.data.random_split(train_full, [n-nv, nv], generator=torch.Generator().manual_seed(42))
    return (DataLoader(tr_ds, 128, shuffle=True, num_workers=0),
            DataLoader(v_ds, 128, num_workers=0),
            DataLoader(test_full, 128, num_workers=0))


# ========== Training ==========

def train_and_eval(model, train_loader, val_loader, test_loader, criterion, epochs, lr, device):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for epoch in range(epochs):
        model.train()
        tl, c, t = 0, 0, 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            loss.backward(); optimizer.step()
            tl += loss.item()*y_b.size(0); c += (out.argmax(1)==y_b).sum().item(); t += y_b.size(0)
        history["train_loss"].append(tl/t); history["train_acc"].append(c/t)
        model.eval()
        vl, c, t = 0, 0, 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                out = model(X_b)
                loss = criterion(out, y_b)
                vl += loss.item()*y_b.size(0); c += (out.argmax(1)==y_b).sum().item(); t += y_b.size(0)
        history["val_loss"].append(vl/t); history["val_acc"].append(c/t)

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(device)
            preds.extend(model(X_b).argmax(1).cpu().numpy())
            labels.extend(y_b.numpy())
    test_acc = accuracy_score(labels, preds)
    test_f1 = f1_score(labels, preds, average="macro")
    test_mae = mean_absolute_error(labels, preds)
    return history, test_acc, test_f1, test_mae


def run_part_d():
    print("=" * 60)
    print("PART D: Custom Loss Function (Symmetric Huber Cross-Entropy)")
    print("=" * 60)
    print("\nL_SHCE = alpha * CE(y, logits) + (1-alpha) * SmoothL1(one_hot(y), softmax(logits))")
    print("alpha=0.7, beta=0.1\n")

    losses = {
        "CrossEntropy": nn.CrossEntropyLoss(),
        "SHCE (custom)": SymmetricHuberCE(alpha=0.7, beta=0.1),
    }

    all_results = {}
    all_histories = {}

    # ==========================================
    # Part A architectures (tabular, clean data)
    # ==========================================
    print("--- Part A Architectures (Digits, clean) ---")
    tr, vl, te = get_digits(outlier_fraction=0.0)
    for arch_name, ModelClass in [("Shallow", ShallowNet), ("Deep", DeepNet)]:
        for loss_name, criterion in losses.items():
            label = f"A: {arch_name} + {loss_name}"
            torch.manual_seed(42); np.random.seed(42)
            model = ModelClass()
            h, tacc, tf1, tmae = train_and_eval(model, tr, vl, te, criterion, epochs=200, lr=0.005, device="cpu")
            all_results[label] = {"test_acc": tacc, "test_f1": tf1, "test_mae": tmae}
            all_histories[label] = h
            print(f"  {label}: Acc={tacc:.4f}, F1={tf1:.4f}, MAE={tmae:.4f}")

    # ==========================================
    # Part B architecture (tabular, with outliers)
    # ==========================================
    print("\n--- Part B Architecture (Digits, 15% outliers) ---")
    tr_noisy, vl_noisy, te_noisy = get_digits(outlier_fraction=0.15)
    for loss_name, criterion in losses.items():
        label = f"B: TabularNet+15%noise + {loss_name}"
        torch.manual_seed(42); np.random.seed(42)
        model = TabularNet()
        h, tacc, tf1, tmae = train_and_eval(model, tr_noisy, vl_noisy, te_noisy, criterion, epochs=200, lr=0.005, device="cpu")
        all_results[label] = {"test_acc": tacc, "test_f1": tf1, "test_mae": tmae}
        all_histories[label] = h
        print(f"  {label}: Acc={tacc:.4f}, F1={tf1:.4f}")

    # Also test on clean data for Part B
    print("\n--- Part B Architecture (Digits, clean) ---")
    for loss_name, criterion in losses.items():
        label = f"B: TabularNet+clean + {loss_name}"
        torch.manual_seed(42); np.random.seed(42)
        model = TabularNet()
        h, tacc, tf1, tmae = train_and_eval(model, tr, vl, te, criterion, epochs=200, lr=0.005, device="cpu")
        all_results[label] = {"test_acc": tacc, "test_f1": tf1, "test_mae": tmae}
        all_histories[label] = h
        print(f"  {label}: Acc={tacc:.4f}, F1={tf1:.4f}")

    # ==========================================
    # Part C architectures (CNN on CIFAR-10)
    # ==========================================
    print("\n--- Part C Architectures (CIFAR-10) ---")
    tr_c, vl_c, te_c = get_cifar10_small()
    for arch_name, ModelClass in [("ShallowCNN", ShallowCNN), ("DeepCNN", DeepCNN), ("ResidualCNN", ResidualCNN)]:
        for loss_name, criterion in losses.items():
            label = f"C: {arch_name} + {loss_name}"
            torch.manual_seed(42)
            model = ModelClass()
            h, tacc, tf1, tmae = train_and_eval(model, tr_c, vl_c, te_c, criterion, epochs=20, lr=0.001, device=DEVICE)
            all_results[label] = {"test_acc": tacc, "test_f1": tf1, "test_mae": tmae}
            all_histories[label] = h
            print(f"  {label}: Acc={tacc:.4f}, F1={tf1:.4f}")

    # ==========================================
    # Alpha ablation study
    # ==========================================
    print("\n--- Alpha Ablation Study (ResidualCNN on CIFAR-10) ---")
    alphas = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
    ablation_results = {}
    for alpha in alphas:
        criterion = SymmetricHuberCE(alpha=alpha, beta=0.1) if alpha < 1.0 else nn.CrossEntropyLoss()
        torch.manual_seed(42)
        model = ResidualCNN()
        _, tacc, tf1, _ = train_and_eval(model, tr_c, vl_c, te_c, criterion, epochs=15, lr=0.001, device=DEVICE)
        ablation_results[alpha] = tacc
        lbl = f"alpha={alpha:.1f}" if alpha < 1.0 else "alpha=1.0 (pure CE)"
        print(f"  {lbl}: Acc={tacc:.4f}")

    # ==========================================
    # Plots
    # ==========================================

    # Plot 1: Tabular comparisons
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    tab_labels = [l for l in all_histories if l.startswith("A:") or l.startswith("B:")]
    for label in tab_labels:
        h = all_histories[label]
        axes[0].plot(h["val_acc"], label=label)
    axes[0].set_title("Part D: Tabular Val Accuracy"); axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy"); axes[0].legend(fontsize=6)

    # CNN comparisons
    cnn_labels = [l for l in all_histories if l.startswith("C:")]
    for label in cnn_labels:
        h = all_histories[label]
        axes[1].plot(h["val_acc"], label=label)
    axes[1].set_title("Part D: CNN Val Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy"); axes[1].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_curves.png"), dpi=150)
    plt.close()

    # Plot 2: Bar chart comparison (CE vs SHCE grouped)
    fig, ax = plt.subplots(figsize=(12, 6))
    labels_list = list(all_results.keys())
    accs = [all_results[l]["test_acc"] for l in labels_list]
    colors = ["steelblue" if "CrossEntropy" in l else "coral" for l in labels_list]
    ax.barh(range(len(labels_list)), accs, color=colors)
    ax.set_yticks(range(len(labels_list))); ax.set_yticklabels(labels_list, fontsize=7)
    ax.set_xlabel("Test Accuracy"); ax.set_title("Part D: SHCE (coral) vs CrossEntropy (blue)")
    for i, v in enumerate(accs):
        ax.text(v + 0.003, i, f"{v:.4f}", va='center', fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_bar.png"), dpi=150)
    plt.close()

    # Plot 3: Alpha ablation
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(ablation_results.keys()), list(ablation_results.values()), marker='o', color='teal')
    ax.set_xlabel("Alpha (CE weight)"); ax.set_ylabel("Test Accuracy")
    ax.set_title("Alpha Ablation: SHCE on ResidualCNN (CIFAR-10)")
    ax.grid(True, alpha=0.3)
    for a, acc in ablation_results.items():
        ax.annotate(f"{acc:.4f}", (a, acc), textcoords="offset points", xytext=(0, 10), fontsize=8, ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_ablation.png"), dpi=150)
    plt.close()

    # ---- Summary ----
    print("\n--- Part D: Full Summary ---")
    print(f"{'Config':<45} {'Test Acc':>9} {'Test F1':>8} {'MAE':>6}")
    print("-" * 70)
    for label, r in all_results.items():
        print(f"{label:<45} {r['test_acc']:>9.4f} {r['test_f1']:>8.4f} {r['test_mae']:>6.2f}")

    print(f"\nPlots saved to {RESULTS_DIR}/part_d_curves.png, part_d_bar.png, part_d_ablation.png")
    return all_results


if __name__ == "__main__":
    run_part_d()
