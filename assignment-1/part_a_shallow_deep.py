"""
Part A: Shallow vs Deep Networks on Tabular Data
Dataset: sklearn Digits (1797 samples, 64 features, 10 classes)
- Shallow: 1 hidden layer (wide)
- Deep: 7 hidden layers (narrow), roughly same parameter budget
- Loss functions: CrossEntropy, MSE, Huber
- Metrics: Accuracy, Macro-F1, MAE
- 3 seeds for mean +/- std
- Confusion matrices, convergence speed, overfitting gap analysis
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

NUM_CLASSES = 10
INPUT_DIM = 64
EPOCHS = 200
SEEDS = [42, 123, 7]


def get_data(seed=42):
    X, y = load_digits(return_X_y=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp)

    def to_loader(X, y, shuffle=True):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=64, shuffle=shuffle)

    return to_loader(X_train, y_train), to_loader(X_val, y_val, shuffle=False), to_loader(X_test, y_test, shuffle=False)


class ShallowNet(nn.Module):
    """1 hidden layer, wide."""
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=128, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class DeepNet(nn.Module):
    """7 hidden layers, narrow to match parameter budget."""
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=24, num_classes=NUM_CLASSES, num_layers=7):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def make_criterion(name):
    """Returns (criterion, needs_onehot)."""
    if name == "CrossEntropy":
        return nn.CrossEntropyLoss(), False
    elif name == "MSE":
        return nn.MSELoss(), True
    elif name == "Huber":
        return nn.SmoothL1Loss(), True
    raise ValueError(name)


def train_model(model, train_loader, val_loader, criterion, needs_onehot, epochs=EPOCHS, lr=0.005):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            out = model(X_b)
            if needs_onehot:
                target = torch.zeros(y_b.size(0), NUM_CLASSES)
                target.scatter_(1, y_b.unsqueeze(1), 1.0)
                loss = criterion(out, target)
            else:
                loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y_b.size(0)
            correct += (out.argmax(1) == y_b).sum().item()
            total += y_b.size(0)
        history["train_loss"].append(total_loss / total)
        history["train_acc"].append(correct / total)

        model.eval()
        vloss, correct, total = 0, 0, 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                out = model(X_b)
                if needs_onehot:
                    target = torch.zeros(y_b.size(0), NUM_CLASSES)
                    target.scatter_(1, y_b.unsqueeze(1), 1.0)
                    loss = criterion(out, target)
                else:
                    loss = criterion(out, y_b)
                vloss += loss.item() * y_b.size(0)
                correct += (out.argmax(1) == y_b).sum().item()
                total += y_b.size(0)
        history["val_loss"].append(vloss / total)
        history["val_acc"].append(correct / total)

    return history


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            all_preds.extend(model(X_b).argmax(1).numpy())
            all_labels.extend(y_b.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    mae = mean_absolute_error(all_labels, all_preds)
    return acc, f1, mae, np.array(all_labels), np.array(all_preds)


def epochs_to_convergence(acc_curve, threshold_frac=0.95):
    """Epochs to reach threshold_frac of final accuracy."""
    final = max(acc_curve)
    target = threshold_frac * final
    for i, a in enumerate(acc_curve):
        if a >= target:
            return i + 1
    return len(acc_curve)


def run_part_a():
    print("=" * 60)
    print("PART A: Shallow vs Deep Networks (Digits Dataset)")
    print("=" * 60)

    loss_names = ["CrossEntropy", "MSE", "Huber"]
    architectures = {"Shallow (1 layer)": ShallowNet, "Deep (7 layers)": DeepNet}

    # Print parameter budgets
    for arch_name, ModelClass in architectures.items():
        m = ModelClass()
        print(f"  {arch_name}: {count_params(m)} parameters")

    # Multi-seed experiments
    all_metrics = {}  # label -> list of (acc, f1, mae) over seeds
    all_histories = {}  # label -> list of histories over seeds
    best_models = {}  # label -> (model, preds, labels) from last seed

    for arch_name, ModelClass in architectures.items():
        for loss_name in loss_names:
            label = f"{arch_name} + {loss_name}"
            all_metrics[label] = []
            all_histories[label] = []

            for seed in SEEDS:
                torch.manual_seed(seed)
                np.random.seed(seed)
                train_loader, val_loader, test_loader = get_data(seed=seed)
                criterion, needs_onehot = make_criterion(loss_name)
                model = ModelClass()
                h = train_model(model, train_loader, val_loader, criterion, needs_onehot)
                acc, f1, mae, labels, preds = evaluate(model, test_loader)
                all_metrics[label].append((acc, f1, mae))
                all_histories[label].append(h)
                best_models[label] = (model, labels, preds)

    # ---- Print summary with mean +/- std ----
    print(f"\n{'Model':<35} {'Acc (mean±std)':>18} {'F1 (mean±std)':>18} {'MAE (mean±std)':>18} {'Conv. Epoch':>12}")
    print("-" * 105)
    for label in all_metrics:
        accs = [m[0] for m in all_metrics[label]]
        f1s = [m[1] for m in all_metrics[label]]
        maes = [m[2] for m in all_metrics[label]]
        # Convergence: average epochs to 95% of final val acc across seeds
        conv_epochs = [epochs_to_convergence(h["val_acc"]) for h in all_histories[label]]
        print(f"{label:<35} {np.mean(accs):.4f}±{np.std(accs):.4f}     "
              f"{np.mean(f1s):.4f}±{np.std(f1s):.4f}     "
              f"{np.mean(maes):.4f}±{np.std(maes):.4f}     "
              f"{np.mean(conv_epochs):>8.1f}")

    # ---- Overfitting analysis ----
    print("\n--- Overfitting Analysis (Train-Val Accuracy Gap at Final Epoch) ---")
    print(f"{'Model':<35} {'Train Acc':>10} {'Val Acc':>10} {'Gap':>8}")
    for label in all_histories:
        # Use last seed's history
        h = all_histories[label][-1]
        train_final = h["train_acc"][-1]
        val_final = h["val_acc"][-1]
        gap = train_final - val_final
        print(f"{label:<35} {train_final:>10.4f} {val_final:>10.4f} {gap:>8.4f}")

    # ---- Plot learning curves (use last seed) ----
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Loss curves
    for label in all_histories:
        h = all_histories[label][-1]
        axes[0, 0].plot(h["train_loss"], label=f"{label} (train)")
        axes[0, 0].plot(h["val_loss"], "--", label=f"{label} (val)")
    axes[0, 0].set_title("Training & Validation Loss"); axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss"); axes[0, 0].legend(fontsize=6)

    # Accuracy curves
    for label in all_histories:
        h = all_histories[label][-1]
        axes[0, 1].plot(h["train_acc"], label=f"{label} (train)")
        axes[0, 1].plot(h["val_acc"], "--", label=f"{label} (val)")
    axes[0, 1].set_title("Training & Validation Accuracy"); axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy"); axes[0, 1].legend(fontsize=6)

    # Overfitting gap over time
    for label in all_histories:
        h = all_histories[label][-1]
        gap = [t - v for t, v in zip(h["train_acc"], h["val_acc"])]
        axes[1, 0].plot(gap, label=label)
    axes[1, 0].set_title("Overfitting Gap (Train - Val Accuracy)"); axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Gap"); axes[1, 0].legend(fontsize=6)
    axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)

    # Convergence speed bar chart
    conv_data = {}
    for label in all_histories:
        conv_data[label] = np.mean([epochs_to_convergence(h["val_acc"]) for h in all_histories[label]])
    names = list(conv_data.keys())
    vals = list(conv_data.values())
    axes[1, 1].barh(range(len(names)), vals, color='steelblue')
    axes[1, 1].set_yticks(range(len(names))); axes[1, 1].set_yticklabels(names, fontsize=7)
    axes[1, 1].set_xlabel("Epochs to 95% of Final Val Acc")
    axes[1, 1].set_title("Convergence Speed")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_a_curves.png"), dpi=150)
    plt.close()

    # ---- Confusion matrices ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    idx = 0
    for label in best_models:
        _, labels, preds = best_models[label]
        row, col = divmod(idx, 3)
        cm = confusion_matrix(labels, preds)
        disp = ConfusionMatrixDisplay(cm)
        disp.plot(ax=axes[row, col], colorbar=False, cmap='Blues')
        axes[row, col].set_title(label, fontsize=9)
        idx += 1
    plt.suptitle("Part A: Confusion Matrices (Test Set)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_a_confusion.png"), dpi=150)
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/part_a_curves.png and part_a_confusion.png")
    return all_metrics


if __name__ == "__main__":
    run_part_a()
