"""
Part B: Loss Function Experiments on Tabular Data (Digits dataset)
Tests 5 loss functions: CrossEntropy, MSE, MAE, Huber, Quantile (Pinball)
Analysis: robustness across multiple outlier levels, convergence speed, stability
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

NUM_CLASSES = 10
INPUT_DIM = 64
EPOCHS = 200


class TabularNet(nn.Module):
    """3-layer MLP for tabular data."""
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=64, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class QuantileLoss(nn.Module):
    """Pinball / quantile loss for classification via one-hot targets.
    For quantile q, penalizes over-prediction and under-prediction asymmetrically.
    L = mean( max(q * e, (q-1) * e) ) where e = target - prediction.
    At q=0.5 this approximates MAE/2."""
    def __init__(self, quantile=0.5):
        super().__init__()
        self.q = quantile

    def forward(self, pred, target):
        error = target - pred
        return torch.mean(torch.max(self.q * error, (self.q - 1) * error))


def get_data(outlier_fraction=0.0, seed=42):
    X, y = load_digits(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    if outlier_fraction > 0:
        rng = np.random.RandomState(seed)
        n_outliers = int(len(y) * outlier_fraction)
        idx = rng.choice(len(y), n_outliers, replace=False)
        y[idx] = (y[idx] + rng.randint(1, NUM_CLASSES, n_outliers)) % NUM_CLASSES
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, random_state=seed)
    X_v, X_te, y_v, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=seed)

    def mk(X, y, shuffle=True):
        return DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32),
                                        torch.tensor(y, dtype=torch.long)), batch_size=64, shuffle=shuffle)
    return mk(X_tr, y_tr), mk(X_v, y_v, False), mk(X_te, y_te, False)


def make_criterion(name):
    if name == "CrossEntropy":
        return nn.CrossEntropyLoss(), False
    elif name == "MSE":
        return nn.MSELoss(), True
    elif name == "MAE":
        return nn.L1Loss(), True
    elif name == "Huber":
        return nn.SmoothL1Loss(), True
    elif name == "Quantile":
        return QuantileLoss(quantile=0.5), True
    raise ValueError(name)


def train_model(model, train_loader, val_loader, criterion, needs_onehot, epochs=EPOCHS, lr=0.005):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "loss_variance": []}  # track stability

    recent_losses = []
    for epoch in range(epochs):
        model.train()
        batch_losses = []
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
            batch_losses.append(loss.item())
            total_loss += loss.item() * y_b.size(0)
            correct += (out.argmax(1) == y_b).sum().item()
            total += y_b.size(0)
        history["train_loss"].append(total_loss / total)
        history["train_acc"].append(correct / total)
        # Stability: variance of batch losses within this epoch
        history["loss_variance"].append(np.var(batch_losses) if len(batch_losses) > 1 else 0)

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
    preds_all, labels_all = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            preds_all.extend(model(X_b).argmax(1).numpy())
            labels_all.extend(y_b.numpy())
    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, average="macro")
    mae = mean_absolute_error(labels_all, preds_all)
    return acc, f1, mae


def epochs_to_convergence(acc_curve, threshold_frac=0.95):
    final = max(acc_curve)
    target = threshold_frac * final
    for i, a in enumerate(acc_curve):
        if a >= target:
            return i + 1
    return len(acc_curve)


def run_part_b():
    print("=" * 60)
    print("PART B: Loss Function Experiments (Digits Dataset)")
    print("=" * 60)

    loss_names = ["CrossEntropy", "MSE", "MAE", "Huber", "Quantile"]
    outlier_fractions = [0.0, 0.05, 0.10, 0.20, 0.30]
    seeds = [42, 123, 7]

    # Store results: {(loss_name, frac): [(acc, f1, mae), ...]}
    all_results = {}
    # Store histories for detailed plots (clean data only, last seed)
    clean_histories = {}
    stability_data = {}  # loss_name -> avg loss variance

    for frac in outlier_fractions:
        tag = "clean" if frac == 0 else f"{int(frac*100)}pct_outliers"
        print(f"\n--- Dataset: {tag} ---")
        for loss_name in loss_names:
            key = (loss_name, frac)
            all_results[key] = []
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                train_loader, val_loader, test_loader = get_data(outlier_fraction=frac, seed=seed)
                criterion, needs_onehot = make_criterion(loss_name)
                model = TabularNet()
                h = train_model(model, train_loader, val_loader, criterion, needs_onehot)
                acc, f1, mae = evaluate(model, test_loader)
                all_results[key].append((acc, f1, mae))

                if frac == 0.0:
                    clean_histories[loss_name] = h
                    # Average loss variance over training as stability metric
                    stability_data[loss_name] = np.mean(h["loss_variance"])

            accs = [r[0] for r in all_results[key]]
            print(f"  {loss_name:<15} Acc: {np.mean(accs):.4f}±{np.std(accs):.4f}")

    # ---- Summary table ----
    print("\n--- Part B: Full Results (mean±std over 3 seeds) ---")
    print(f"{'Loss':<15} {'Outlier%':>8} {'Acc':>14} {'F1':>14} {'MAE':>14}")
    print("-" * 70)
    for frac in outlier_fractions:
        for loss_name in loss_names:
            key = (loss_name, frac)
            accs = [r[0] for r in all_results[key]]
            f1s = [r[1] for r in all_results[key]]
            maes = [r[2] for r in all_results[key]]
            print(f"{loss_name:<15} {frac*100:>7.0f}%  "
                  f"{np.mean(accs):.4f}±{np.std(accs):.4f}  "
                  f"{np.mean(f1s):.4f}±{np.std(f1s):.4f}  "
                  f"{np.mean(maes):.4f}±{np.std(maes):.4f}")
        if frac < outlier_fractions[-1]:
            print()

    # ---- Convergence speed ----
    print("\n--- Convergence Speed (epochs to 95% of final val acc, clean data) ---")
    for loss_name in loss_names:
        if loss_name in clean_histories:
            ep = epochs_to_convergence(clean_histories[loss_name]["val_acc"])
            print(f"  {loss_name:<15}: {ep} epochs")

    # ---- Stability ----
    print("\n--- Training Stability (mean batch loss variance, clean data) ---")
    for loss_name in loss_names:
        if loss_name in stability_data:
            print(f"  {loss_name:<15}: {stability_data[loss_name]:.6f}")

    # ---- Plot 1: Clean data learning curves ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ln in loss_names:
        if ln in clean_histories:
            h = clean_histories[ln]
            axes[0].plot(h["train_loss"], label=f"{ln} train")
            axes[0].plot(h["val_loss"], "--", label=f"{ln} val")
    axes[0].set_title("Loss Curves (Clean Data)"); axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss"); axes[0].legend(fontsize=7)

    for ln in loss_names:
        if ln in clean_histories:
            axes[1].plot(clean_histories[ln]["val_acc"], label=ln)
    axes[1].set_title("Val Accuracy (Clean Data)"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy"); axes[1].legend(fontsize=7)

    # Stability plot
    for ln in loss_names:
        if ln in clean_histories:
            axes[2].plot(clean_histories[ln]["loss_variance"], label=ln)
    axes[2].set_title("Batch Loss Variance (Stability)"); axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Variance"); axes[2].legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_b_clean.png"), dpi=150)
    plt.close()

    # ---- Plot 2: Robustness degradation curves ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ln in loss_names:
        accs_by_frac = []
        for frac in outlier_fractions:
            key = (ln, frac)
            accs_by_frac.append(np.mean([r[0] for r in all_results[key]]))
        axes[0].plot([f * 100 for f in outlier_fractions], accs_by_frac, marker='o', label=ln)
    axes[0].set_title("Robustness: Accuracy vs Outlier Level")
    axes[0].set_xlabel("Outlier Fraction (%)"); axes[0].set_ylabel("Test Accuracy")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Accuracy drop from clean
    for ln in loss_names:
        clean_acc = np.mean([r[0] for r in all_results[(ln, 0.0)]])
        drops = []
        for frac in outlier_fractions:
            noisy_acc = np.mean([r[0] for r in all_results[(ln, frac)]])
            drops.append(clean_acc - noisy_acc)
        axes[1].plot([f * 100 for f in outlier_fractions], drops, marker='s', label=ln)
    axes[1].set_title("Accuracy Drop from Clean Baseline")
    axes[1].set_xlabel("Outlier Fraction (%)"); axes[1].set_ylabel("Accuracy Drop")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_b_robustness.png"), dpi=150)
    plt.close()

    # ---- Plot 3: Convergence speed bar chart ----
    fig, ax = plt.subplots(figsize=(8, 4))
    conv_epochs = []
    for ln in loss_names:
        if ln in clean_histories:
            conv_epochs.append(epochs_to_convergence(clean_histories[ln]["val_acc"]))
        else:
            conv_epochs.append(0)
    bars = ax.bar(loss_names, conv_epochs, color='teal')
    ax.set_ylabel("Epochs to 95% of Final Val Acc")
    ax.set_title("Convergence Speed Comparison")
    for bar, val in zip(bars, conv_epochs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, str(val), ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_b_convergence.png"), dpi=150)
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/part_b_clean.png, part_b_robustness.png, part_b_convergence.png")
    return all_results


if __name__ == "__main__":
    run_part_b()
