"""
Part C: Convolutional Networks and Residual Connections on CIFAR-10
Architectures:
  1. Shallow CNN (3 conv layers, no skip)
  2. Deep CNN (10 conv layers, plain, no skip)
  3. Residual CNN (10 conv layers, with skip connections)
Loss functions: CrossEntropy, MSE (regression-style)
Includes: gradient norm tracking, confusion matrices, overfitting analysis, per-class F1
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, confusion_matrix, ConfusionMatrixDisplay, classification_report
import numpy as np
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 30
BATCH_SIZE = 128
SUBSET_SIZE = 15000  # set to None for full 50k dataset


def get_cifar10():
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_full = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    test_full = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

    if SUBSET_SIZE:
        rng = np.random.RandomState(42)
        train_idx = rng.choice(len(train_full), min(SUBSET_SIZE, len(train_full)), replace=False)
        train_full = Subset(train_full, train_idx)

    # Split train into train/val (85/15)
    n = len(train_full)
    n_val = int(n * 0.15)
    train_ds, val_ds = torch.utils.data.random_split(train_full, [n - n_val, n_val],
                                                       generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_full, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck']

# ---- Architectures ----

class ShallowCNN(nn.Module):
    """3 conv layers, no skip connections."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class DeepCNN(nn.Module):
    """10 conv layers, plain (no skip connections)."""
    def __init__(self, num_classes=10):
        super().__init__()
        layers = []
        in_ch = 3
        # 10 conv layers: [32,32,32, 64,64,64, 128,128,128,128]
        channels = [32, 32, 32, 64, 64, 64, 128, 128, 128, 128]
        for i, out_ch in enumerate(channels):
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU()]
            if i in [2, 5, 8]:  # pool after layers 3, 6, 9
                layers.append(nn.MaxPool2d(2))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.block(x) + x)


class ResidualCNN(nn.Module):
    """~10 conv layers with skip connections (same depth as DeepCNN)."""
    def __init__(self, num_classes=10):
        super().__init__()
        # stem: 1 conv
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        )
        # 2 conv (ResBlock) + pool
        self.layer1 = nn.Sequential(ResidualBlock(32), nn.MaxPool2d(2))
        # transition 1->64, 2 conv (ResBlock) + pool
        self.trans1 = nn.Sequential(nn.Conv2d(32, 64, 1), nn.BatchNorm2d(64), nn.ReLU())
        self.layer2 = nn.Sequential(ResidualBlock(64), nn.MaxPool2d(2))
        # transition 64->128, 2x ResBlock + pool
        self.trans2 = nn.Sequential(nn.Conv2d(64, 128, 1), nn.BatchNorm2d(128), nn.ReLU())
        self.layer3 = nn.Sequential(ResidualBlock(128), ResidualBlock(128), nn.MaxPool2d(2))
        # total conv layers: 1(stem) + 2(l1) + 1(t1) + 2(l2) + 1(t2) + 4(l3) = 11
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.trans1(x)
        x = self.layer2(x)
        x = self.trans2(x)
        x = self.layer3(x)
        return self.classifier(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def compute_gradient_norm(model):
    """Compute total gradient L2 norm across all parameters."""
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def make_criterion(name, num_classes=10):
    """Returns (criterion, needs_onehot)."""
    if name == "CrossEntropy":
        return nn.CrossEntropyLoss(), False
    elif name == "MSE":
        return nn.MSELoss(), True
    raise ValueError(name)


def train_model(model, train_loader, val_loader, criterion, needs_onehot,
                epochs=EPOCHS, lr=0.001, num_classes=10):
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "grad_norm": []}

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        epoch_grad_norms = []
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            out = model(X_b)
            if needs_onehot:
                target = torch.zeros(y_b.size(0), num_classes, device=DEVICE)
                target.scatter_(1, y_b.unsqueeze(1), 1.0)
                loss = criterion(out, target)
            else:
                loss = criterion(out, y_b)
            loss.backward()
            epoch_grad_norms.append(compute_gradient_norm(model))
            optimizer.step()
            total_loss += loss.item() * y_b.size(0)
            correct += (out.argmax(1) == y_b).sum().item()
            total += y_b.size(0)
        scheduler.step()
        history["train_loss"].append(total_loss / total)
        history["train_acc"].append(correct / total)
        history["grad_norm"].append(np.mean(epoch_grad_norms))

        model.eval()
        vloss, correct, total = 0, 0, 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                out = model(X_b)
                if needs_onehot:
                    target = torch.zeros(y_b.size(0), num_classes, device=DEVICE)
                    target.scatter_(1, y_b.unsqueeze(1), 1.0)
                    loss = criterion(out, target)
                else:
                    loss = criterion(out, y_b)
                vloss += loss.item() * y_b.size(0)
                correct += (out.argmax(1) == y_b).sum().item()
                total += y_b.size(0)
        history["val_loss"].append(vloss / total)
        history["val_acc"].append(correct / total)
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs} - train_acc: {history['train_acc'][-1]:.4f}, "
                  f"val_acc: {history['val_acc'][-1]:.4f}, grad_norm: {history['grad_norm'][-1]:.4f}")

    return history


def evaluate(model, loader):
    model = model.to(DEVICE)
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b = X_b.to(DEVICE)
            preds_all.extend(model(X_b).argmax(1).cpu().numpy())
            labels_all.extend(y_b.numpy())
    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, average="macro")
    mae = mean_absolute_error(labels_all, preds_all)
    return acc, f1, mae, np.array(labels_all), np.array(preds_all)


def epochs_to_convergence(acc_curve, threshold_frac=0.95):
    final = max(acc_curve)
    target = threshold_frac * final
    for i, a in enumerate(acc_curve):
        if a >= target:
            return i + 1
    return len(acc_curve)


def run_part_c():
    print("=" * 60)
    print("PART C: CNN Architectures on CIFAR-10")
    print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Subset: {SUBSET_SIZE or 'Full'}")
    print("=" * 60)

    train_loader, val_loader, test_loader = get_cifar10()

    architectures = {
        "Shallow CNN (3 conv)": ShallowCNN,
        "Deep CNN (10 conv, plain)": DeepCNN,
        "Residual CNN (11 conv, skip)": ResidualCNN,
    }
    loss_fns = {"CrossEntropy": "CrossEntropy", "MSE": "MSE"}

    results = {}
    all_histories = {}
    best_models = {}

    for arch_name, ModelClass in architectures.items():
        model_tmp = ModelClass()
        print(f"\n  {arch_name}: {count_params(model_tmp)} parameters")

    for arch_name, ModelClass in architectures.items():
        for loss_name in loss_fns:
            label = f"{arch_name} + {loss_name}"
            print(f"\nTraining: {label}")
            torch.manual_seed(42)
            model = ModelClass()
            criterion, needs_onehot = make_criterion(loss_name)
            h = train_model(model, train_loader, val_loader, criterion, needs_onehot)
            acc, f1, mae, labels, preds = evaluate(model, test_loader)
            val_acc, val_f1, val_mae, _, _ = evaluate(model, val_loader)
            conv_ep = epochs_to_convergence(h["val_acc"])
            gap = h["train_acc"][-1] - h["val_acc"][-1]
            results[label] = {
                "params": count_params(model), "val_acc": val_acc, "test_acc": acc,
                "test_f1": f1, "test_mae": mae, "conv_epoch": conv_ep,
                "overfit_gap": gap,
            }
            all_histories[label] = h
            best_models[label] = (model, labels, preds)
            print(f"  Test Acc: {acc:.4f} | F1: {f1:.4f} | MAE: {mae:.4f} | "
                  f"Conv@Ep: {conv_ep} | Overfit Gap: {gap:.4f}")

    # ---- Summary Table ----
    print("\n--- Part C Summary ---")
    print(f"{'Model':<40} {'Params':>8} {'Test Acc':>9} {'Test F1':>8} {'MAE':>6} {'Conv':>5} {'Gap':>6}")
    print("-" * 85)
    for label, r in results.items():
        print(f"{label:<40} {r['params']:>8} {r['test_acc']:>9.4f} {r['test_f1']:>8.4f} "
              f"{r['test_mae']:>6.2f} {r['conv_epoch']:>5} {r['overfit_gap']:>6.4f}")

    # ---- Per-class report for best model ----
    best_label = max(results, key=lambda k: results[k]["test_acc"])
    _, best_labels, best_preds = best_models[best_label]
    print(f"\n--- Per-Class Report ({best_label}) ---")
    print(classification_report(best_labels, best_preds, target_names=CIFAR_CLASSES))

    # ---- Plot 1: Loss + accuracy curves ----
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for label, h in all_histories.items():
        axes[0, 0].plot(h["train_loss"], label=f"{label} (train)")
        axes[0, 0].plot(h["val_loss"], "--", label=f"{label} (val)")
    axes[0, 0].set_title("Loss Curves"); axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss"); axes[0, 0].legend(fontsize=5)

    for label, h in all_histories.items():
        axes[0, 1].plot(h["train_acc"], label=f"{label} (train)")
        axes[0, 1].plot(h["val_acc"], "--", label=f"{label} (val)")
    axes[0, 1].set_title("Accuracy Curves"); axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy"); axes[0, 1].legend(fontsize=5)

    # Gradient norms
    for label, h in all_histories.items():
        axes[1, 0].plot(h["grad_norm"], label=label)
    axes[1, 0].set_title("Gradient Norms (avg per epoch)"); axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("L2 Norm"); axes[1, 0].legend(fontsize=5)

    # Overfitting gap
    for label, h in all_histories.items():
        gap = [t - v for t, v in zip(h["train_acc"], h["val_acc"])]
        axes[1, 1].plot(gap, label=label)
    axes[1, 1].set_title("Overfitting Gap (Train - Val Acc)"); axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Gap"); axes[1, 1].legend(fontsize=5)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_c_curves.png"), dpi=150)
    plt.close()

    # ---- Plot 2: Bar chart comparison ----
    fig, ax = plt.subplots(figsize=(12, 5))
    labels_list = list(results.keys())
    accs = [results[l]["test_acc"] for l in labels_list]
    ax.barh(range(len(labels_list)), accs, color='steelblue')
    ax.set_yticks(range(len(labels_list)))
    ax.set_yticklabels(labels_list, fontsize=8)
    ax.set_xlabel("Test Accuracy"); ax.set_title("Part C: Test Accuracy Comparison")
    for i, v in enumerate(accs):
        ax.text(v + 0.005, i, f"{v:.4f}", va='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_c_bar.png"), dpi=150)
    plt.close()

    # ---- Plot 3: Confusion matrices (CE models only) ----
    ce_models = {k: v for k, v in best_models.items() if "CrossEntropy" in k}
    fig, axes = plt.subplots(1, len(ce_models), figsize=(7 * len(ce_models), 6))
    if len(ce_models) == 1:
        axes = [axes]
    for idx, (label, (_, lbls, preds)) in enumerate(ce_models.items()):
        cm = confusion_matrix(lbls, preds)
        disp = ConfusionMatrixDisplay(cm, display_labels=CIFAR_CLASSES)
        disp.plot(ax=axes[idx], colorbar=False, cmap='Blues', xticks_rotation=45)
        axes[idx].set_title(label, fontsize=9)
    plt.suptitle("Part C: Confusion Matrices (CrossEntropy)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_c_confusion.png"), dpi=150)
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/part_c_curves.png, part_c_bar.png, part_c_confusion.png")
    return results


if __name__ == "__main__":
    run_part_c()
