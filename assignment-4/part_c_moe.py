"""
DNN Assignment 4 - Part C: Mixture of Experts with Trainable Router/Gating
Uses K=4 expert classifiers from Assignment 3 with a learned gating network.

Experts:
  A: SmallResNet (ResNet-like)
  B: SmallInceptionNet (Inception-like)
  C: SmallSqueezeNet (Fire/Squeeze-like)
  D: SuperNetwork (Hybrid)

MoE: z(x) = sum_i g_i(x) * z_i(x), prediction = argmax(z(x))

Produces:
  - Expert training curves and individual accuracies
  - Soft MoE (weighted sum) training and accuracy
  - Top-k sparse gating with load balancing loss
  - Oracle performance analysis (upper bound)
  - Expert diversity and agreement analysis
  - Gating weight distributions and per-class specialization
  - Gating entropy analysis
  - Ablation: uniform gating vs learned gating vs oracle
  - Confusion matrices
  - Comprehensive comparison table
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import copy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

RESULTS_DIR = "results/part_c_moe"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=0)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=0)

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
NUM_CLASSES = 10

# ---------------------------------------------------------------------------
# Expert Models (from Assignment 3)
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.skip(x))


class InceptionBlock(nn.Module):
    def __init__(self, in_ch, ch1, ch3, ch5, pool_ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, ch1, 1, bias=False), nn.BatchNorm2d(ch1), nn.ReLU(True))
        self.b3 = nn.Sequential(nn.Conv2d(in_ch, ch3, 3, padding=1, bias=False), nn.BatchNorm2d(ch3), nn.ReLU(True))
        self.b5 = nn.Sequential(nn.Conv2d(in_ch, ch5, 5, padding=2, bias=False), nn.BatchNorm2d(ch5), nn.ReLU(True))
        self.bp = nn.Sequential(nn.MaxPool2d(3, 1, 1), nn.Conv2d(in_ch, pool_ch, 1, bias=False), nn.BatchNorm2d(pool_ch), nn.ReLU(True))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.bp(x)], 1)


class FireModule(nn.Module):
    def __init__(self, in_ch, sq, e1, e3):
        super().__init__()
        self.squeeze = nn.Sequential(nn.Conv2d(in_ch, sq, 1, bias=False), nn.BatchNorm2d(sq), nn.ReLU(True))
        self.e1 = nn.Sequential(nn.Conv2d(sq, e1, 1, bias=False), nn.BatchNorm2d(e1), nn.ReLU(True))
        self.e3 = nn.Sequential(nn.Conv2d(sq, e3, 3, padding=1, bias=False), nn.BatchNorm2d(e3), nn.ReLU(True))

    def forward(self, x):
        s = self.squeeze(x)
        return torch.cat([self.e1(s), self.e3(s)], 1)


class SmallResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True))
        self.layer1 = nn.Sequential(ResidualBlock(32, 32), ResidualBlock(32, 32))
        self.layer2 = nn.Sequential(ResidualBlock(32, 64, 2), ResidualBlock(64, 64))
        self.layer3 = nn.Sequential(ResidualBlock(64, 128, 2), ResidualBlock(128, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x); x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        return self.fc(self.pool(x).view(x.size(0), -1))


class SmallInceptionNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True))
        self.inc1 = InceptionBlock(32, 8, 16, 4, 4)
        self.inc2 = InceptionBlock(32, 16, 32, 8, 8)
        self.inc3 = InceptionBlock(64, 32, 64, 16, 16)
        self.pool1 = nn.MaxPool2d(2); self.pool2 = nn.MaxPool2d(2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x); x = self.pool1(self.inc1(x)); x = self.pool2(self.inc2(x)); x = self.inc3(x)
        return self.fc(self.avgpool(x).view(x.size(0), -1))


class SmallSqueezeNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True))
        self.f1 = FireModule(32, 8, 16, 16); self.f2 = FireModule(32, 8, 16, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.f3 = FireModule(32, 16, 32, 32); self.f4 = FireModule(64, 16, 32, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.f5 = FireModule(64, 32, 64, 64)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x); x = self.f1(x); x = self.pool1(self.f2(x))
        x = self.f3(x); x = self.pool2(self.f4(x)); x = self.f5(x)
        return self.fc(self.avgpool(x).view(x.size(0), -1))


class SuperNetwork(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True))
        self.res1 = ResidualBlock(32, 32)
        self.inc1 = InceptionBlock(32, 8, 16, 4, 4); self.pool1 = nn.MaxPool2d(2)
        self.fire1 = FireModule(32, 8, 16, 16)
        self.res2 = ResidualBlock(32, 64, 2)
        self.inc2 = InceptionBlock(64, 16, 32, 8, 8)
        self.fire2 = FireModule(64, 16, 32, 32)
        self.res3 = ResidualBlock(64, 128, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x); x = self.res1(x); x = self.pool1(self.inc1(x))
        x = self.fire1(x); x = self.res2(x); x = self.inc2(x); x = self.fire2(x); x = self.res3(x)
        return self.fc(self.dropout(self.avgpool(x).view(x.size(0), -1)))


# ---------------------------------------------------------------------------
# Gating Networks
# ---------------------------------------------------------------------------

class GatingNetwork(nn.Module):
    """CNN-based gating network: image -> softmax weights over experts."""
    def __init__(self, num_experts=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(32, num_experts)

    def forward(self, x):
        x = self.features(x).view(x.size(0), -1)
        return torch.softmax(self.fc(x), dim=1)


class NoisyTopKGating(nn.Module):
    """Noisy Top-K gating from Shazeer et al. (2017).
    Adds trainable noise before top-k selection for better exploration.
    Includes load balancing auxiliary loss."""
    def __init__(self, num_experts=4, top_k=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(32, num_experts)
        self.noise_fc = nn.Linear(32, num_experts)
        self.top_k = top_k
        self.num_experts = num_experts

    def forward(self, x):
        feat = self.features(x).view(x.size(0), -1)
        logits = self.fc(feat)

        if self.training:
            noise = torch.randn_like(logits) * F.softplus(self.noise_fc(feat))
            logits = logits + noise

        # Top-k: set non-top-k to -inf
        topk_vals, topk_idx = logits.topk(self.top_k, dim=1)
        mask = torch.full_like(logits, float('-inf'))
        mask.scatter_(1, topk_idx, topk_vals)
        weights = torch.softmax(mask, dim=1)

        return weights

    def load_balance_loss(self, gate_weights):
        """Auxiliary loss to encourage balanced expert usage."""
        # fraction of tokens routed to each expert
        f = gate_weights.mean(dim=0)  # [num_experts]
        # Coefficient of variation
        cv = f.std() / (f.mean() + 1e-8)
        return cv


# ---------------------------------------------------------------------------
# Mixture of Experts
# ---------------------------------------------------------------------------

class MixtureOfExperts(nn.Module):
    def __init__(self, experts, gate):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.gate = gate

    def forward(self, x):
        gate_weights = self.gate(x)
        expert_outputs = torch.stack([e(x) for e in self.experts], dim=1)  # [B, K, C]
        combined = (gate_weights.unsqueeze(2) * expert_outputs).sum(dim=1)  # [B, C]
        return combined, gate_weights


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_expert(model, name, epochs=25, lr=0.01):
    print(f"\n{'='*60}")
    print(f"Training Expert: {name} ({count_parameters(model):,} params)")
    print(f"{'='*60}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses, test_accs = [], []
    best_acc, best_state = 0.0, None

    for epoch in range(epochs):
        model.train()
        total_loss, total = 0.0, 0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward(); optimizer.step()
            total_loss += loss.item() * inputs.size(0); total += inputs.size(0)
        train_losses.append(total_loss / total)
        scheduler.step()

        model.eval()
        correct, total_eval = 0, 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                _, pred = model(inputs).max(1)
                total_eval += targets.size(0); correct += pred.eq(targets).sum().item()
        acc = 100.0 * correct / total_eval
        test_accs.append(acc)
        if acc > best_acc:
            best_acc = acc; best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Loss: {train_losses[-1]:.4f} | Acc: {acc:.2f}% | Best: {best_acc:.2f}%")

    model.load_state_dict(best_state)
    return train_losses, test_accs, best_acc


def evaluate_model(model, loader, is_moe=False):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            out = model(inputs)[0] if is_moe else model(inputs)
            _, pred = out.max(1)
            total += targets.size(0); correct += pred.eq(targets).sum().item()
    return 100.0 * correct / total


def get_confusion_matrix(model, loader, is_moe=False):
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            out = model(inputs)[0] if is_moe else model(inputs)
            _, pred = out.max(1)
            for t, p in zip(targets.cpu().numpy(), pred.cpu().numpy()):
                cm[t][p] += 1
    return cm


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    EXPERT_EPOCHS = 25
    MOE_EPOCHS = 20

    # ===================================================================
    # STEP 1: Train individual experts
    # ===================================================================
    print("\n" + "#" * 60)
    print("STEP 1: TRAINING INDIVIDUAL EXPERTS")
    print("#" * 60)

    expert_models = {
        "ResNet": SmallResNet(),
        "Inception": SmallInceptionNet(),
        "SqueezeNet": SmallSqueezeNet(),
        "SuperNet": SuperNetwork(),
    }
    expert_names = list(expert_models.keys())
    expert_colors = ['#2196F3', '#FF9800', '#4CAF50', '#F44336']

    expert_results = {}
    for name, model in expert_models.items():
        losses, accs, best = train_expert(model, name, epochs=EXPERT_EPOCHS)
        expert_results[name] = {"losses": losses, "accs": accs, "best_acc": best}

    # Plot expert training curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for (name, res), color in zip(expert_results.items(), expert_colors):
        axes[0].plot(range(1, EXPERT_EPOCHS + 1), res["losses"], label=name, color=color, linewidth=1.5)
        axes[1].plot(range(1, EXPERT_EPOCHS + 1), res["accs"], label=name, color=color, linewidth=1.5)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].set_title("Expert Training Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)"); axes[1].set_title("Expert Test Accuracy")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/expert_training_curves.png", dpi=150); plt.close()

    # ===================================================================
    # STEP 2: Oracle analysis (upper bound)
    # ===================================================================
    print("\n" + "#" * 60)
    print("STEP 2: ORACLE ANALYSIS (UPPER BOUND)")
    print("#" * 60)

    print("Computing oracle accuracy (best expert per sample)...")
    expert_list = list(expert_models.values())
    for m in expert_list:
        m.to(device).eval()

    oracle_correct, total_oracle = 0, 0
    expert_per_sample_correct = {name: [] for name in expert_names}

    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            expert_preds = []
            for i, model in enumerate(expert_list):
                out = model(inputs)
                _, pred = out.max(1)
                expert_preds.append(pred)
                expert_per_sample_correct[expert_names[i]].extend(pred.eq(targets).cpu().tolist())
            # Oracle: correct if ANY expert is correct
            stacked = torch.stack(expert_preds, dim=0)  # [K, B]
            any_correct = (stacked == targets.unsqueeze(0)).any(dim=0)
            oracle_correct += any_correct.sum().item()
            total_oracle += targets.size(0)

    oracle_acc = 100.0 * oracle_correct / total_oracle
    expert_accs = {name: evaluate_model(expert_models[name], testloader) for name in expert_names}
    print(f"  Oracle accuracy: {oracle_acc:.2f}%")
    for name in expert_names:
        print(f"  {name}: {expert_accs[name]:.2f}%")

    # Expert diversity: pairwise disagreement rate
    print("\nExpert Diversity (Pairwise Disagreement Rate):")
    disagreement = {}
    for i in range(len(expert_names)):
        for j in range(i + 1, len(expert_names)):
            arr_i = np.array(expert_per_sample_correct[expert_names[i]])
            arr_j = np.array(expert_per_sample_correct[expert_names[j]])
            dis = (arr_i != arr_j).mean() * 100
            pair = f"{expert_names[i]} vs {expert_names[j]}"
            disagreement[pair] = dis
            print(f"  {pair:<25s}: {dis:.2f}%")

    # ===================================================================
    # STEP 3: Soft MoE (all experts weighted)
    # ===================================================================
    print("\n" + "#" * 60)
    print("STEP 3: SOFT MoE (WEIGHTED SUM OF ALL EXPERTS)")
    print("#" * 60)

    # Freeze experts
    for model in expert_list:
        for param in model.parameters():
            param.requires_grad = False

    gate_soft = GatingNetwork(num_experts=4)
    moe_soft = MixtureOfExperts(expert_list, gate_soft).to(device)
    print(f"Gating network parameters: {count_parameters(gate_soft):,}")

    optimizer_soft = optim.Adam(gate_soft.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    moe_soft_losses, moe_soft_accs = [], []
    print(f"Training soft MoE gating for {MOE_EPOCHS} epochs...")

    for epoch in range(MOE_EPOCHS):
        moe_soft.train()
        total_loss, total = 0.0, 0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            combined, gw = moe_soft(inputs)
            loss = criterion(combined, targets)
            optimizer_soft.zero_grad(); loss.backward(); optimizer_soft.step()
            total_loss += loss.item() * inputs.size(0); total += inputs.size(0)
        moe_soft_losses.append(total_loss / total)
        acc = evaluate_model(moe_soft, testloader, is_moe=True)
        moe_soft_accs.append(acc)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{MOE_EPOCHS} | Loss: {moe_soft_losses[-1]:.4f} | Acc: {acc:.2f}%")

    # ===================================================================
    # STEP 4: Top-K Sparse MoE with load balancing
    # ===================================================================
    print("\n" + "#" * 60)
    print("STEP 4: SPARSE MoE (TOP-2 GATING + LOAD BALANCING)")
    print("#" * 60)

    gate_sparse = NoisyTopKGating(num_experts=4, top_k=2)
    moe_sparse = MixtureOfExperts(expert_list, gate_sparse).to(device)
    print(f"Sparse gating parameters: {count_parameters(gate_sparse):,}")

    optimizer_sparse = optim.Adam(gate_sparse.parameters(), lr=1e-3)
    BALANCE_COEFF = 0.1

    moe_sparse_losses, moe_sparse_accs = [], []
    print(f"Training sparse MoE gating for {MOE_EPOCHS} epochs...")

    for epoch in range(MOE_EPOCHS):
        moe_sparse.train()
        total_loss, total = 0.0, 0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            combined, gw = moe_sparse(inputs)
            task_loss = criterion(combined, targets)
            balance_loss = gate_sparse.load_balance_loss(gw)
            loss = task_loss + BALANCE_COEFF * balance_loss
            optimizer_sparse.zero_grad(); loss.backward(); optimizer_sparse.step()
            total_loss += task_loss.item() * inputs.size(0); total += inputs.size(0)
        moe_sparse_losses.append(total_loss / total)
        acc = evaluate_model(moe_sparse, testloader, is_moe=True)
        moe_sparse_accs.append(acc)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{MOE_EPOCHS} | Loss: {moe_sparse_losses[-1]:.4f} | Acc: {acc:.2f}%")

    # ===================================================================
    # STEP 5: MoE Training Curves
    # ===================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(range(1, MOE_EPOCHS + 1), moe_soft_losses, 'b-', linewidth=1.5, label='Soft MoE')
    axes[0].plot(range(1, MOE_EPOCHS + 1), moe_sparse_losses, 'r--', linewidth=1.5, label='Sparse MoE (Top-2)')
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].set_title("MoE Gating Training Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(range(1, MOE_EPOCHS + 1), moe_soft_accs, 'b-', linewidth=1.5, label='Soft MoE')
    axes[1].plot(range(1, MOE_EPOCHS + 1), moe_sparse_accs, 'r--', linewidth=1.5, label='Sparse MoE (Top-2)')
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)"); axes[1].set_title("MoE Test Accuracy")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/moe_training_curves.png", dpi=150); plt.close()
    print(f"Saved: {RESULTS_DIR}/moe_training_curves.png")

    # ===================================================================
    # STEP 6: Comprehensive Analysis
    # ===================================================================
    print("\n" + "#" * 60)
    print("STEP 6: COMPREHENSIVE ANALYSIS")
    print("#" * 60)

    # Final accuracies
    moe_soft_acc = moe_soft_accs[-1]
    moe_sparse_acc = moe_sparse_accs[-1]

    # Uniform gating baseline (equal weights)
    print("Computing uniform gating baseline...")
    uniform_correct, uniform_total = 0, 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            expert_outputs = torch.stack([e(inputs) for e in expert_list], dim=1)
            combined = expert_outputs.mean(dim=1)  # uniform weights
            _, pred = combined.max(1)
            uniform_total += targets.size(0); uniform_correct += pred.eq(targets).sum().item()
    uniform_acc = 100.0 * uniform_correct / uniform_total

    # --- Bar chart: all methods ---
    all_methods = {
        **{name: expert_accs[name] for name in expert_names},
        "Uniform MoE": uniform_acc,
        "Soft MoE": moe_soft_acc,
        "Sparse MoE": moe_sparse_acc,
        "Oracle": oracle_acc,
    }
    all_names = list(all_methods.keys())
    all_accs_list = [all_methods[n] for n in all_names]
    all_colors = expert_colors + ['gray', '#9C27B0', '#E91E63', '#00BCD4']

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(all_names, all_accs_list, color=all_colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Individual Experts vs MoE Variants vs Oracle")
    ax.set_ylim(min(all_accs_list) - 5, max(all_accs_list) + 3)
    for bar, acc in zip(bars, all_accs_list):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{acc:.1f}%", ha='center', fontsize=8, fontweight='bold')
    ax.axhline(y=max(expert_accs.values()), color='gray', linestyle='--', alpha=0.5, label='Best Expert')
    ax.axhline(y=oracle_acc, color='cyan', linestyle=':', alpha=0.5, label='Oracle')
    ax.legend(fontsize=8)
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/all_methods_comparison.png", dpi=150); plt.close()
    print(f"Saved: {RESULTS_DIR}/all_methods_comparison.png")

    # --- Gating weight analysis (soft MoE) ---
    print("\nAnalyzing gating weights (Soft MoE)...")
    moe_soft.eval()
    all_gate_weights, all_labels = [], []
    with torch.no_grad():
        for inputs, targets in testloader:
            _, gw = moe_soft(inputs.to(device))
            all_gate_weights.append(gw.cpu().numpy())
            all_labels.append(targets.numpy())
    all_gate_weights = np.concatenate(all_gate_weights)
    all_labels = np.concatenate(all_labels)

    avg_weights = all_gate_weights.mean(axis=0)
    print(f"  Avg weights: {dict(zip(expert_names, [f'{w:.3f}' for w in avg_weights]))}")

    # Gating entropy analysis
    entropy = -np.sum(all_gate_weights * np.log(all_gate_weights + 1e-8), axis=1)
    max_entropy = np.log(len(expert_list))
    print(f"  Avg gating entropy: {entropy.mean():.4f} (max={max_entropy:.4f})")

    # Per-class gating weights
    class_gate_weights = np.zeros((NUM_CLASSES, len(expert_list)))
    class_entropy = np.zeros(NUM_CLASSES)
    for c in range(NUM_CLASSES):
        mask = all_labels == c
        class_gate_weights[c] = all_gate_weights[mask].mean(axis=0)
        class_entropy[c] = entropy[mask].mean()

    # Plot: comprehensive gating analysis
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Gating weight distribution
    for i, name in enumerate(expert_names):
        axes[0, 0].hist(all_gate_weights[:, i], bins=50, alpha=0.5, label=name, color=expert_colors[i])
    axes[0, 0].set_xlabel("Gating Weight"); axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].set_title("Distribution of Gating Weights"); axes[0, 0].legend()

    # Per-class gating weights heatmap
    im = axes[0, 1].imshow(class_gate_weights, cmap='YlOrRd', aspect='auto')
    axes[0, 1].set_xticks(range(len(expert_names))); axes[0, 1].set_xticklabels(expert_names, rotation=45, ha='right')
    axes[0, 1].set_yticks(range(NUM_CLASSES)); axes[0, 1].set_yticklabels(CLASSES)
    axes[0, 1].set_title("Average Gating Weights per Class")
    for i in range(NUM_CLASSES):
        for j in range(len(expert_names)):
            axes[0, 1].text(j, i, f"{class_gate_weights[i,j]:.2f}", ha='center', va='center', fontsize=7,
                           color='white' if class_gate_weights[i,j] > 0.4 else 'black')
    plt.colorbar(im, ax=axes[0, 1])

    # Entropy histogram
    axes[1, 0].hist(entropy, bins=50, color='steelblue', alpha=0.7, edgecolor='black', linewidth=0.3)
    axes[1, 0].axvline(max_entropy, color='red', linestyle='--', label=f'Max entropy ({max_entropy:.2f})')
    axes[1, 0].set_xlabel("Gating Entropy"); axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_title("Gating Entropy Distribution (lower = more specialized)")
    axes[1, 0].legend()

    # Per-class entropy bar chart
    axes[1, 1].barh(CLASSES, class_entropy, color='steelblue', edgecolor='black', linewidth=0.5)
    axes[1, 1].set_xlabel("Average Gating Entropy"); axes[1, 1].set_title("Per-Class Gating Entropy")
    for i, e in enumerate(class_entropy):
        axes[1, 1].text(e + 0.01, i, f"{e:.3f}", va='center', fontsize=8)
    axes[1, 1].axvline(max_entropy, color='red', linestyle='--', alpha=0.5)

    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/gating_analysis.png", dpi=150); plt.close()
    print(f"Saved: {RESULTS_DIR}/gating_analysis.png")

    # Pie chart
    plt.figure(figsize=(7, 7))
    plt.pie(avg_weights, labels=expert_names, autopct='%1.1f%%',
            colors=expert_colors, startangle=90, textprops={'fontsize': 11})
    plt.title("Average Expert Weight Distribution (Soft MoE)", fontsize=13)
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/gating_pie_chart.png", dpi=150); plt.close()

    # --- Sparse MoE gating analysis ---
    print("Analyzing sparse MoE gating...")
    moe_sparse.eval()
    sparse_gate_weights, sparse_labels = [], []
    with torch.no_grad():
        for inputs, targets in testloader:
            _, gw = moe_sparse(inputs.to(device))
            sparse_gate_weights.append(gw.cpu().numpy())
            sparse_labels.append(targets.numpy())
    sparse_gate_weights = np.concatenate(sparse_gate_weights)
    sparse_labels = np.concatenate(sparse_labels)

    # Expert usage in sparse MoE (how often each expert is selected)
    expert_selected = (sparse_gate_weights > 0).astype(float)
    usage = expert_selected.mean(axis=0) * 100
    print(f"  Sparse MoE expert usage: {dict(zip(expert_names, [f'{u:.1f}%' for u in usage]))}")

    # --- Confusion matrices comparison ---
    best_expert_name = max(expert_accs, key=expert_accs.get)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    titles = [f"Best Expert ({best_expert_name})", "Soft MoE", "Sparse MoE (Top-2)"]
    cms = [
        get_confusion_matrix(expert_models[best_expert_name], testloader),
        get_confusion_matrix(moe_soft, testloader, is_moe=True),
        get_confusion_matrix(moe_sparse, testloader, is_moe=True),
    ]
    for ax, cm, title in zip(axes, cms, titles):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=100)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=7)
        ax.set_yticklabels(CLASSES, fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{cm_norm[i,j]:.0f}", ha='center', va='center', fontsize=5,
                       color='white' if cm_norm[i,j] > 50 else 'black')
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/confusion_matrices.png", dpi=150); plt.close()
    print(f"Saved: {RESULTS_DIR}/confusion_matrices.png")

    # --- Per-class accuracy comparison ---
    print("\nPer-class Accuracy Comparison:")
    per_class = {}
    # Individual experts
    for name, model in expert_models.items():
        model.eval()
        cc, ct = [0]*10, [0]*10
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                _, pred = model(inputs).max(1)
                for i in range(targets.size(0)):
                    l = targets[i].item(); ct[l] += 1
                    if pred[i] == l: cc[l] += 1
        per_class[name] = [100.0 * cc[i] / ct[i] for i in range(10)]

    # MoE variants
    for moe_name, moe_model in [("Soft MoE", moe_soft), ("Sparse MoE", moe_sparse)]:
        moe_model.eval()
        cc, ct = [0]*10, [0]*10
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                combined, _ = moe_model(inputs)
                _, pred = combined.max(1)
                for i in range(targets.size(0)):
                    l = targets[i].item(); ct[l] += 1
                    if pred[i] == l: cc[l] += 1
        per_class[moe_name] = [100.0 * cc[i] / ct[i] for i in range(10)]

    print(f"{'Class':<12s}", end="")
    for name in expert_names + ["Soft MoE", "Sparse MoE"]:
        print(f"{name:>12s}", end="")
    print()
    print("-" * (12 + 12 * (len(expert_names) + 2)))
    for c in range(10):
        print(f"{CLASSES[c]:<12s}", end="")
        for name in expert_names + ["Soft MoE", "Sparse MoE"]:
            print(f"{per_class[name][c]:>11.1f}%", end="")
        print()

    # Per-class heatmap
    all_model_names = expert_names + ["Soft MoE", "Sparse MoE"]
    acc_matrix = np.zeros((len(all_model_names), 10))
    for i, name in enumerate(all_model_names):
        for j in range(10):
            acc_matrix[i, j] = per_class[name][j]

    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(acc_matrix, cmap='RdYlGn', vmin=50, vmax=100, aspect='auto')
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=45, ha='right')
    ax.set_yticks(range(len(all_model_names))); ax.set_yticklabels(all_model_names)
    ax.set_title("Per-Class Accuracy: Experts vs MoE Variants")
    for i in range(len(all_model_names)):
        for j in range(10):
            ax.text(j, i, f"{acc_matrix[i,j]:.0f}", ha='center', va='center', fontsize=6,
                   color='white' if acc_matrix[i,j] < 70 else 'black')
    plt.colorbar(im, ax=ax, label="Accuracy (%)")
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/per_class_heatmap.png", dpi=150); plt.close()
    print(f"Saved: {RESULTS_DIR}/per_class_heatmap.png")

    # ===================================================================
    # SUMMARY
    # ===================================================================
    print("\n" + "=" * 80)
    print("COMPREHENSIVE SUMMARY")
    print("=" * 80)
    print(f"{'Model':<18s} {'Params':>10s} {'Test Acc':>10s} {'vs Best Expert':>15s}")
    print("-" * 55)
    best_expert_acc = max(expert_accs.values())
    for name in expert_names:
        p = count_parameters(expert_models[name])
        diff = expert_accs[name] - best_expert_acc
        print(f"{name:<18s} {p:>10,d} {expert_accs[name]:>9.2f}% {diff:>+14.2f}%")
    print("-" * 55)
    gate_p = count_parameters(gate_soft)
    total_p = sum(count_parameters(m) for m in expert_models.values()) + gate_p
    print(f"{'Uniform MoE':<18s} {total_p - gate_p:>10,d} {uniform_acc:>9.2f}% {uniform_acc - best_expert_acc:>+14.2f}%")
    print(f"{'Soft MoE':<18s} {total_p:>10,d} {moe_soft_acc:>9.2f}% {moe_soft_acc - best_expert_acc:>+14.2f}%")
    sp_p = sum(count_parameters(m) for m in expert_models.values()) + count_parameters(gate_sparse)
    print(f"{'Sparse MoE (Top-2)':<18s} {sp_p:>10,d} {moe_sparse_acc:>9.2f}% {moe_sparse_acc - best_expert_acc:>+14.2f}%")
    print(f"{'Oracle':<18s} {'N/A':>10s} {oracle_acc:>9.2f}% {oracle_acc - best_expert_acc:>+14.2f}%")
    print("=" * 55)
    print(f"\nGate params (soft): {gate_p:,}")
    print(f"Gate params (sparse): {count_parameters(gate_sparse):,}")
    print(f"Expert diversity gap: Oracle ({oracle_acc:.2f}%) - Best ({best_expert_acc:.2f}%) = {oracle_acc - best_expert_acc:.2f}%")
    print(f"  -> Experts disagree on {oracle_acc - best_expert_acc:.1f}% of samples, showing complementarity")

    print(f"\nDone! All Part C results saved to '{RESULTS_DIR}/'")
