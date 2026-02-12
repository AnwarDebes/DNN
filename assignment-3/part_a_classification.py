"""
DNN Assignment 3 - Part A: Image Classification with Residual + Inception + Fire Modules
Dataset: CIFAR-10
Models: PlainCNN, SmallResNet, SmallInceptionNet, SmallSqueezeNet, SuperNetwork

Produces:
  - Training loss / test accuracy curves
  - Confusion matrices per model
  - Per-class accuracy heatmap
  - Parameter efficiency analysis
  - Inference speed benchmark
  - t-SNE feature visualization for SuperNetwork
  - Comprehensive summary table
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time
import os
from collections import OrderedDict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

RESULTS_DIR = "results/part_a"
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
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# ---------------------------------------------------------------------------
# Reusable Modules
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """Conv-BN-ReLU -> Conv-BN + skip connection.
    Implements the standard residual learning shortcut from He et al. (2015).
    When stride > 1 or channels change, a 1x1 projection shortcut is used."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.skip(x)
        out = self.relu(out)
        return out


class InceptionBlock(nn.Module):
    """Multi-scale feature extraction with parallel 1x1, 3x3, 5x5, and pooling branches.
    Inspired by Szegedy et al. (2015). Captures features at different receptive field sizes
    and concatenates them along the channel dimension."""
    def __init__(self, in_channels, ch1x1, ch3x3, ch5x5, pool_ch):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1x1, 1, bias=False),
            nn.BatchNorm2d(ch1x1),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, ch3x3, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch3x3),
            nn.ReLU(inplace=True),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, ch5x5, 5, padding=2, bias=False),
            nn.BatchNorm2d(ch5x5),
            nn.ReLU(inplace=True),
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_ch, 1, bias=False),
            nn.BatchNorm2d(pool_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch3(x),
                          self.branch5(x), self.branch_pool(x)], dim=1)


class FireModule(nn.Module):
    """Squeeze-and-expand module from SqueezeNet (Iandola et al., 2016).
    Squeezes channels with a 1x1 conv, then expands with parallel 1x1 and 3x3 convs.
    Achieves significant parameter reduction while maintaining representational power."""
    def __init__(self, in_channels, squeeze_ch, expand1x1_ch, expand3x3_ch):
        super().__init__()
        self.squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_ch, 1, bias=False),
            nn.BatchNorm2d(squeeze_ch),
            nn.ReLU(inplace=True),
        )
        self.expand1x1 = nn.Sequential(
            nn.Conv2d(squeeze_ch, expand1x1_ch, 1, bias=False),
            nn.BatchNorm2d(expand1x1_ch),
            nn.ReLU(inplace=True),
        )
        self.expand3x3 = nn.Sequential(
            nn.Conv2d(squeeze_ch, expand3x3_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(expand3x3_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        s = self.squeeze(x)
        return torch.cat([self.expand1x1(s), self.expand3x3(s)], dim=1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class PlainCNN(nn.Module):
    """Baseline plain CNN without skip connections or multi-branch architectures.
    5 conv layers with BN and ReLU, 2 max-pool layers, and a linear classifier."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class SmallResNet(nn.Module):
    """ResNet-like model with 3 stages of 2 residual blocks each.
    Follows ResNet design: progressive channel doubling with stride-2 downsampling."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(ResidualBlock(32, 32), ResidualBlock(32, 32))
        self.layer2 = nn.Sequential(ResidualBlock(32, 64, stride=2), ResidualBlock(64, 64))
        self.layer3 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class SmallInceptionNet(nn.Module):
    """Inception-like model with 3 inception blocks and max-pooling for downsampling.
    Multi-scale feature extraction at each stage captures both local and broader patterns."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        # out = ch1x1 + ch3x3 + ch5x5 + pool_ch
        self.inc1 = InceptionBlock(32, 8, 16, 4, 4)     # out=32
        self.inc2 = InceptionBlock(32, 16, 32, 8, 8)     # out=64
        self.inc3 = InceptionBlock(64, 32, 64, 16, 16)   # out=128
        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.inc1(x)
        x = self.pool1(x)
        x = self.inc2(x)
        x = self.pool2(x)
        x = self.inc3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class SmallSqueezeNet(nn.Module):
    """SqueezeNet-like model with 5 fire modules. Demonstrates how squeeze-expand
    architecture can achieve competitive accuracy with far fewer parameters."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        # FireModule(in, squeeze, expand1x1, expand3x3) -> out = expand1x1 + expand3x3
        self.fire1 = FireModule(32, 8, 16, 16)    # out=32
        self.fire2 = FireModule(32, 8, 16, 16)    # out=32
        self.pool1 = nn.MaxPool2d(2)
        self.fire3 = FireModule(32, 16, 32, 32)   # out=64
        self.fire4 = FireModule(64, 16, 32, 32)   # out=64
        self.pool2 = nn.MaxPool2d(2)
        self.fire5 = FireModule(64, 32, 64, 64)   # out=128
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.fire1(x)
        x = self.fire2(x)
        x = self.pool1(x)
        x = self.fire3(x)
        x = self.fire4(x)
        x = self.pool2(x)
        x = self.fire5(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class SuperNetwork(nn.Module):
    """Hybrid 'super-network' that strategically combines all three module types.

    Design rationale:
      - Residual blocks at the start and at downsampling points provide gradient-friendly
        feature extraction and enable deeper effective depth via skip connections.
      - Inception blocks after residual stages capture multi-scale spatial features
        (1x1, 3x3, 5x5 receptive fields) which helps on CIFAR-10's varied object sizes.
      - Fire modules compress the representation between stages, drastically reducing
        parameters while maintaining expressive power through squeeze-expand.
      - Dropout before the classifier reduces overfitting.

    Architecture flow:
      Conv3x3(3->32) -> ResBlock(32) -> Inception(32->32) -> Pool
      -> Fire(32->32) -> ResBlock(32->64, stride=2) -> Inception(64->64)
      -> Fire(64->64) -> ResBlock(64->128, stride=2) -> GAP -> Dropout -> FC
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        # Stage 1: Residual for strong low-level feature extraction
        self.res1 = ResidualBlock(32, 32)
        # Stage 2: Inception for multi-scale features
        self.inc1 = InceptionBlock(32, 8, 16, 4, 4)  # out=32
        self.pool1 = nn.MaxPool2d(2)
        # Stage 3: Fire for parameter-efficient compression
        self.fire1 = FireModule(32, 8, 16, 16)  # out=32
        # Stage 4: Residual with downsampling
        self.res2 = ResidualBlock(32, 64, stride=2)
        # Stage 5: Inception for multi-scale mid-level features
        self.inc2 = InceptionBlock(64, 16, 32, 8, 8)  # out=64
        # Stage 6: Fire for compression
        self.fire2 = FireModule(64, 16, 32, 32)  # out=64
        # Stage 7: Final residual for high-level abstraction
        self.res3 = ResidualBlock(64, 128, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.res1(x)
        x = self.inc1(x)
        x = self.pool1(x)
        x = self.fire1(x)
        x = self.res2(x)
        x = self.inc2(x)
        x = self.fire2(x)
        x = self.res3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Training and Evaluation
# ---------------------------------------------------------------------------

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_flops(model, input_size=(1, 3, 32, 32)):
    """Estimate FLOPs by counting multiply-accumulate operations for conv and linear layers."""
    flops = 0
    hooks = []

    def conv_hook(module, inp, out):
        nonlocal flops
        batch, _, h_out, w_out = out.shape
        k_h, k_w = module.kernel_size
        c_in = module.in_channels // module.groups
        flops += k_h * k_w * c_in * module.out_channels * h_out * w_out

    def linear_hook(module, inp, out):
        nonlocal flops
        flops += module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(torch.randn(*input_size).to(device))

    for h in hooks:
        h.remove()

    return flops


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    return total_loss / total, 100.0 * correct / total


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100.0 * correct / total


def train_model(model, name, epochs=25, lr=0.01):
    print(f"\n{'='*60}")
    print(f"Training: {name}")
    params = count_parameters(model)
    print(f"Parameters: {params:,}")

    model = model.to(device)
    flops = estimate_flops(model)
    print(f"FLOPs (single forward): {flops:,}")
    print(f"{'='*60}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses = []
    train_accs = []
    test_accs = []

    start_time = time.time()
    best_acc = 0.0
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer)
        test_acc = evaluate(model, testloader)
        scheduler.step()

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        best_acc = max(best_acc, test_acc)

        print(f"  Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Test Acc: {test_acc:.2f}% | Best: {best_acc:.2f}%")

    elapsed = time.time() - start_time
    print(f"  Training time: {elapsed:.1f}s | Best test acc: {best_acc:.2f}%")

    return train_losses, train_accs, test_accs, elapsed, flops, best_acc


def get_confusion_matrix(model, loader, num_classes=10):
    """Compute confusion matrix."""
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=int)
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            for t, p in zip(targets.cpu().numpy(), predicted.cpu().numpy()):
                cm[t][p] += 1
    return cm


def per_class_accuracy(model, loader):
    model.eval()
    class_correct = [0] * 10
    class_total = [0] * 10
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            for i in range(targets.size(0)):
                label = targets[i].item()
                class_total[label] += 1
                if predicted[i] == label:
                    class_correct[label] += 1
    return {CLASSES[i]: 100.0 * class_correct[i] / class_total[i] for i in range(10)}


def measure_inference_speed(model, num_batches=50):
    """Measure inference throughput (images/sec)."""
    model.eval()
    dummy = torch.randn(128, 3, 32, 32).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            model(dummy)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        for _ in range(num_batches):
            model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.time() - start

    throughput = (num_batches * 128) / elapsed
    return throughput


def extract_features(model, loader):
    """Extract penultimate-layer features for t-SNE visualization."""
    model.eval()
    features = []
    labels = []

    # Hook to capture features before the final FC layer
    feature_out = {}
    def hook_fn(module, inp, out):
        feature_out['feat'] = inp[0].detach()

    # Register hook on the last linear layer
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    handle = last_linear.register_forward_hook(hook_fn)

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            model(inputs)
            features.append(feature_out['feat'].cpu().numpy())
            labels.append(targets.numpy())

    handle.remove()
    return np.concatenate(features), np.concatenate(labels)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    EPOCHS = 25

    models_dict = OrderedDict([
        ("PlainCNN", PlainCNN()),
        ("SmallResNet", SmallResNet()),
        ("SmallInceptionNet", SmallInceptionNet()),
        ("SmallSqueezeNet", SmallSqueezeNet()),
        ("SuperNetwork", SuperNetwork()),
    ])

    # Storage for all results
    results = {}        # name -> (losses, train_accs, test_accs, time, flops, best_acc)
    param_counts = {}
    per_class_accs = {} # name -> dict of class->acc
    confusion_matrices = {}
    throughputs = {}

    for name, model in models_dict.items():
        param_counts[name] = count_parameters(model)
        losses, train_accs, test_accs, elapsed, flops, best_acc = train_model(
            model, name, epochs=EPOCHS
        )
        results[name] = (losses, train_accs, test_accs, elapsed, flops, best_acc)

        # Per-class accuracy
        pca = per_class_accuracy(model, testloader)
        per_class_accs[name] = pca
        print(f"\n  Per-class accuracy for {name}:")
        for cls_name, acc in pca.items():
            print(f"    {cls_name:>10s}: {acc:.2f}%")

        # Confusion matrix
        cm = get_confusion_matrix(model, testloader)
        confusion_matrices[name] = cm

        # Inference throughput
        throughput = measure_inference_speed(model)
        throughputs[name] = throughput
        print(f"  Inference throughput: {throughput:.0f} images/sec")

    # -----------------------------------------------------------------------
    # Comprehensive Summary Table
    # -----------------------------------------------------------------------
    print(f"\n{'='*100}")
    print(f"{'Model':<22s} {'Params':>10s} {'FLOPs':>12s} {'Best Acc%':>10s} "
          f"{'Final Acc%':>11s} {'Train Time':>11s} {'Imgs/sec':>10s} {'Acc/Param':>10s}")
    print(f"{'-'*100}")
    for name in models_dict:
        losses, train_accs, test_accs, elapsed, flops, best_acc = results[name]
        efficiency = best_acc / (param_counts[name] / 1000)  # accuracy per 1K params
        print(f"{name:<22s} {param_counts[name]:>10,d} {flops:>12,d} {best_acc:>10.2f} "
              f"{test_accs[-1]:>11.2f} {elapsed:>10.1f}s {throughputs[name]:>10.0f} "
              f"{efficiency:>10.4f}")
    print(f"{'='*100}")

    # -----------------------------------------------------------------------
    # Plot 1: Training Loss Curves
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for name in models_dict:
        axes[0].plot(range(1, EPOCHS + 1), results[name][0], label=name, linewidth=1.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Loss")
    axes[0].set_title("Training Loss Curves")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for name in models_dict:
        axes[1].plot(range(1, EPOCHS + 1), results[name][1], label=name, linewidth=1.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training Accuracy (%)")
    axes[1].set_title("Training Accuracy Curves")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    for name in models_dict:
        axes[2].plot(range(1, EPOCHS + 1), results[name][2], label=name, linewidth=1.5)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Test Accuracy (%)")
    axes[2].set_title("Test Accuracy Curves")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/training_curves.png", dpi=150)
    plt.close()
    print(f"\nSaved: {RESULTS_DIR}/training_curves.png")

    # -----------------------------------------------------------------------
    # Plot 2: Generalization gap (train acc - test acc)
    # -----------------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    for name in models_dict:
        gap = [tr - te for tr, te in zip(results[name][1], results[name][2])]
        plt.plot(range(1, EPOCHS + 1), gap, label=name, linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Generalization Gap (%)")
    plt.title("Generalization Gap (Train Acc - Test Acc) Over Training")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/generalization_gap.png", dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/generalization_gap.png")

    # -----------------------------------------------------------------------
    # Plot 3: Confusion Matrices (all models in one figure)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    for ax, name in zip(axes, models_dict):
        cm = confusion_matrices[name]
        # Normalize by row
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
        ax.set_title(f"{name}\n(Acc: {results[name][5]:.1f}%)", fontsize=9)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=6)
        ax.set_yticklabels(CLASSES, fontsize=6)
        if ax == axes[0]:
            ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted")

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_matrices.png", dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/confusion_matrices.png")

    # -----------------------------------------------------------------------
    # Plot 4: Per-class accuracy heatmap (all models)
    # -----------------------------------------------------------------------
    model_names = list(models_dict.keys())
    acc_matrix = np.zeros((len(model_names), 10))
    for i, name in enumerate(model_names):
        for j, cls in enumerate(CLASSES):
            acc_matrix[i, j] = per_class_accs[name][cls]

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(acc_matrix, cmap='RdYlGn', vmin=60, vmax=100, aspect='auto')
    ax.set_xticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=45, ha='right')
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names)
    ax.set_title("Per-Class Test Accuracy (%) Across Models")

    # Add text annotations
    for i in range(len(model_names)):
        for j in range(10):
            ax.text(j, i, f"{acc_matrix[i, j]:.1f}", ha='center', va='center', fontsize=7,
                    color='white' if acc_matrix[i, j] < 75 else 'black')

    plt.colorbar(im, ax=ax, label="Accuracy (%)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/per_class_accuracy_heatmap.png", dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/per_class_accuracy_heatmap.png")

    # -----------------------------------------------------------------------
    # Plot 5: Parameter Efficiency Analysis
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0']

    # Params vs Accuracy scatter
    for i, name in enumerate(model_names):
        axes[0].scatter(param_counts[name], results[name][5],
                        s=150, c=colors[i], label=name, zorder=5, edgecolors='black')
        axes[0].annotate(name, (param_counts[name], results[name][5]),
                         textcoords="offset points", xytext=(5, 5), fontsize=7)
    axes[0].set_xlabel("Number of Parameters")
    axes[0].set_ylabel("Best Test Accuracy (%)")
    axes[0].set_title("Parameters vs Accuracy")
    axes[0].grid(True, alpha=0.3)

    # FLOPs vs Accuracy scatter
    for i, name in enumerate(model_names):
        axes[1].scatter(results[name][4], results[name][5],
                        s=150, c=colors[i], label=name, zorder=5, edgecolors='black')
        axes[1].annotate(name, (results[name][4], results[name][5]),
                         textcoords="offset points", xytext=(5, 5), fontsize=7)
    axes[1].set_xlabel("FLOPs")
    axes[1].set_ylabel("Best Test Accuracy (%)")
    axes[1].set_title("FLOPs vs Accuracy")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/efficiency_analysis.png", dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/efficiency_analysis.png")

    # -----------------------------------------------------------------------
    # Plot 6: Inference Speed vs Accuracy (bubble = param count)
    # -----------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    for i, name in enumerate(model_names):
        size = param_counts[name] / 500  # scale for visibility
        plt.scatter(throughputs[name], results[name][5], s=size,
                    c=colors[i], alpha=0.7, label=f"{name} ({param_counts[name]:,} params)",
                    edgecolors='black', linewidths=0.5)
    plt.xlabel("Inference Throughput (images/sec)")
    plt.ylabel("Best Test Accuracy (%)")
    plt.title("Speed vs Accuracy (bubble size = parameter count)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/speed_vs_accuracy.png", dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/speed_vs_accuracy.png")

    # -----------------------------------------------------------------------
    # Plot 7: t-SNE Feature Visualization (SuperNetwork)
    # -----------------------------------------------------------------------
    print("\nComputing t-SNE visualization for SuperNetwork...")
    try:
        from sklearn.manifold import TSNE

        # Reload SuperNetwork (last model trained)
        model = list(models_dict.values())[-1].to(device)
        feats, lbls = extract_features(model, testloader)

        # Subsample for speed
        n_sub = 3000
        idx = np.random.choice(len(feats), n_sub, replace=False)
        feats_sub = feats[idx]
        lbls_sub = lbls[idx]

        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        feats_2d = tsne.fit_transform(feats_sub)

        plt.figure(figsize=(10, 8))
        for c in range(10):
            mask = lbls_sub == c
            plt.scatter(feats_2d[mask, 0], feats_2d[mask, 1], s=10, alpha=0.6, label=CLASSES[c])
        plt.legend(fontsize=8, markerscale=3)
        plt.title("t-SNE of SuperNetwork Penultimate Features (test set)")
        plt.xlabel("t-SNE dim 1")
        plt.ylabel("t-SNE dim 2")
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/tsne_supernetwork.png", dpi=150)
        plt.close()
        print(f"Saved: {RESULTS_DIR}/tsne_supernetwork.png")
    except ImportError:
        print("  scikit-learn not installed, skipping t-SNE visualization.")
        print("  Install with: pip install scikit-learn")

    # -----------------------------------------------------------------------
    # Summary bar chart
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].barh(model_names, [param_counts[n] for n in model_names], color=colors)
    axes[0].set_xlabel("Parameters")
    axes[0].set_title("Parameter Count")
    for i, n in enumerate(model_names):
        axes[0].text(param_counts[n], i, f" {param_counts[n]:,}", va='center', fontsize=7)

    axes[1].barh(model_names, [results[n][5] for n in model_names], color=colors)
    axes[1].set_xlabel("Accuracy (%)")
    axes[1].set_title("Best Test Accuracy")
    axes[1].set_xlim(left=max(0, min(results[n][5] for n in model_names) - 5))
    for i, n in enumerate(model_names):
        axes[1].text(results[n][5], i, f" {results[n][5]:.1f}%", va='center', fontsize=7)

    axes[2].barh(model_names, [throughputs[n] for n in model_names], color=colors)
    axes[2].set_xlabel("Images/sec")
    axes[2].set_title("Inference Throughput")
    for i, n in enumerate(model_names):
        axes[2].text(throughputs[n], i, f" {throughputs[n]:.0f}", va='center', fontsize=7)

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model_comparison_bars.png", dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/model_comparison_bars.png")

    print(f"\nDone! All Part A results saved to '{RESULTS_DIR}/'")
