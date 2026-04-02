"""
Train a small CNN on CIFAR-10 and save the model for XAI experiments.
Also saves per-class accuracy and a training curve for the report.
"""
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']


class SimpleCNN(nn.Module):
    """Small CNN for CIFAR-10 classification."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),   # conv1
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),  # conv2
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),  # conv3
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),  # conv4
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1), # conv5
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),                   # -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def train():
    print(f"Using device: {DEVICE}")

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

    trainset = datasets.CIFAR10(root="./data", train=True, download=True,
                                transform=transform_train)
    testset = datasets.CIFAR10(root="./data", train=False, download=True,
                               transform=transform_test)
    trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)

    model = SimpleCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    history = {"train_loss": [], "train_acc": [], "test_acc": []}
    num_epochs = 25

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in trainloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        scheduler.step()
        train_acc = 100.0 * correct / total
        avg_loss = running_loss / len(trainloader)

        # Test accuracy each epoch
        model.eval()
        t_correct = 0
        t_total = 0
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                t_total += labels.size(0)
                t_correct += predicted.eq(labels).sum().item()
        test_acc = 100.0 * t_correct / t_total

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch+1}/{num_epochs}  Loss: {avg_loss:.4f}  "
              f"Train Acc: {train_acc:.2f}%  Test Acc: {test_acc:.2f}%")

    # Per-class accuracy
    model.eval()
    class_correct = [0] * 10
    class_total = [0] * 10
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            for j in range(labels.size(0)):
                label = labels[j].item()
                class_total[label] += 1
                class_correct[label] += (predicted[j] == labels[j]).item()

    print(f"\nFinal Test Accuracy: {history['test_acc'][-1]:.2f}%")
    print("\nPer-class accuracy:")
    per_class = {}
    for i in range(10):
        acc = 100.0 * class_correct[i] / class_total[i]
        per_class[CIFAR10_CLASSES[i]] = acc
        print(f"  {CIFAR10_CLASSES[i]:>12s}: {acc:.1f}%")

    # Save model
    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "cifar10_cnn.pth"))
    print("\nModel saved to results/cifar10_cnn.pth")

    # Save training history
    with open(os.path.join(RESULTS_DIR, "training_history.json"), "w") as f:
        json.dump({"history": history, "per_class_accuracy": per_class}, f, indent=2)

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, num_epochs + 1)
    ax1.plot(epochs, history["train_loss"], "b-", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-", linewidth=2, label="Train")
    ax2.plot(epochs, history["test_acc"], "r-", linewidth=2, label="Test")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved training_curves.png")

    # Per-class bar chart
    fig, ax = plt.subplots(figsize=(10, 4))
    classes = list(per_class.keys())
    accs = list(per_class.values())
    colors = plt.cm.tab10(range(10))
    bars = ax.bar(classes, accs, color=colors)
    ax.axhline(y=history['test_acc'][-1], color='red', linestyle='--', label=f"Overall: {history['test_acc'][-1]:.1f}%")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Class Test Accuracy")
    ax.legend()
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f"{acc:.1f}",
                ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "per_class_accuracy.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved per_class_accuracy.png")


if __name__ == "__main__":
    train()
