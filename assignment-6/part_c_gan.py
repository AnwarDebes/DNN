"""
Part C: Generative Adversarial Network (GAN) on MNIST
- Generator G(z) → x̂
- Discriminator D(x) → probability real/fake
- Uses CNN-style architecture
- Generates samples and tracks training dynamics
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results/part_c"
DATA_DIR = "data"
EPOCHS = 30
BATCH_SIZE = 128
LATENT_DIM = 100
LR = 2e-4


class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 7 * 7),
            nn.ReLU(),
        )
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 14x14
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 28x28
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(-1, 256, 7, 7)
        return self.conv(h)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 64, 4, stride=2, padding=1),   # 14x14
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 7x7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)


def train_epoch(G, D, train_loader, opt_g, opt_d, criterion):
    G.train()
    D.train()
    d_losses, g_losses = [], []

    for real_images, _ in train_loader:
        batch_size = real_images.size(0)
        real_images = real_images.to(DEVICE)
        # Scale to [-1, 1] for tanh generator
        real_images = real_images * 2 - 1

        real_labels = torch.ones(batch_size, 1, device=DEVICE)
        fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

        # Train Discriminator
        z = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
        fake_images = G(z).detach()

        d_real = D(real_images)
        d_fake = D(fake_images)
        d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)

        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        # Train Generator
        z = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
        fake_images = G(z)
        d_fake = D(fake_images)
        g_loss = criterion(d_fake, real_labels)

        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()

        d_losses.append(d_loss.item())
        g_losses.append(g_loss.item())

    return np.mean(d_losses), np.mean(g_losses)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 60)
    print("Part C: Generative Adversarial Network (GAN)")
    print("=" * 60)

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    G = Generator(LATENT_DIM).to(DEVICE)
    D = Discriminator().to(DEVICE)
    opt_g = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_d = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    print(f"Device: {DEVICE}")
    print(f"Generator parameters: {sum(p.numel() for p in G.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in D.parameters()):,}")
    print(f"Training for {EPOCHS} epochs...\n")

    # Fixed noise for consistent visualization
    fixed_z = torch.randn(50, LATENT_DIM, device=DEVICE)

    d_history, g_history = [], []
    generation_snapshots = []

    for epoch in range(1, EPOCHS + 1):
        d_loss, g_loss = train_epoch(G, D, train_loader, opt_g, opt_d, criterion)
        d_history.append(d_loss)
        g_history.append(g_loss)
        print(f"Epoch {epoch:2d}/{EPOCHS} | D Loss: {d_loss:.4f} | G Loss: {g_loss:.4f}")

        # Save snapshots at certain epochs
        if epoch in [1, 5, 10, 15, 20, 25, 30]:
            G.eval()
            with torch.no_grad():
                samples = G(fixed_z).cpu()
                samples = (samples + 1) / 2  # Scale back to [0, 1]
            generation_snapshots.append((epoch, samples))
            G.train()

    # Plot training losses
    plt.figure(figsize=(10, 4))
    plt.plot(d_history, label='Discriminator Loss', alpha=0.8)
    plt.plot(g_history, label='Generator Loss', alpha=0.8)
    plt.title("GAN Training Dynamics")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/training_loss.png", dpi=150)
    plt.close()

    # Plot generation progress over epochs
    n_snapshots = len(generation_snapshots)
    fig, axes = plt.subplots(n_snapshots, 10, figsize=(15, 2 * n_snapshots))
    for row, (epoch, samples) in enumerate(generation_snapshots):
        for col in range(10):
            axes[row, col].imshow(samples[col, 0], cmap='gray')
            axes[row, col].axis('off')
        axes[row, 0].set_ylabel(f"Epoch {epoch}", fontsize=10, rotation=0, labelpad=50)
    fig.suptitle("GAN: Generation Progress Over Training", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/generation_progress.png", dpi=150)
    plt.close()
    print("\nSaved generation progress.")

    # Final generated samples
    G.eval()
    with torch.no_grad():
        z = torch.randn(50, LATENT_DIM, device=DEVICE)
        final_samples = G(z).cpu()
        final_samples = (final_samples + 1) / 2

    fig, axes = plt.subplots(5, 10, figsize=(15, 8))
    for i in range(50):
        r, c = i // 10, i % 10
        axes[r, c].imshow(final_samples[i, 0], cmap='gray')
        axes[r, c].axis('off')
    fig.suptitle("GAN: Final Generated Samples", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/generated_samples.png", dpi=150)
    plt.close()
    print("Saved final generated samples.")

    # === Mode collapse analysis: pixel diversity ===
    with torch.no_grad():
        z_diversity = torch.randn(200, LATENT_DIM, device=DEVICE)
        diverse_samples = G(z_diversity).cpu()
        diverse_samples = (diverse_samples + 1) / 2

    # Compute pairwise pixel-level std across samples
    pixel_std = diverse_samples.std(dim=0).mean().item()
    print(f"\nPixel-level std across 200 generated samples: {pixel_std:.4f}")
    print(f"(Higher = more diverse, lower may indicate mode collapse)")

    # Show diversity grid: mean and std of generated images
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    ax1.imshow(diverse_samples.mean(dim=0)[0], cmap='gray')
    ax1.set_title("Mean of 200 Generated Images")
    ax1.axis('off')
    ax2.imshow(diverse_samples.std(dim=0)[0], cmap='hot')
    ax2.set_title("Std of 200 Generated Images")
    ax2.axis('off')
    fig.suptitle("GAN: Mode Collapse Analysis", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/mode_collapse_analysis.png", dpi=150)
    plt.close()
    print("Saved mode collapse analysis.")

    # Save samples for comparison
    torch.save({
        'generated': final_samples[:10],
        'metrics': {'pixel_diversity': pixel_std, 'final_g_loss': g_history[-1], 'final_d_loss': d_history[-1]},
    }, f"{RESULTS_DIR}/samples.pt")
    print(f"\nAll Part C results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
