"""
Part B: Variational Autoencoder (VAE) on MNIST
- Encoder outputs μ(x) and log σ²(x)
- Uses reparameterization trick for training
- Generates samples from the latent space
- Visualizes latent space and interpolations
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results/part_b"
DATA_DIR = "data"
EPOCHS = 20
BATCH_SIZE = 128
LATENT_DIM = 16
LR = 1e-3


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),   # 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 7x7
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        # Decoder
        self.fc_decode = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),   # 28x28
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, 64, 7, 7)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


def vae_loss(x_hat, x, mu, logvar):
    recon_loss = F.binary_cross_entropy(x_hat, x, reduction='sum')
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss, recon_loss, kl_loss


def train(model, train_loader, optimizer):
    model.train()
    total_loss, total_recon, total_kl = 0, 0, 0
    for images, _ in train_loader:
        images = images.to(DEVICE)
        x_hat, mu, logvar = model(images)
        loss, recon, kl = vae_loss(x_hat, images, mu, logvar)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
    n = len(train_loader.dataset)
    return total_loss / n, total_recon / n, total_kl / n


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 60)
    print("Part B: Variational Autoencoder (VAE)")
    print("=" * 60)

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = VAE(LATENT_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"Device: {DEVICE}")
    print(f"Latent dimension: {LATENT_DIM}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training for {EPOCHS} epochs...\n")

    history = {'total': [], 'recon': [], 'kl': []}
    for epoch in range(1, EPOCHS + 1):
        total, recon, kl = train(model, train_loader, optimizer)
        history['total'].append(total)
        history['recon'].append(recon)
        history['kl'].append(kl)
        print(f"Epoch {epoch:2d}/{EPOCHS} | Total: {total:.2f} | Recon: {recon:.2f} | KL: {kl:.2f}")

    # Plot training losses
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history['total'], label='Total', marker='o')
    ax1.plot(history['recon'], label='Reconstruction', marker='s')
    ax1.set_title("VAE Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history['kl'], label='KL Divergence', color='red', marker='^')
    ax2.set_title("KL Divergence")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("KL Loss")
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/training_loss.png", dpi=150)
    plt.close()

    model.eval()

    # Reconstruction samples
    test_images, test_labels = next(iter(test_loader))
    test_images = test_images[:10].to(DEVICE)
    with torch.no_grad():
        recon, _, _ = model(test_images)

    fig, axes = plt.subplots(2, 10, figsize=(15, 3))
    for i in range(10):
        axes[0, i].imshow(test_images[i, 0].cpu(), cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(recon[i, 0].cpu(), cmap='gray')
        axes[1, i].axis('off')
    axes[0, 0].set_title("Original", fontsize=10)
    axes[1, 0].set_title("Reconstructed", fontsize=10)
    fig.suptitle("VAE: Reconstruction Samples", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/reconstruction_samples.png", dpi=150)
    plt.close()
    print("\nSaved reconstruction samples.")

    # Generate new samples from random latent vectors
    with torch.no_grad():
        z = torch.randn(50, LATENT_DIM).to(DEVICE)
        generated = model.decode(z).cpu()

    fig, axes = plt.subplots(5, 10, figsize=(15, 8))
    for i in range(50):
        r, c = i // 10, i % 10
        axes[r, c].imshow(generated[i, 0], cmap='gray')
        axes[r, c].axis('off')
    fig.suptitle("VAE: Generated Samples from Random Latent Vectors", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/generated_samples.png", dpi=150)
    plt.close()
    print("Saved generated samples.")

    # Latent space visualization (2D projection using first 2 dims if latent_dim >= 2)
    all_mu = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            mu, _ = model.encode(images.to(DEVICE))
            all_mu.append(mu.cpu())
            all_labels.append(labels)
    all_mu = torch.cat(all_mu, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()

    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(all_mu[:, 0], all_mu[:, 1], c=all_labels, cmap='tab10', s=2, alpha=0.6)
    plt.colorbar(scatter, label='Digit Class')
    plt.title("VAE Latent Space (First 2 Dimensions)")
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/latent_space.png", dpi=150)
    plt.close()
    print("Saved latent space visualization.")

    # Latent space interpolation between two digits
    with torch.no_grad():
        # Find a '3' and a '7'
        idx_3 = (torch.tensor(all_labels) == 3).nonzero()[0].item()
        idx_7 = (torch.tensor(all_labels) == 7).nonzero()[0].item()
        z_3 = torch.tensor(all_mu[idx_3]).unsqueeze(0).to(DEVICE)
        z_7 = torch.tensor(all_mu[idx_7]).unsqueeze(0).to(DEVICE)

        n_steps = 10
        fig, axes = plt.subplots(1, n_steps, figsize=(15, 2))
        for i in range(n_steps):
            alpha = i / (n_steps - 1)
            z_interp = (1 - alpha) * z_3 + alpha * z_7
            img = model.decode(z_interp).cpu()
            axes[i].imshow(img[0, 0], cmap='gray')
            axes[i].axis('off')
            axes[i].set_title(f"α={alpha:.1f}", fontsize=8)
        fig.suptitle("VAE: Latent Space Interpolation (3 → 7)", fontsize=14)
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/interpolation.png", dpi=150)
        plt.close()
        print("Saved interpolation samples.")

    # === Latent space grid manifold (2D grid sampling) ===
    with torch.no_grad():
        grid_size = 15
        # Sample from a grid in the first 2 latent dims
        z_base = torch.zeros(1, LATENT_DIM).to(DEVICE)
        grid_range = torch.linspace(-3, 3, grid_size)
        canvas = np.zeros((28 * grid_size, 28 * grid_size))
        for i, z0 in enumerate(grid_range):
            for j, z1 in enumerate(grid_range):
                z_sample = z_base.clone()
                z_sample[0, 0] = z0
                z_sample[0, 1] = z1
                img = model.decode(z_sample).cpu()[0, 0].numpy()
                canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = img
        plt.figure(figsize=(10, 10))
        plt.imshow(canvas, cmap='gray')
        plt.title("VAE: 2D Latent Space Manifold (z[0] vs z[1])", fontsize=14)
        plt.xlabel("z[1] →")
        plt.ylabel("z[0] →")
        plt.xticks(np.linspace(0, 28 * grid_size, 7), [f"{v:.1f}" for v in np.linspace(-3, 3, 7)])
        plt.yticks(np.linspace(0, 28 * grid_size, 7), [f"{v:.1f}" for v in np.linspace(-3, 3, 7)])
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/latent_manifold.png", dpi=150)
        plt.close()
        print("Saved latent manifold grid.")

    # === Quantitative Metrics ===
    print("\n--- Quantitative Evaluation on Test Set ---")
    total_recon_mse, n_batches = 0, 0
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(DEVICE)
            recon, _, _ = model(images)
            total_recon_mse += F.mse_loss(recon, images).item()
            n_batches += 1
    avg_recon_mse = total_recon_mse / n_batches
    avg_psnr = 10 * np.log10(1.0 / (avg_recon_mse + 1e-10))
    print(f"  Reconstruction MSE:  {avg_recon_mse:.6f}")
    print(f"  Reconstruction PSNR: {avg_psnr:.2f} dB")
    print(f"  Final KL Divergence: {history['kl'][-1]:.2f}")

    # Save samples for comparison
    with torch.no_grad():
        z = torch.randn(10, LATENT_DIM).to(DEVICE)
        gen_for_compare = model.decode(z).cpu()
    torch.save({
        'generated': gen_for_compare,
        'metrics': {'recon_mse': avg_recon_mse, 'psnr': avg_psnr, 'kl': history['kl'][-1]},
    }, f"{RESULTS_DIR}/samples.pt")
    print(f"\nAll Part B results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
