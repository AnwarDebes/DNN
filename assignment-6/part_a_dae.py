"""
Part A: Denoising Autoencoder on MNIST
- Implements a simple CNN-based autoencoder
- Adds random noise to images and trains the model to reconstruct clean images
- Also demonstrates systematic error (text label overlay)
- Generates and saves sample reconstructions
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results/part_a"
DATA_DIR = "data"
EPOCHS = 15
BATCH_SIZE = 128
NOISE_FACTOR = 0.5
LR = 1e-3


class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),  # 28x28 -> 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 14x14 -> 7x7
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=1, padding=1),  # 7x7 -> 7x7
            nn.ReLU(),
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=1, padding=1),  # 7x7
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),  # 28x28
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat


def add_noise(images, noise_factor=NOISE_FACTOR):
    noisy = images + noise_factor * torch.randn_like(images)
    return torch.clamp(noisy, 0.0, 1.0)


def add_label_overlay(images, labels):
    """Add text label on top of images as systematic error."""
    overlaid = images.clone().cpu().numpy()
    for i in range(len(images)):
        img = (overlaid[i, 0] * 255).astype(np.uint8)
        pil_img = Image.fromarray(img, mode='L')
        draw = ImageDraw.Draw(pil_img)
        draw.text((2, 2), str(labels[i].item()), fill=255)
        overlaid[i, 0] = np.array(pil_img).astype(np.float32) / 255.0
    return torch.tensor(overlaid, dtype=torch.float32)


def train(model, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for images, _ in train_loader:
        images = images.to(DEVICE)
        noisy = add_noise(images).to(DEVICE)
        output = model(noisy)
        loss = criterion(output, images)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 60)
    print("Part A: Denoising Autoencoder")
    print("=" * 60)

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = DenoisingAutoencoder().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    print(f"Device: {DEVICE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training for {EPOCHS} epochs...\n")

    losses = []
    for epoch in range(1, EPOCHS + 1):
        loss = train(model, train_loader, optimizer, criterion)
        losses.append(loss)
        print(f"Epoch {epoch:2d}/{EPOCHS} | Loss: {loss:.6f}")

    # Plot training loss
    plt.figure(figsize=(8, 4))
    plt.plot(losses, marker='o')
    plt.title("DAE Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/training_loss.png", dpi=150)
    plt.close()

    # Generate samples - random noise denoising
    model.eval()
    test_images, test_labels = next(iter(test_loader))
    test_images = test_images[:10]
    test_labels = test_labels[:10]
    noisy_images = add_noise(test_images)

    with torch.no_grad():
        reconstructed = model(noisy_images.to(DEVICE)).cpu()

    fig, axes = plt.subplots(3, 10, figsize=(15, 5))
    for i in range(10):
        axes[0, i].imshow(test_images[i, 0], cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(noisy_images[i, 0], cmap='gray')
        axes[1, i].axis('off')
        axes[2, i].imshow(reconstructed[i, 0], cmap='gray')
        axes[2, i].axis('off')
    axes[0, 0].set_title("Original", fontsize=10)
    axes[1, 0].set_title("Noisy", fontsize=10)
    axes[2, 0].set_title("Reconstructed", fontsize=10)
    fig.suptitle("Denoising Autoencoder: Random Noise Removal", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/random_noise_samples.png", dpi=150)
    plt.close()
    print(f"\nSaved random noise denoising samples.")

    # Generate samples - label overlay (systematic error)
    overlaid_images = add_label_overlay(test_images, test_labels)
    with torch.no_grad():
        reconstructed_overlay = model(overlaid_images.to(DEVICE)).cpu()

    fig, axes = plt.subplots(3, 10, figsize=(15, 5))
    for i in range(10):
        axes[0, i].imshow(test_images[i, 0], cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(overlaid_images[i, 0], cmap='gray')
        axes[1, i].axis('off')
        axes[2, i].imshow(reconstructed_overlay[i, 0], cmap='gray')
        axes[2, i].axis('off')
    axes[0, 0].set_title("Original", fontsize=10)
    axes[1, 0].set_title("Label Overlay", fontsize=10)
    axes[2, 0].set_title("Reconstructed", fontsize=10)
    fig.suptitle("Denoising Autoencoder: Systematic Error (Label Overlay) Removal", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/label_overlay_samples.png", dpi=150)
    plt.close()
    print(f"Saved label overlay denoising samples.")

    # Different noise levels comparison
    noise_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    fig, axes = plt.subplots(len(noise_levels) + 1, 10, figsize=(15, 2 * (len(noise_levels) + 1)))
    for i in range(10):
        axes[0, i].imshow(test_images[i, 0], cmap='gray')
        axes[0, i].axis('off')
    axes[0, 0].set_title("Original", fontsize=9)

    for row, nf in enumerate(noise_levels, 1):
        noisy = add_noise(test_images, nf)
        with torch.no_grad():
            recon = model(noisy.to(DEVICE)).cpu()
        for i in range(10):
            axes[row, i].imshow(recon[i, 0], cmap='gray')
            axes[row, i].axis('off')
        axes[row, 0].set_title(f"σ={nf}", fontsize=9)

    fig.suptitle("DAE Reconstruction at Different Noise Levels", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/noise_level_comparison.png", dpi=150)
    plt.close()
    print(f"Saved noise level comparison.")

    # === Quantitative Metrics ===
    print("\n--- Quantitative Evaluation on Test Set ---")
    total_mse, total_psnr, total_ssim, n_batches = 0, 0, 0, 0
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(DEVICE)
            noisy = add_noise(images).to(DEVICE)
            recon = model(noisy)
            # MSE
            mse = F.mse_loss(recon, images).item()
            total_mse += mse
            # PSNR
            psnr = 10 * np.log10(1.0 / (mse + 1e-10))
            total_psnr += psnr
            # SSIM (simplified structural similarity)
            mu_x = images.mean(dim=[2, 3], keepdim=True)
            mu_y = recon.mean(dim=[2, 3], keepdim=True)
            sigma_x = ((images - mu_x) ** 2).mean(dim=[2, 3], keepdim=True)
            sigma_y = ((recon - mu_y) ** 2).mean(dim=[2, 3], keepdim=True)
            sigma_xy = ((images - mu_x) * (recon - mu_y)).mean(dim=[2, 3], keepdim=True)
            C1, C2 = 0.01 ** 2, 0.03 ** 2
            ssim_val = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                       ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
            total_ssim += ssim_val.mean().item()
            n_batches += 1

    avg_mse = total_mse / n_batches
    avg_psnr = total_psnr / n_batches
    avg_ssim = total_ssim / n_batches
    print(f"  MSE:  {avg_mse:.6f}")
    print(f"  PSNR: {avg_psnr:.2f} dB")
    print(f"  SSIM: {avg_ssim:.4f}")

    # Save generated samples for final comparison
    torch.save({
        'original': test_images,
        'noisy': noisy_images,
        'reconstructed': reconstructed,
        'metrics': {'mse': avg_mse, 'psnr': avg_psnr, 'ssim': avg_ssim},
    }, f"{RESULTS_DIR}/samples.pt")
    print(f"\nAll Part A results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
