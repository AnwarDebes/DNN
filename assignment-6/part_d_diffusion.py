"""
Part D: Diffusion Model (DDPM) on MNIST
- Forward diffusion process with linear noise schedule
- Shows examples of x_t for increasing t
- Trains a small CNN to predict noise ε
- Sampling: iteratively denoises from pure noise x_T → x_0
- Saves intermediate denoising steps as a "generation movie"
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
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results/part_d"
DATA_DIR = "data"
EPOCHS = 20
BATCH_SIZE = 128
LR = 1e-3
T = 300          # Total diffusion timesteps
BETA_START = 1e-4
BETA_END = 0.02
IMG_SIZE = 28


def get_noise_schedule(T, beta_start=BETA_START, beta_end=BETA_END):
    """Linear noise schedule."""
    betas = torch.linspace(beta_start, beta_end, T)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bar


class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)


class SimpleUNet(nn.Module):
    """A small CNN denoiser with timestep conditioning."""
    def __init__(self, time_emb_dim=64):
        super().__init__()
        self.time_emb = SinusoidalPositionEmbedding(time_emb_dim)
        self.time_fc = nn.Sequential(
            nn.Linear(time_emb_dim, 64),
            nn.ReLU(),
        )

        # Down path
        self.down1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 14x14
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 7x7
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
        )

        # Time conditioning injection
        self.time_proj = nn.Linear(64, 128)

        # Up path
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),  # 14x14
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, 3, stride=2, padding=1, output_padding=1),  # 28x28
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
        )

        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x, t):
        t_emb = self.time_emb(t)
        t_emb = self.time_fc(t_emb)

        # Down
        d1 = self.down1(x)       # 32 x 28 x 28
        d2 = self.down2(d1)      # 64 x 14 x 14

        # Bottleneck + time conditioning
        b = self.bottleneck(d2)   # 128 x 7 x 7
        t_proj = self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        b = b + t_proj

        # Up with skip connections
        u1 = self.up1(b)                        # 64 x 14 x 14
        u1 = torch.cat([u1, d2], dim=1)         # 128 x 14 x 14
        u2 = self.up2(u1)                       # 32 x 28 x 28
        u2 = torch.cat([u2, d1], dim=1)         # 64 x 28 x 28

        return self.final(u2)                   # 1 x 28 x 28


def forward_diffusion(x_0, t, alpha_bar):
    """q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)"""
    t_cpu = t.cpu()
    sqrt_alpha_bar = torch.sqrt(alpha_bar[t_cpu]).view(-1, 1, 1, 1).to(x_0.device)
    sqrt_one_minus = torch.sqrt(1 - alpha_bar[t_cpu]).view(-1, 1, 1, 1).to(x_0.device)
    noise = torch.randn_like(x_0)
    x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus * noise
    return x_t, noise


@torch.no_grad()
def sample(model, n_samples, betas, alphas, alpha_bar):
    """DDPM sampling: start from x_T ~ N(0, I), iteratively denoise."""
    model.eval()
    x = torch.randn(n_samples, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)
    intermediates = []

    save_steps = set(np.linspace(T - 1, 0, 20, dtype=int).tolist())

    for t_val in reversed(range(T)):
        t = torch.full((n_samples,), t_val, device=DEVICE, dtype=torch.long)
        predicted_noise = model(x, t)

        alpha_t = alphas[t_val]
        alpha_bar_t = alpha_bar[t_val]
        beta_t = betas[t_val]

        # DDPM update
        x = (1 / torch.sqrt(alpha_t)) * (
            x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise
        )

        if t_val > 0:
            noise = torch.randn_like(x)
            x = x + torch.sqrt(beta_t) * noise

        if t_val in save_steps:
            intermediates.append((t_val, x.cpu().clone()))

    return x, intermediates


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 60)
    print("Part D: Diffusion Model (DDPM)")
    print("=" * 60)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # Scale to [-1, 1]
    ])
    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    betas, alphas, alpha_bar = get_noise_schedule(T)

    model = SimpleUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"Device: {DEVICE}")
    print(f"Timesteps T: {T}")
    print(f"Beta schedule: [{BETA_START}, {BETA_END}] (linear)")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training for {EPOCHS} epochs...\n")

    # === Plot noise schedule ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ts = np.arange(T)
    ax1.plot(ts, betas.numpy(), color='blue')
    ax1.set_title("Noise Schedule: βₜ (Linear)")
    ax1.set_xlabel("Timestep t")
    ax1.set_ylabel("βₜ")
    ax1.grid(True)

    ax2.plot(ts, alpha_bar.numpy(), color='red')
    ax2.set_title("Cumulative Product: ᾱₜ = ∏αₛ")
    ax2.set_xlabel("Timestep t")
    ax2.set_ylabel("ᾱₜ")
    ax2.grid(True)
    fig.suptitle("DDPM Noise Schedule", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/noise_schedule.png", dpi=150)
    plt.close()
    print("Saved noise schedule plot.")

    # === Visualize forward diffusion process ===
    sample_img = train_dataset[0][0].unsqueeze(0)  # 1 x 1 x 28 x 28
    timesteps_to_show = [0, 25, 50, 100, 150, 200, 250, 299]
    fig, axes = plt.subplots(1, len(timesteps_to_show), figsize=(16, 2.5))
    for i, t_val in enumerate(timesteps_to_show):
        t = torch.tensor([t_val])
        x_t, _ = forward_diffusion(sample_img, t, alpha_bar)
        img = (x_t[0, 0].cpu() + 1) / 2  # Scale back to [0, 1]
        axes[i].imshow(img.clamp(0, 1), cmap='gray')
        axes[i].set_title(f"t={t_val}", fontsize=10)
        axes[i].axis('off')
    fig.suptitle("Forward Diffusion Process: Image → Noise", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/forward_diffusion.png", dpi=150)
    plt.close()
    print("Saved forward diffusion visualization.")

    # === Training ===
    losses = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0
        for images, _ in train_loader:
            images = images.to(DEVICE)
            t = torch.randint(0, T, (images.size(0),), device=DEVICE)
            x_t, noise = forward_diffusion(images, t, alpha_bar)
            predicted_noise = model(x_t, t)
            loss = F.mse_loss(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch:2d}/{EPOCHS} | Loss: {avg_loss:.6f}")

    # Plot training loss
    plt.figure(figsize=(8, 4))
    plt.plot(losses, marker='o')
    plt.title("Diffusion Model Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (noise prediction)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/training_loss.png", dpi=150)
    plt.close()

    # === Sampling ===
    print("\nGenerating samples (this may take a moment)...")
    generated, intermediates = sample(model, 10, betas, alphas, alpha_bar)
    generated = (generated + 1) / 2  # Scale to [0, 1]

    # Final generated samples (large grid)
    gen_50, _ = sample(model, 50, betas, alphas, alpha_bar)
    gen_50 = (gen_50 + 1) / 2

    fig, axes = plt.subplots(5, 10, figsize=(15, 8))
    for i in range(50):
        r, c = i // 10, i % 10
        axes[r, c].imshow(gen_50[i, 0].cpu().clamp(0, 1), cmap='gray')
        axes[r, c].axis('off')
    fig.suptitle("Diffusion Model: Generated Samples", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/generated_samples.png", dpi=150)
    plt.close()
    print("Saved generated samples.")

    # === Denoising "movie" - show intermediate steps ===
    n_steps = len(intermediates)
    fig, axes = plt.subplots(n_steps, 10, figsize=(15, 2 * n_steps))
    for row, (t_val, imgs) in enumerate(intermediates):
        for col in range(10):
            img = (imgs[col, 0] + 1) / 2
            axes[row, col].imshow(img.clamp(0, 1), cmap='gray')
            axes[row, col].axis('off')
        axes[row, 0].set_ylabel(f"t={t_val}", fontsize=9, rotation=0, labelpad=30)
    fig.suptitle("Diffusion Sampling: Denoising Process (x_T → x_0)", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/denoising_movie.png", dpi=150)
    plt.close()
    print("Saved denoising movie visualization.")

    # Save samples for comparison
    torch.save({'generated': generated[:10].cpu()}, f"{RESULTS_DIR}/samples.pt")
    print(f"\nAll Part D results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
