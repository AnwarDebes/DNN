"""
Comparison: Comprehensive side-by-side comparison of all four generative models.
Includes visual comparison, quantitative metrics, pixel statistics, and a summary table.
Run this after running parts A, B, C, and D.
"""

import os
import time
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

RESULTS_DIR = "results"
DATA_DIR = "data"


def compute_pixel_stats(samples):
    """Compute pixel-level statistics for generated samples."""
    samples_np = samples[:, 0].numpy()
    return {
        'mean_intensity': float(samples_np.mean()),
        'std_intensity': float(samples_np.std()),
        'min': float(samples_np.min()),
        'max': float(samples_np.max()),
        'sharpness': float(np.mean(np.abs(np.diff(samples_np, axis=-1))) +
                          np.mean(np.abs(np.diff(samples_np, axis=-2)))),
    }


def compute_diversity(samples):
    """Compute inter-sample diversity (avg pairwise L2 distance)."""
    n = len(samples)
    flat = samples.view(n, -1)
    dists = torch.cdist(flat, flat)
    mask = ~torch.eye(n, dtype=bool)
    return dists[mask].mean().item()


def main():
    print("=" * 60)
    print("Comprehensive Comparison: All Generative Models")
    print("=" * 60)

    # Load real MNIST test data for reference statistics
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=10, shuffle=True)
    real_images, _ = next(iter(test_loader))

    # Load samples from each model
    models = {}
    metrics = {}

    a_path = f"{RESULTS_DIR}/part_a/samples.pt"
    if os.path.exists(a_path):
        data = torch.load(a_path, weights_only=False)
        models['DAE'] = data['reconstructed'][:10]
        metrics['DAE'] = data.get('metrics', {})
    else:
        print("Warning: Part A samples not found.")

    b_path = f"{RESULTS_DIR}/part_b/samples.pt"
    if os.path.exists(b_path):
        data = torch.load(b_path, weights_only=False)
        models['VAE'] = data['generated'][:10]
        metrics['VAE'] = data.get('metrics', {})
    else:
        print("Warning: Part B samples not found.")

    c_path = f"{RESULTS_DIR}/part_c/samples.pt"
    if os.path.exists(c_path):
        data = torch.load(c_path, weights_only=False)
        models['GAN'] = data['generated'][:10]
        metrics['GAN'] = data.get('metrics', {})
    else:
        print("Warning: Part C samples not found.")

    d_path = f"{RESULTS_DIR}/part_d/samples.pt"
    if os.path.exists(d_path):
        data = torch.load(d_path, weights_only=False)
        models['Diffusion'] = data['generated'][:10]
        metrics['Diffusion'] = data.get('metrics', {})
    else:
        print("Warning: Part D samples not found.")

    if not models:
        print("No model samples found. Run individual parts first.")
        return

    # === 1. Visual Comparison (with real images as reference) ===
    n_models = len(models) + 1  # +1 for real images
    n_samples = 10

    fig, axes = plt.subplots(n_models, n_samples, figsize=(15, 3 * n_models))

    # First row: real images
    for col in range(n_samples):
        axes[0, col].imshow(real_images[col, 0].numpy(), cmap='gray')
        axes[0, col].axis('off')
    axes[0, 0].set_ylabel("Real\n(MNIST)", fontsize=12, rotation=0, labelpad=60, va='center')

    for row, (name, samples) in enumerate(models.items(), 1):
        for col in range(min(n_samples, len(samples))):
            img = samples[col, 0].cpu().numpy()
            img = np.clip(img, 0, 1)
            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].axis('off')
        axes[row, 0].set_ylabel(name, fontsize=12, rotation=0, labelpad=60, va='center')

    fig.suptitle("Comparison: Real vs Generated Samples Across All Models", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved visual comparison (with real images as reference).")

    # === 2. Pixel Statistics Comparison ===
    print("\n" + "=" * 80)
    print("Pixel-Level Statistics Comparison")
    print("=" * 80)
    all_stats = {'Real': compute_pixel_stats(real_images)}
    for name, samples in models.items():
        all_stats[name] = compute_pixel_stats(samples)

    header = f"{'Model':<12} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8} {'Sharpness':>10}"
    print(header)
    print("-" * len(header))
    for name, stats in all_stats.items():
        print(f"{name:<12} {stats['mean_intensity']:>8.4f} {stats['std_intensity']:>8.4f} "
              f"{stats['min']:>8.4f} {stats['max']:>8.4f} {stats['sharpness']:>10.4f}")

    # Bar chart of pixel statistics
    model_names = list(all_stats.keys())
    stat_names = ['mean_intensity', 'std_intensity', 'sharpness']
    stat_labels = ['Mean Intensity', 'Std Intensity', 'Edge Sharpness']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
    for idx, (stat, label) in enumerate(zip(stat_names, stat_labels)):
        values = [all_stats[m][stat] for m in model_names]
        bars = axes[idx].bar(model_names, values, color=colors[:len(model_names)])
        axes[idx].set_title(label)
        axes[idx].grid(axis='y', alpha=0.3)
        # Highlight the Real bar
        bars[0].set_edgecolor('black')
        bars[0].set_linewidth(2)
    fig.suptitle("Pixel Statistics: Real vs Generated", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/pixel_statistics.png", dpi=150)
    plt.close()
    print("Saved pixel statistics comparison.")

    # === 3. Diversity Comparison ===
    print("\n" + "=" * 60)
    print("Sample Diversity (Avg Pairwise L2 Distance)")
    print("=" * 60)
    diversity_scores = {'Real': compute_diversity(real_images)}
    for name, samples in models.items():
        diversity_scores[name] = compute_diversity(samples)

    for name, score in diversity_scores.items():
        print(f"  {name:<12}: {score:.4f}")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(diversity_scores.keys(), diversity_scores.values(),
                   color=colors[:len(diversity_scores)])
    bars[0].set_edgecolor('black')
    bars[0].set_linewidth(2)
    plt.title("Sample Diversity: Average Pairwise L2 Distance")
    plt.ylabel("Avg L2 Distance")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/diversity_comparison.png", dpi=150)
    plt.close()
    print("Saved diversity comparison.")

    # === 4. Intensity Histograms ===
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(4 * (len(models) + 1), 4))
    axes[0].hist(real_images[:, 0].numpy().flatten(), bins=50, color=colors[0], alpha=0.7, density=True)
    axes[0].set_title("Real")
    axes[0].set_xlabel("Pixel Intensity")
    for idx, (name, samples) in enumerate(models.items(), 1):
        axes[idx].hist(samples[:, 0].numpy().flatten(), bins=50, color=colors[idx], alpha=0.7, density=True)
        axes[idx].set_title(name)
        axes[idx].set_xlabel("Pixel Intensity")
    fig.suptitle("Pixel Intensity Distributions", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/intensity_histograms.png", dpi=150)
    plt.close()
    print("Saved intensity histograms.")

    # === 5. Training Loss Curves (combined) ===
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    loss_files = [
        ("Part A: DAE", f"{RESULTS_DIR}/part_a/training_loss.png"),
        ("Part B: VAE", f"{RESULTS_DIR}/part_b/training_loss.png"),
        ("Part C: GAN", f"{RESULTS_DIR}/part_c/training_loss.png"),
        ("Part D: Diffusion", f"{RESULTS_DIR}/part_d/training_loss.png"),
    ]
    for idx, (title, path) in enumerate(loss_files):
        r, c = idx // 2, idx % 2
        if os.path.exists(path):
            img = plt.imread(path)
            axes[r, c].imshow(img)
        axes[r, c].set_title(title, fontsize=12)
        axes[r, c].axis('off')
    fig.suptitle("Training Loss Curves: All Models", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/all_training_losses.png", dpi=150)
    plt.close()
    print("Saved combined training loss curves.")

    # === 6. Comprehensive Summary Table ===
    print("\n" + "=" * 90)
    print("COMPREHENSIVE MODEL COMPARISON")
    print("=" * 90)
    print(f"{'Property':<25} {'DAE':<15} {'VAE':<15} {'GAN':<15} {'Diffusion':<15}")
    print("-" * 90)
    print(f"{'Type':<25} {'Deterministic':<15} {'Probabilistic':<15} {'Adversarial':<15} {'Score-based':<15}")
    print(f"{'Generation Method':<25} {'Reconstruct':<15} {'Sample z~N':<15} {'G(z)':<15} {'Denoise xT→x0':<15}")
    print(f"{'Loss Function':<25} {'MSE':<15} {'ELBO(BCE+KL)':<15} {'BCE(adv.)':<15} {'MSE(noise)':<15}")
    print(f"{'Latent Space':<25} {'Fixed':<15} {'Continuous':<15} {'Random z':<15} {'Noise schedule':<15}")
    print(f"{'Can Generate New?':<25} {'No(recon.)':<15} {'Yes':<15} {'Yes':<15} {'Yes':<15}")
    print(f"{'Training Stability':<25} {'Stable':<15} {'Stable':<15} {'Unstable':<15} {'Stable':<15}")

    if diversity_scores:
        for name in ['DAE', 'VAE', 'GAN', 'Diffusion']:
            if name not in diversity_scores:
                diversity_scores[name] = 'N/A'
        print(f"{'Sample Diversity':<25} ", end="")
        for name in ['DAE', 'VAE', 'GAN', 'Diffusion']:
            val = diversity_scores.get(name, 'N/A')
            if isinstance(val, float):
                print(f"{val:<15.4f}", end="")
            else:
                print(f"{val:<15}", end="")
        print()

    print("=" * 90)
    print("\nKey Observations:")
    print("  - DAE: Best at denoising/reconstruction, but cannot generate truly new samples")
    print("  - VAE: Smooth latent space enables interpolation, but samples tend to be blurry")
    print("  - GAN: Sharpest samples, but training can be unstable (mode collapse risk)")
    print("  - Diffusion: High quality with stable training, but slow sampling (iterative)")
    print("=" * 90)


if __name__ == "__main__":
    main()
