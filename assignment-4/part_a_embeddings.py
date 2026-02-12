"""
DNN Assignment 4 - Part A: Learning Image Embeddings from Scratch
A1: Autoencoder-Based Image Embeddings
A2: Contrastive Image Embeddings (Pairwise + SimCLR with NT-Xent)
Dataset: CIFAR-10

Produces:
  - Autoencoder training loss curve + reconstructions
  - Latent space interpolation between images
  - Contrastive (pairwise) training + SimCLR training
  - t-SNE / PCA / UMAP visualizations for all methods
  - Silhouette scores and clustering quality metrics
  - Intra-class vs inter-class distance analysis
  - Nearest neighbor retrieval visualization
  - Linear probe accuracy comparison
  - Embedding dimension ablation study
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
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

RESULTS_DIR = "results/part_a_embeddings"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=0)
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=0)

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def unnormalize(img):
    return (img.cpu() * STD + MEAN).clamp(0, 1)


# ===================================================================
# A1: AUTOENCODER-BASED IMAGE EMBEDDINGS
# ===================================================================
print("\n" + "=" * 60)
print("A1: AUTOENCODER-BASED IMAGE EMBEDDINGS")
print("=" * 60)

LATENT_DIM = 64


class Encoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(128 * 4 * 4, latent_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 128, 4, 4)
        return self.deconv(x)


class Autoencoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z


ae = Autoencoder(LATENT_DIM).to(device)
optimizer = optim.Adam(ae.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
criterion = nn.MSELoss()

ae_losses = []
EPOCHS_AE = 40
snapshot_epochs = [1, 10, 20, 40]
reconstruction_snapshots = {}

print(f"Training autoencoder for {EPOCHS_AE} epochs (latent_dim={LATENT_DIM})...")
snapshot_images = None

for epoch in range(1, EPOCHS_AE + 1):
    ae.train()
    total_loss = 0.0
    count = 0
    for images, _ in trainloader:
        images = images.to(device)
        recon, z = ae(images)
        loss = criterion(recon, images)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        count += images.size(0)
    scheduler.step()
    avg_loss = total_loss / count
    ae_losses.append(avg_loss)

    if epoch in snapshot_epochs:
        ae.eval()
        if snapshot_images is None:
            snapshot_images, _ = next(iter(testloader))
            snapshot_images = snapshot_images[:8].to(device)
        with torch.no_grad():
            recon_snap, _ = ae(snapshot_images)
        reconstruction_snapshots[epoch] = recon_snap.cpu()
        print(f"  Epoch {epoch}/{EPOCHS_AE} | Loss: {avg_loss:.6f} [snapshot saved]")
    elif epoch % 10 == 0:
        print(f"  Epoch {epoch}/{EPOCHS_AE} | Loss: {avg_loss:.6f}")

# Plot: AE training loss
plt.figure(figsize=(8, 4))
plt.plot(range(1, EPOCHS_AE + 1), ae_losses, 'b-', linewidth=1.5)
plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
plt.title("Autoencoder Training Loss")
plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/ae_training_loss.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/ae_training_loss.png")

# Plot: Reconstruction quality progression
fig, axes = plt.subplots(len(snapshot_epochs) + 1, 8, figsize=(16, 2.2 * (len(snapshot_epochs) + 1)))
for i in range(8):
    axes[0, i].imshow(unnormalize(snapshot_images[i]).permute(1, 2, 0).numpy())
    axes[0, i].axis('off')
axes[0, 0].set_ylabel("Original", fontsize=9, rotation=0, labelpad=50)
for row, ep in enumerate(snapshot_epochs):
    for i in range(8):
        axes[row + 1, i].imshow(unnormalize(reconstruction_snapshots[ep][i]).permute(1, 2, 0).numpy())
        axes[row + 1, i].axis('off')
    axes[row + 1, 0].set_ylabel(f"Epoch {ep}", fontsize=9, rotation=0, labelpad=50)
plt.suptitle("Reconstruction Quality Over Training", fontsize=13)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/ae_reconstruction_progression.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/ae_reconstruction_progression.png")

# Latent space interpolation
print("Generating latent space interpolation...")
ae.eval()
test_imgs, test_lbls = next(iter(testloader))
test_imgs = test_imgs.to(device)
with torch.no_grad():
    test_z = ae.encoder(test_imgs)

n_interp = 10
fig, axes = plt.subplots(3, n_interp, figsize=(15, 5))
pairs = [(0, 5), (1, 8), (3, 7)]
for row, (idx_a, idx_b) in enumerate(pairs):
    z_a, z_b = test_z[idx_a], test_z[idx_b]
    for col, alpha in enumerate(np.linspace(0, 1, n_interp)):
        z_interp = (1 - alpha) * z_a + alpha * z_b
        with torch.no_grad():
            img_interp = ae.decoder(z_interp.unsqueeze(0))
        axes[row, col].imshow(unnormalize(img_interp[0]).permute(1, 2, 0).numpy())
        axes[row, col].axis('off')
    axes[row, 0].set_ylabel(f"{CLASSES[test_lbls[idx_a]]}\n->\n{CLASSES[test_lbls[idx_b]]}", fontsize=7, rotation=0, labelpad=40)
plt.suptitle("Latent Space Interpolation (Autoencoder)", fontsize=13)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/ae_latent_interpolation.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/ae_latent_interpolation.png")

# Extract AE embeddings
print("Extracting autoencoder embeddings...")
ae.eval()
ae_embeddings, ae_labels = [], []
with torch.no_grad():
    for images, labels in testloader:
        z = ae.encoder(images.to(device))
        ae_embeddings.append(z.cpu().numpy())
        ae_labels.append(labels.numpy())
ae_embeddings = np.concatenate(ae_embeddings)
ae_labels = np.concatenate(ae_labels)

# ===================================================================
# A2: CONTRASTIVE IMAGE EMBEDDINGS
# ===================================================================
print("\n" + "=" * 60)
print("A2: CONTRASTIVE IMAGE EMBEDDINGS")
print("=" * 60)

EMBED_DIM = 64

# --- A2a: Pairwise contrastive ---

class ContrastiveEncoder(nn.Module):
    def __init__(self, embed_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, embed_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, label):
        dist = torch.sqrt(torch.sum((emb1 - emb2) ** 2, dim=1) + 1e-8)
        pos_loss = label * dist ** 2
        neg_loss = (1 - label) * torch.clamp(self.margin - dist, min=0) ** 2
        return (pos_loss + neg_loss).mean()


class ContrastivePairDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.labels = np.array([dataset[i][1] for i in range(len(dataset))])
        self.label_to_indices = {}
        for idx, label in enumerate(self.labels):
            self.label_to_indices.setdefault(label, []).append(idx)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img1, label1 = self.dataset[idx]
        if np.random.random() > 0.5:
            idx2 = np.random.choice(self.label_to_indices[label1])
            pair_label = 1.0
        else:
            neg_label = np.random.choice([l for l in self.label_to_indices if l != label1])
            idx2 = np.random.choice(self.label_to_indices[neg_label])
            pair_label = 0.0
        img2, _ = self.dataset[idx2]
        return img1, img2, torch.tensor(pair_label, dtype=torch.float32)


pair_trainset = ContrastivePairDataset(trainset)
pair_loader = torch.utils.data.DataLoader(pair_trainset, batch_size=128, shuffle=True, num_workers=0)

cont_encoder = ContrastiveEncoder(EMBED_DIM).to(device)
cont_optimizer = optim.Adam(cont_encoder.parameters(), lr=1e-3)
cont_scheduler = optim.lr_scheduler.CosineAnnealingLR(cont_optimizer, T_max=30)
cont_criterion = ContrastiveLoss(margin=1.0)

cont_losses = []
EPOCHS_CONT = 30
print(f"Training pairwise contrastive network for {EPOCHS_CONT} epochs...")

for epoch in range(1, EPOCHS_CONT + 1):
    cont_encoder.train()
    total_loss = 0.0
    count = 0
    for img1, img2, pair_label in pair_loader:
        img1, img2, pair_label = img1.to(device), img2.to(device), pair_label.to(device)
        emb1, emb2 = cont_encoder(img1), cont_encoder(img2)
        loss = cont_criterion(emb1, emb2, pair_label)
        cont_optimizer.zero_grad()
        loss.backward()
        cont_optimizer.step()
        total_loss += loss.item() * img1.size(0)
        count += img1.size(0)
    cont_scheduler.step()
    avg_loss = total_loss / count
    cont_losses.append(avg_loss)
    if epoch % 10 == 0:
        print(f"  Epoch {epoch}/{EPOCHS_CONT} | Loss: {avg_loss:.6f}")

# Extract pairwise contrastive embeddings
cont_encoder.eval()
cont_embeddings, cont_labels = [], []
with torch.no_grad():
    for images, labels in testloader:
        emb = cont_encoder(images.to(device))
        cont_embeddings.append(emb.cpu().numpy())
        cont_labels.append(labels.numpy())
cont_embeddings = np.concatenate(cont_embeddings)
cont_labels = np.concatenate(cont_labels)

# --- A2b: SimCLR-style contrastive (NT-Xent) ---
print("\n" + "-" * 40)
print("A2b: SimCLR-style Contrastive Learning")
print("-" * 40)


class SimCLRAugmentation:
    """Two random augmented views of the same image."""
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])

    def __call__(self, x):
        return self.transform(x), self.transform(x)


class SimCLREncoder(nn.Module):
    """Encoder + projection head for SimCLR."""
    def __init__(self, embed_dim=64, proj_dim=32):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, embed_dim)
        # Projection head (used only during training)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, proj_dim),
        )

    def forward(self, x, return_projection=True):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        h = self.fc(x)  # embedding
        if return_projection:
            z = self.projector(h)
            return h, F.normalize(z, p=2, dim=1)
        return F.normalize(h, p=2, dim=1)


def nt_xent_loss(z1, z2, temperature=0.5):
    """Normalized Temperature-scaled Cross Entropy (NT-Xent) loss from SimCLR."""
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # [2B, D]
    sim = torch.mm(z, z.T) / temperature  # [2B, 2B]

    # Mask out self-similarity
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, -1e9)

    # Positive pairs: (i, i+B) and (i+B, i)
    labels = torch.cat([torch.arange(batch_size, 2 * batch_size),
                        torch.arange(batch_size)]).to(z.device)
    return F.cross_entropy(sim, labels)


simclr_trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                                transform=SimCLRAugmentation())
simclr_loader = torch.utils.data.DataLoader(simclr_trainset, batch_size=256, shuffle=True,
                                             num_workers=0, drop_last=True)

simclr_encoder = SimCLREncoder(EMBED_DIM, proj_dim=32).to(device)
simclr_optimizer = optim.Adam(simclr_encoder.parameters(), lr=3e-4, weight_decay=1e-4)
simclr_scheduler = optim.lr_scheduler.CosineAnnealingLR(simclr_optimizer, T_max=40)

simclr_losses = []
EPOCHS_SIMCLR = 40
print(f"Training SimCLR for {EPOCHS_SIMCLR} epochs...")

for epoch in range(1, EPOCHS_SIMCLR + 1):
    simclr_encoder.train()
    total_loss = 0.0
    count = 0
    for (x1, x2), _ in simclr_loader:
        x1, x2 = x1.to(device), x2.to(device)
        _, z1 = simclr_encoder(x1)
        _, z2 = simclr_encoder(x2)
        loss = nt_xent_loss(z1, z2, temperature=0.5)
        simclr_optimizer.zero_grad()
        loss.backward()
        simclr_optimizer.step()
        total_loss += loss.item() * x1.size(0)
        count += x1.size(0)
    simclr_scheduler.step()
    avg_loss = total_loss / count
    simclr_losses.append(avg_loss)
    if epoch % 10 == 0:
        print(f"  Epoch {epoch}/{EPOCHS_SIMCLR} | Loss: {avg_loss:.6f}")

# Extract SimCLR embeddings (use backbone representation, not projection)
simclr_encoder.eval()
simclr_embeddings, simclr_labels = [], []
with torch.no_grad():
    for images, labels in testloader:
        emb = simclr_encoder(images.to(device), return_projection=False)
        simclr_embeddings.append(emb.cpu().numpy())
        simclr_labels.append(labels.numpy())
simclr_embeddings = np.concatenate(simclr_embeddings)
simclr_labels = np.concatenate(simclr_labels)

# Plot: contrastive training losses
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(range(1, EPOCHS_CONT + 1), cont_losses, 'r-', linewidth=1.5)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Contrastive Loss")
axes[0].set_title("Pairwise Contrastive Loss"); axes[0].grid(True, alpha=0.3)
axes[1].plot(range(1, EPOCHS_SIMCLR + 1), simclr_losses, 'g-', linewidth=1.5)
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("NT-Xent Loss")
axes[1].set_title("SimCLR (NT-Xent) Loss"); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/contrastive_training_losses.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/contrastive_training_losses.png")

# ===================================================================
# COMPREHENSIVE EVALUATION AND VISUALIZATION
# ===================================================================
print("\n" + "=" * 60)
print("EVALUATION AND VISUALIZATION")
print("=" * 60)

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import silhouette_score

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("  UMAP not installed, skipping UMAP visualizations (pip install umap-learn)")

all_methods = {
    "Autoencoder": (ae_embeddings, ae_labels),
    "Contrastive": (cont_embeddings, cont_labels),
    "SimCLR": (simclr_embeddings, simclr_labels),
}

n_sub = 3000
rng = np.random.RandomState(42)
idx = rng.choice(len(ae_embeddings), n_sub, replace=False)
labels_sub = ae_labels[idx]
method_names = list(all_methods.keys())
colors = plt.cm.tab10(np.linspace(0, 1, 10))

# --- t-SNE ---
print("Computing t-SNE...")
tsne_results = {}
for name, (emb, _) in all_methods.items():
    tsne_results[name] = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(emb[idx])

fig, axes = plt.subplots(1, 3, figsize=(21, 6))
for ax, name in zip(axes, method_names):
    for c in range(10):
        mask = labels_sub == c
        ax.scatter(tsne_results[name][mask, 0], tsne_results[name][mask, 1],
                   s=8, alpha=0.6, color=colors[c], label=CLASSES[c])
    ax.set_title(f"{name} (t-SNE)", fontsize=13)
    ax.legend(fontsize=6, markerscale=3); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
plt.suptitle("Embedding Comparison (t-SNE)", fontsize=15, y=1.02)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/tsne_comparison.png", dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {RESULTS_DIR}/tsne_comparison.png")

# --- PCA ---
print("Computing PCA...")
pca_results = {}
for name, (emb, _) in all_methods.items():
    pca = PCA(n_components=2)
    pca_results[name] = pca.fit_transform(emb[idx])

fig, axes = plt.subplots(1, 3, figsize=(21, 6))
for ax, name in zip(axes, method_names):
    for c in range(10):
        mask = labels_sub == c
        ax.scatter(pca_results[name][mask, 0], pca_results[name][mask, 1],
                   s=8, alpha=0.6, color=colors[c], label=CLASSES[c])
    ax.set_title(f"{name} (PCA)", fontsize=13)
    ax.legend(fontsize=6, markerscale=3); ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
plt.suptitle("Embedding Comparison (PCA)", fontsize=15, y=1.02)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/pca_comparison.png", dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {RESULTS_DIR}/pca_comparison.png")

# --- UMAP ---
if HAS_UMAP:
    print("Computing UMAP...")
    umap_results = {}
    for name, (emb, _) in all_methods.items():
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
        umap_results[name] = reducer.fit_transform(emb[idx])

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    for ax, name in zip(axes, method_names):
        for c in range(10):
            mask = labels_sub == c
            ax.scatter(umap_results[name][mask, 0], umap_results[name][mask, 1],
                       s=8, alpha=0.6, color=colors[c], label=CLASSES[c])
        ax.set_title(f"{name} (UMAP)", fontsize=13)
        ax.legend(fontsize=6, markerscale=3); ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    plt.suptitle("Embedding Comparison (UMAP)", fontsize=15, y=1.02)
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/umap_comparison.png", dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {RESULTS_DIR}/umap_comparison.png")

# --- Silhouette scores ---
print("\nClustering Quality Metrics:")
print(f"{'Method':<15s} {'Silhouette':>12s}")
print("-" * 27)
silhouette_scores = {}
for name, (emb, lbl) in all_methods.items():
    sc = silhouette_score(emb[idx], lbl[idx])
    silhouette_scores[name] = sc
    print(f"  {name:<15s} {sc:>12.4f}")

# Bar chart of silhouette scores
plt.figure(figsize=(7, 4))
bar_colors_methods = ['#2196F3', '#FF9800', '#4CAF50']
plt.bar(method_names, [silhouette_scores[n] for n in method_names],
        color=bar_colors_methods, edgecolor='black', linewidth=0.5)
for i, name in enumerate(method_names):
    plt.text(i, silhouette_scores[name] + 0.005, f"{silhouette_scores[name]:.3f}",
             ha='center', fontsize=10, fontweight='bold')
plt.ylabel("Silhouette Score"); plt.title("Embedding Clustering Quality (Silhouette Score)")
plt.ylim(0, max(silhouette_scores.values()) * 1.2)
plt.grid(True, alpha=0.3, axis='y'); plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/silhouette_scores.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/silhouette_scores.png")

# --- Intra-class vs Inter-class distance ---
print("\nIntra-class vs Inter-class Distance Analysis:")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, (emb, lbl)) in zip(axes, all_methods.items()):
    intra_dists, inter_dists = [], []
    for c in range(10):
        mask = lbl == c
        class_emb = emb[mask]
        # Sample pairs for efficiency
        n_sample = min(200, len(class_emb))
        idxs = rng.choice(len(class_emb), n_sample, replace=False)
        pairs = rng.choice(n_sample, (500, 2), replace=True)
        for i, j in pairs:
            if i != j:
                intra_dists.append(np.linalg.norm(class_emb[idxs[i]] - class_emb[idxs[j]]))
        # Inter-class
        other_mask = lbl != c
        other_emb = emb[other_mask]
        other_idxs = rng.choice(len(other_emb), n_sample, replace=False)
        for i in range(min(100, n_sample)):
            for j in range(min(5, n_sample)):
                inter_dists.append(np.linalg.norm(class_emb[idxs[i]] - other_emb[other_idxs[j]]))

    ax.hist(intra_dists, bins=50, alpha=0.6, color='green', label='Intra-class', density=True)
    ax.hist(inter_dists, bins=50, alpha=0.6, color='red', label='Inter-class', density=True)
    ax.set_title(f"{name}", fontsize=12)
    ax.set_xlabel("Euclidean Distance"); ax.legend()
    ratio = np.mean(inter_dists) / (np.mean(intra_dists) + 1e-8)
    ax.text(0.95, 0.95, f"Inter/Intra={ratio:.2f}", transform=ax.transAxes,
            ha='right', va='top', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle("Intra-class vs Inter-class Distance Distributions", fontsize=14, y=1.02)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/distance_distributions.png", dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {RESULTS_DIR}/distance_distributions.png")

# --- k-NN accuracy ---
print("\nk-NN Classification Accuracy (k=5):")
knn_results = {}
for name, (emb, lbl) in all_methods.items():
    knn = KNeighborsClassifier(n_neighbors=5)
    scores = cross_val_score(knn, emb, lbl, cv=5, scoring='accuracy')
    knn_results[name] = (scores.mean() * 100, scores.std() * 100)
    print(f"  {name:<15s}: {scores.mean()*100:.2f}% (+/- {scores.std()*100:.2f}%)")

# --- Linear probe accuracy ---
print("\nLinear Probe Accuracy (Logistic Regression):")
linear_results = {}
for name, (emb, lbl) in all_methods.items():
    lr_clf = LogisticRegression(max_iter=1000, random_state=42)
    scores = cross_val_score(lr_clf, emb, lbl, cv=5, scoring='accuracy')
    linear_results[name] = (scores.mean() * 100, scores.std() * 100)
    print(f"  {name:<15s}: {scores.mean()*100:.2f}% (+/- {scores.std()*100:.2f}%)")

# Comparison bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
x = np.arange(len(method_names))
width = 0.6
for ax, results_dict, title in zip(axes,
                                     [knn_results, linear_results],
                                     ["k-NN (k=5) Accuracy", "Linear Probe Accuracy"]):
    means = [results_dict[n][0] for n in method_names]
    stds = [results_dict[n][1] for n in method_names]
    bars = ax.bar(x, means, width, yerr=stds, color=bar_colors_methods, capsize=5,
                  edgecolor='black', linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(method_names)
    ax.set_ylabel("Accuracy (%)"); ax.set_title(title)
    ax.set_ylim(0, 100)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f"{m:.1f}%", ha='center', fontsize=9, fontweight='bold')
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/accuracy_comparison.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/accuracy_comparison.png")

# --- Nearest neighbor retrieval visualization ---
print("Generating nearest neighbor retrieval visualization...")
fig, axes = plt.subplots(3, 7, figsize=(14, 7))
query_indices = [0, 50, 200]
for row, (name, (emb, lbl)) in enumerate(all_methods.items()):
    q_idx = query_indices[row]
    q_emb = emb[q_idx]
    dists = np.linalg.norm(emb - q_emb, axis=1)
    nearest = np.argsort(dists)[1:7]  # skip self

    # Get images
    q_img = testset[q_idx][0]
    axes[row, 0].imshow(unnormalize(q_img).permute(1, 2, 0).numpy())
    axes[row, 0].set_title(f"Query\n({CLASSES[lbl[q_idx]]})", fontsize=8, fontweight='bold')
    axes[row, 0].set_ylabel(name, fontsize=10, fontweight='bold')
    axes[row, 0].axis('off')
    for col, n_idx in enumerate(nearest):
        n_img = testset[n_idx][0]
        axes[row, col + 1].imshow(unnormalize(n_img).permute(1, 2, 0).numpy())
        color = 'green' if lbl[n_idx] == lbl[q_idx] else 'red'
        axes[row, col + 1].set_title(f"{CLASSES[lbl[n_idx]]}\nd={dists[n_idx]:.2f}", fontsize=7, color=color)
        axes[row, col + 1].axis('off')

plt.suptitle("Nearest Neighbor Retrieval (green=same class, red=different)", fontsize=13, y=1.02)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/nearest_neighbor_retrieval.png", dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {RESULTS_DIR}/nearest_neighbor_retrieval.png")

# --- Embedding dimension ablation (AE only, quick) ---
print("\nEmbedding Dimension Ablation Study (Autoencoder)...")
dim_results = {}
for dim in [16, 32, 64, 128, 256]:
    ae_ablation = Autoencoder(dim).to(device)
    opt_abl = optim.Adam(ae_ablation.parameters(), lr=1e-3)
    sched_abl = optim.lr_scheduler.CosineAnnealingLR(opt_abl, T_max=15)
    for epoch in range(15):
        ae_ablation.train()
        for images, _ in trainloader:
            images = images.to(device)
            recon, z = ae_ablation(images)
            loss = criterion(recon, images)
            opt_abl.zero_grad(); loss.backward(); opt_abl.step()
        sched_abl.step()

    # Evaluate: reconstruction loss + k-NN
    ae_ablation.eval()
    emb_abl, lbl_abl, total_loss_abl, count_abl = [], [], 0.0, 0
    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            recon, z = ae_ablation(images)
            total_loss_abl += criterion(recon, images).item() * images.size(0)
            count_abl += images.size(0)
            emb_abl.append(z.cpu().numpy())
            lbl_abl.append(labels.numpy())
    emb_abl = np.concatenate(emb_abl)
    lbl_abl = np.concatenate(lbl_abl)
    recon_loss = total_loss_abl / count_abl

    knn = KNeighborsClassifier(n_neighbors=5)
    knn_score = cross_val_score(knn, emb_abl, lbl_abl, cv=3, scoring='accuracy').mean() * 100
    sil = silhouette_score(emb_abl[idx[:1000]], lbl_abl[idx[:1000]])
    dim_results[dim] = {"recon_loss": recon_loss, "knn_acc": knn_score, "silhouette": sil}
    print(f"  dim={dim:>3d}: recon_loss={recon_loss:.5f}, k-NN={knn_score:.2f}%, silhouette={sil:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 4))
dims = list(dim_results.keys())
axes[0].plot(dims, [dim_results[d]["recon_loss"] for d in dims], 'bo-', linewidth=1.5)
axes[0].set_xlabel("Latent Dimension"); axes[0].set_ylabel("MSE"); axes[0].set_title("Reconstruction Loss")
axes[0].grid(True, alpha=0.3)
axes[1].plot(dims, [dim_results[d]["knn_acc"] for d in dims], 'go-', linewidth=1.5)
axes[1].set_xlabel("Latent Dimension"); axes[1].set_ylabel("k-NN Accuracy (%)"); axes[1].set_title("k-NN Accuracy")
axes[1].grid(True, alpha=0.3)
axes[2].plot(dims, [dim_results[d]["silhouette"] for d in dims], 'ro-', linewidth=1.5)
axes[2].set_xlabel("Latent Dimension"); axes[2].set_ylabel("Silhouette Score"); axes[2].set_title("Silhouette Score")
axes[2].grid(True, alpha=0.3)
plt.suptitle("Effect of Embedding Dimension (Autoencoder, 15 epochs)", fontsize=13, y=1.02)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/dimension_ablation.png", dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {RESULTS_DIR}/dimension_ablation.png")

# Save all embeddings for Part B
np.savez(f"{RESULTS_DIR}/embeddings.npz",
         ae_embeddings=ae_embeddings, ae_labels=ae_labels,
         cont_embeddings=cont_embeddings, cont_labels=cont_labels,
         simclr_embeddings=simclr_embeddings, simclr_labels=simclr_labels)

# --- Summary table ---
print("\n" + "=" * 80)
print("COMPREHENSIVE SUMMARY")
print("=" * 80)
print(f"{'Method':<15s} {'Dim':>5s} {'k-NN':>8s} {'LinProbe':>10s} {'Silhouette':>12s}")
print("-" * 50)
for name in method_names:
    emb = all_methods[name][0]
    print(f"{name:<15s} {emb.shape[1]:>5d} {knn_results[name][0]:>7.2f}% "
          f"{linear_results[name][0]:>9.2f}% {silhouette_scores[name]:>12.4f}")
print("=" * 50)

print(f"\nDone! All Part A results saved to '{RESULTS_DIR}/'")
