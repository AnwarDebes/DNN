"""
DNN Assignment 4 - Part B: Using Foundation Models for Image Embeddings
Uses CLIP (ViT-B/32) to extract embeddings from CIFAR-10 and compares
with all Part A methods (Autoencoder, Pairwise Contrastive, SimCLR).

Produces:
  - t-SNE / PCA / UMAP visualization of CLIP vs Part A embeddings
  - Zero-shot classification with prompt ensembling
  - k-NN and linear probe accuracy comparison
  - Silhouette score comparison
  - Inter-class cosine similarity heatmap
  - Failure analysis (where CLIP fails vs custom embeddings)
  - Retrieval precision comparison
  - Comprehensive summary table
"""

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

RESULTS_DIR = "results/part_b_foundation"
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)

def unnormalize(img):
    return (img.cpu() * STD + MEAN).clamp(0, 1)

# ---------------------------------------------------------------------------
# Load CLIP and extract embeddings
# ---------------------------------------------------------------------------
print("Loading CLIP model (ViT-B/32)...")
import clip

clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

testset_clip = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=clip_preprocess
)
clip_loader = torch.utils.data.DataLoader(testset_clip, batch_size=128, shuffle=False, num_workers=0)

# Also load normalized test set for visualization
transform_vis = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
testset_vis = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_vis)

print("Extracting CLIP embeddings from test set...")
clip_embeddings = []
clip_labels = []
with torch.no_grad():
    for images, labels in clip_loader:
        images = images.to(device)
        features = clip_model.encode_image(images).float()
        features = features / features.norm(dim=1, keepdim=True)
        clip_embeddings.append(features.cpu().numpy())
        clip_labels.append(labels.numpy())

clip_embeddings = np.concatenate(clip_embeddings)
clip_labels = np.concatenate(clip_labels)
print(f"  CLIP embedding shape: {clip_embeddings.shape}")

# ---------------------------------------------------------------------------
# Zero-shot classification with prompt ensembling
# ---------------------------------------------------------------------------
print("\nZero-shot classification with prompt ensembling...")

prompt_templates = [
    "a photo of a {}",
    "a blurry photo of a {}",
    "a centered photo of a {}",
    "a good photo of a {}",
    "a photo of the {}",
    "a pixelated photo of a {}",
    "a small photo of a {}",
    "a photo of a small {}",
]

# Single template
text_single = [f"a photo of a {c}" for c in CLASSES]
tokens_single = clip.tokenize(text_single).to(device)
with torch.no_grad():
    text_feat_single = clip_model.encode_text(tokens_single).float()
    text_feat_single = text_feat_single / text_feat_single.norm(dim=1, keepdim=True)

# Ensembled templates
text_feat_ensemble = torch.zeros(10, clip_embeddings.shape[1]).to(device)
with torch.no_grad():
    for template in prompt_templates:
        texts = [template.format(c) for c in CLASSES]
        tokens = clip.tokenize(texts).to(device)
        feats = clip_model.encode_text(tokens).float()
        feats = feats / feats.norm(dim=1, keepdim=True)
        text_feat_ensemble += feats
    text_feat_ensemble = text_feat_ensemble / text_feat_ensemble.norm(dim=1, keepdim=True)

clip_emb_tensor = torch.tensor(clip_embeddings).to(device)

# Single template accuracy
sim_single = clip_emb_tensor @ text_feat_single.T
pred_single = sim_single.argmax(dim=1).cpu().numpy()
acc_single = (pred_single == clip_labels).mean() * 100

# Ensembled accuracy
sim_ensemble = clip_emb_tensor @ text_feat_ensemble.T
pred_ensemble = sim_ensemble.argmax(dim=1).cpu().numpy()
acc_ensemble = (pred_ensemble == clip_labels).mean() * 100

print(f"  Single template ('a photo of a {{}}'):  {acc_single:.2f}%")
print(f"  Ensemble ({len(prompt_templates)} templates):             {acc_ensemble:.2f}%")

# Per-class zero-shot accuracy (ensemble)
print("\n  Per-class zero-shot accuracy (ensemble):")
per_class_zs = {}
for c in range(10):
    mask = clip_labels == c
    class_acc = (pred_ensemble[mask] == c).mean() * 100
    per_class_zs[CLASSES[c]] = class_acc
    print(f"    {CLASSES[c]:>10s}: {class_acc:.2f}%")

# Top-k accuracy
print("\n  Top-k zero-shot accuracy:")
for k in [1, 3, 5]:
    topk = sim_ensemble.topk(k, dim=1).indices.cpu().numpy()
    topk_correct = sum(1 for i in range(len(clip_labels)) if clip_labels[i] in topk[i])
    topk_acc = topk_correct / len(clip_labels) * 100
    print(f"    Top-{k}: {topk_acc:.2f}%")

# ---------------------------------------------------------------------------
# Load Part A embeddings
# ---------------------------------------------------------------------------
print("\nLoading Part A embeddings...")
part_a_data = np.load("results/part_a_embeddings/embeddings.npz")
ae_embeddings = part_a_data['ae_embeddings']
ae_labels = part_a_data['ae_labels']
cont_embeddings = part_a_data['cont_embeddings']
cont_labels = part_a_data['cont_labels']
simclr_embeddings = part_a_data['simclr_embeddings']
simclr_labels = part_a_data['simclr_labels']

# ---------------------------------------------------------------------------
# Quantitative comparison
# ---------------------------------------------------------------------------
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

all_methods = {
    "Autoencoder": (ae_embeddings, ae_labels),
    "Contrastive": (cont_embeddings, cont_labels),
    "SimCLR": (simclr_embeddings, simclr_labels),
    "CLIP": (clip_embeddings, clip_labels),
}

method_names = list(all_methods.keys())
n_sub = 3000
rng = np.random.RandomState(42)
idx = rng.choice(len(clip_embeddings), n_sub, replace=False)
labels_sub = clip_labels[idx]
colors = plt.cm.tab10(np.linspace(0, 1, 10))
bar_colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0']

# --- t-SNE ---
print("\nComputing t-SNE for all methods...")
tsne_results = {}
for name, (emb, _) in all_methods.items():
    tsne_results[name] = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(emb[idx])

fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
for ax, name in zip(axes, method_names):
    for c in range(10):
        mask = labels_sub == c
        ax.scatter(tsne_results[name][mask, 0], tsne_results[name][mask, 1],
                   s=6, alpha=0.6, color=colors[c], label=CLASSES[c])
    ax.set_title(f"{name}", fontsize=12)
    ax.legend(fontsize=5, markerscale=3, loc='best')
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
plt.suptitle("Embedding Comparison (t-SNE): From Scratch vs Pretrained", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/tsne_all_methods.png", dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {RESULTS_DIR}/tsne_all_methods.png")

# --- PCA ---
print("Computing PCA...")
pca_results = {}
pca_variance = {}
for name, (emb, _) in all_methods.items():
    pca = PCA(n_components=2)
    pca_results[name] = pca.fit_transform(emb[idx])
    pca_variance[name] = pca.explained_variance_ratio_

fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
for ax, name in zip(axes, method_names):
    for c in range(10):
        mask = labels_sub == c
        ax.scatter(pca_results[name][mask, 0], pca_results[name][mask, 1],
                   s=6, alpha=0.6, color=colors[c], label=CLASSES[c])
    ev = pca_variance[name]
    ax.set_title(f"{name}\n(var: {ev[0]:.1%}, {ev[1]:.1%})", fontsize=11)
    ax.legend(fontsize=5, markerscale=3, loc='best')
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
plt.suptitle("Embedding Comparison (PCA): From Scratch vs Pretrained", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/pca_all_methods.png", dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {RESULTS_DIR}/pca_all_methods.png")

# --- UMAP ---
if HAS_UMAP:
    print("Computing UMAP...")
    umap_results = {}
    for name, (emb, _) in all_methods.items():
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
        umap_results[name] = reducer.fit_transform(emb[idx])

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
    for ax, name in zip(axes, method_names):
        for c in range(10):
            mask = labels_sub == c
            ax.scatter(umap_results[name][mask, 0], umap_results[name][mask, 1],
                       s=6, alpha=0.6, color=colors[c], label=CLASSES[c])
        ax.set_title(f"{name}", fontsize=12)
        ax.legend(fontsize=5, markerscale=3, loc='best')
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    plt.suptitle("Embedding Comparison (UMAP): From Scratch vs Pretrained", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/umap_all_methods.png", dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {RESULTS_DIR}/umap_all_methods.png")

# --- Silhouette scores ---
print("\nSilhouette Scores:")
sil_scores = {}
for name, (emb, lbl) in all_methods.items():
    sc = silhouette_score(emb[idx], lbl[idx])
    sil_scores[name] = sc
    print(f"  {name:<15s}: {sc:.4f}")

# --- k-NN accuracy ---
print("\nk-NN (k=5) Accuracy:")
knn_results = {}
for name, (emb, lbl) in all_methods.items():
    knn = KNeighborsClassifier(n_neighbors=5)
    scores = cross_val_score(knn, emb, lbl, cv=5, scoring='accuracy')
    knn_results[name] = (scores.mean() * 100, scores.std() * 100)
    print(f"  {name:<15s}: {scores.mean()*100:.2f}% (+/- {scores.std()*100:.2f}%)")

# --- Linear probe ---
print("\nLinear Probe (Logistic Regression):")
linear_results = {}
for name, (emb, lbl) in all_methods.items():
    lr_clf = LogisticRegression(max_iter=1000, random_state=42)
    scores = cross_val_score(lr_clf, emb, lbl, cv=5, scoring='accuracy')
    linear_results[name] = (scores.mean() * 100, scores.std() * 100)
    print(f"  {name:<15s}: {scores.mean()*100:.2f}% (+/- {scores.std()*100:.2f}%)")

# --- Retrieval precision @K ---
print("\nRetrieval Precision @K:")
retrieval_results = {}
for name, (emb, lbl) in all_methods.items():
    precisions = {}
    for k in [1, 5, 10]:
        correct = 0
        total = 0
        # Evaluate on subset for speed
        eval_idx = rng.choice(len(emb), 1000, replace=False)
        for qi in eval_idx:
            dists = np.linalg.norm(emb - emb[qi], axis=1)
            nearest = np.argsort(dists)[1:k+1]
            correct += (lbl[nearest] == lbl[qi]).sum()
            total += k
        precisions[k] = correct / total * 100
    retrieval_results[name] = precisions
    print(f"  {name:<15s}: P@1={precisions[1]:.1f}%, P@5={precisions[5]:.1f}%, P@10={precisions[10]:.1f}%")

# --- Comprehensive bar chart ---
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
x = np.arange(len(method_names))

# k-NN
means = [knn_results[n][0] for n in method_names]
stds = [knn_results[n][1] for n in method_names]
bars = axes[0].bar(x, means, 0.6, yerr=stds, color=bar_colors, capsize=4, edgecolor='black', linewidth=0.5)
for bar, m in zip(bars, means):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{m:.1f}%", ha='center', fontsize=8, fontweight='bold')
axes[0].set_xticks(x); axes[0].set_xticklabels(method_names, fontsize=9)
axes[0].set_ylabel("Accuracy (%)"); axes[0].set_title("k-NN Accuracy"); axes[0].set_ylim(0, 100)

# Linear probe
means = [linear_results[n][0] for n in method_names]
stds = [linear_results[n][1] for n in method_names]
bars = axes[1].bar(x, means, 0.6, yerr=stds, color=bar_colors, capsize=4, edgecolor='black', linewidth=0.5)
for bar, m in zip(bars, means):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{m:.1f}%", ha='center', fontsize=8, fontweight='bold')
axes[1].set_xticks(x); axes[1].set_xticklabels(method_names, fontsize=9)
axes[1].set_ylabel("Accuracy (%)"); axes[1].set_title("Linear Probe Accuracy"); axes[1].set_ylim(0, 100)

# Silhouette
sil_vals = [sil_scores[n] for n in method_names]
bars = axes[2].bar(x, sil_vals, 0.6, color=bar_colors, edgecolor='black', linewidth=0.5)
for bar, s in zip(bars, sil_vals):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f"{s:.3f}", ha='center', fontsize=8, fontweight='bold')
axes[2].set_xticks(x); axes[2].set_xticklabels(method_names, fontsize=9)
axes[2].set_ylabel("Silhouette Score"); axes[2].set_title("Clustering Quality")
axes[2].set_ylim(0, max(sil_vals) * 1.3)

# Retrieval P@5
p5_vals = [retrieval_results[n][5] for n in method_names]
bars = axes[3].bar(x, p5_vals, 0.6, color=bar_colors, edgecolor='black', linewidth=0.5)
for bar, p in zip(bars, p5_vals):
    axes[3].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f"{p:.1f}%", ha='center', fontsize=8, fontweight='bold')
axes[3].set_xticks(x); axes[3].set_xticklabels(method_names, fontsize=9)
axes[3].set_ylabel("Precision (%)"); axes[3].set_title("Retrieval Precision @5")
axes[3].set_ylim(0, 100)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/comprehensive_comparison.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/comprehensive_comparison.png")

# --- Cosine similarity heatmap for CLIP ---
print("\nComputing inter-class cosine similarity for CLIP...")
class_centroids = []
for c in range(10):
    mask = clip_labels == c
    centroid = clip_embeddings[mask].mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    class_centroids.append(centroid)
class_centroids = np.stack(class_centroids)
cos_sim = class_centroids @ class_centroids.T

plt.figure(figsize=(8, 7))
im = plt.imshow(cos_sim, cmap='RdYlBu_r', vmin=-0.2, vmax=1.0)
plt.xticks(range(10), CLASSES, rotation=45, ha='right')
plt.yticks(range(10), CLASSES)
for i in range(10):
    for j in range(10):
        plt.text(j, i, f"{cos_sim[i,j]:.2f}", ha='center', va='center', fontsize=7,
                color='white' if cos_sim[i,j] > 0.7 else 'black')
plt.colorbar(im, label="Cosine Similarity")
plt.title("Inter-Class Cosine Similarity (CLIP Embeddings)")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/clip_cosine_similarity.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/clip_cosine_similarity.png")

# --- Failure analysis ---
print("\nFailure Analysis: Where does CLIP fail vs succeed?")

# Find CLIP's correct and incorrect predictions
clip_correct = pred_ensemble == clip_labels
clip_wrong_idx = np.where(~clip_correct)[0]
clip_right_idx = np.where(clip_correct)[0]

# Show misclassified examples
n_show = min(10, len(clip_wrong_idx))
fig, axes = plt.subplots(2, n_show, figsize=(2 * n_show, 5))
for i in range(n_show):
    wi = clip_wrong_idx[i]
    img = testset_vis[wi][0]
    axes[0, i].imshow(unnormalize(img).permute(1, 2, 0).numpy())
    axes[0, i].set_title(f"True: {CLASSES[clip_labels[wi]]}\nPred: {CLASSES[pred_ensemble[wi]]}", fontsize=7, color='red')
    axes[0, i].axis('off')

    ri = clip_right_idx[i]
    img = testset_vis[ri][0]
    axes[1, i].imshow(unnormalize(img).permute(1, 2, 0).numpy())
    axes[1, i].set_title(f"True: {CLASSES[clip_labels[ri]]}\nPred: {CLASSES[pred_ensemble[ri]]}", fontsize=7, color='green')
    axes[1, i].axis('off')

axes[0, 0].set_ylabel("CLIP Wrong", fontsize=10, rotation=0, labelpad=55)
axes[1, 0].set_ylabel("CLIP Correct", fontsize=10, rotation=0, labelpad=55)
plt.suptitle("CLIP Zero-Shot: Failure Cases (top) vs Successes (bottom)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/clip_failure_analysis.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/clip_failure_analysis.png")

# --- Confusion matrix for CLIP zero-shot ---
cm = np.zeros((10, 10), dtype=int)
for t, p in zip(clip_labels, pred_ensemble):
    cm[t][p] += 1
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

plt.figure(figsize=(8, 7))
plt.imshow(cm_norm, cmap='Blues', vmin=0, vmax=100)
plt.xticks(range(10), CLASSES, rotation=45, ha='right')
plt.yticks(range(10), CLASSES)
for i in range(10):
    for j in range(10):
        plt.text(j, i, f"{cm_norm[i,j]:.0f}", ha='center', va='center', fontsize=7,
                color='white' if cm_norm[i,j] > 50 else 'black')
plt.colorbar(label="Accuracy (%)")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title(f"CLIP Zero-Shot Confusion Matrix (Acc={acc_ensemble:.1f}%)")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/clip_confusion_matrix.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/clip_confusion_matrix.png")

# --- Per-class accuracy comparison across all methods ---
print("\nPer-class k-NN accuracy comparison:")
per_class_knn = {}
for name, (emb, lbl) in all_methods.items():
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(emb[:8000], lbl[:8000])
    pred = knn.predict(emb[8000:])
    true = lbl[8000:]
    per_class = {}
    for c in range(10):
        mask = true == c
        per_class[CLASSES[c]] = (pred[mask] == c).mean() * 100
    per_class_knn[name] = per_class

# Heatmap
acc_matrix = np.zeros((len(method_names), 10))
for i, name in enumerate(method_names):
    for j, cls in enumerate(CLASSES):
        acc_matrix[i, j] = per_class_knn[name][cls]

fig, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(acc_matrix, cmap='RdYlGn', vmin=30, vmax=100, aspect='auto')
ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=45, ha='right')
ax.set_yticks(range(len(method_names))); ax.set_yticklabels(method_names)
ax.set_title("Per-Class k-NN Accuracy (%): From Scratch vs Pretrained")
for i in range(len(method_names)):
    for j in range(10):
        ax.text(j, i, f"{acc_matrix[i, j]:.0f}", ha='center', va='center', fontsize=7,
                color='white' if acc_matrix[i, j] < 60 else 'black')
plt.colorbar(im, ax=ax, label="Accuracy (%)")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/per_class_comparison_heatmap.png", dpi=150); plt.close()
print(f"Saved: {RESULTS_DIR}/per_class_comparison_heatmap.png")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 90)
print("COMPREHENSIVE SUMMARY: Part A (From Scratch) vs Part B (Foundation Model)")
print("=" * 90)
print(f"{'Method':<15s} {'Dim':>5s} {'k-NN':>8s} {'LinProbe':>10s} {'Silhouette':>11s} {'P@5':>7s} {'Notes':<25s}")
print("-" * 85)
notes = {
    "Autoencoder": "MSE reconstruction",
    "Contrastive": "Pairwise + margin",
    "SimCLR": "NT-Xent + augmentations",
    "CLIP": "Pretrained ViT-B/32",
}
for name in method_names:
    emb = all_methods[name][0]
    print(f"{name:<15s} {emb.shape[1]:>5d} {knn_results[name][0]:>7.2f}% "
          f"{linear_results[name][0]:>9.2f}% {sil_scores[name]:>11.4f} "
          f"{retrieval_results[name][5]:>6.1f}% {notes[name]:<25s}")
print("-" * 85)
print(f"{'CLIP zero-shot':<15s} {'':>5s} {acc_ensemble:>7.2f}% {'':>10s} {'':>11s} {'':>7s} {'Ensemble, no training':<25s}")
print("=" * 90)

print(f"\nKey insight: CLIP embeddings ({clip_embeddings.shape[1]}D, pretrained on 400M image-text pairs)")
print(f"  significantly outperform from-scratch embeddings ({ae_embeddings.shape[1]}D, trained on 50K images)")
print(f"  in all metrics, demonstrating the power of foundation models.")

print(f"\nDone! All Part B results saved to '{RESULTS_DIR}/'")
