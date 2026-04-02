"""
Part A: Occlusion Sensitivity (From Scratch)
- Slides a square patch over input images and measures prediction confidence changes.
- Compares multiple patch sizes (2x2, 4x4, 8x8) to study granularity effects.
- Compares occlusion strategies: black, mean-value, and random noise.
- Quantitative analysis: average confidence drop, max sensitivity region.
- Produces heatmaps for correctly and incorrectly classified images.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train_model import SimpleCNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
MEAN = np.array([0.4914, 0.4822, 0.4465])
STD = np.array([0.2470, 0.2435, 0.2616])


def load_model():
    model = SimpleCNN().to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, "cifar10_cnn.pth"),
                                     map_location=DEVICE))
    model.eval()
    return model


def denormalize(img_tensor):
    """Convert normalized tensor back to displayable image."""
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * STD + MEAN
    return np.clip(img, 0, 1)


def occlusion_sensitivity(model, image_tensor, target_class, patch_size=4, stride=1,
                           occlusion_type="black"):
    """
    Compute occlusion sensitivity map from scratch.
    occlusion_type: "black" (zeros), "mean" (channel means), "noise" (random noise)
    Returns: heatmap (H, W), baseline_prob
    """
    _, H, W = image_tensor.shape
    heatmap = np.zeros((H, W))
    count = np.zeros((H, W))

    with torch.no_grad():
        baseline_out = model(image_tensor.unsqueeze(0).to(DEVICE))
        baseline_prob = F.softmax(baseline_out, dim=1)[0, target_class].item()

    # Precompute occlusion fill values (in normalized space)
    if occlusion_type == "black":
        fill_value = torch.tensor([-m / s for m, s in zip(MEAN, STD)]).view(3, 1, 1)
    elif occlusion_type == "mean":
        fill_value = torch.zeros(3, 1, 1)  # mean in normalized space is 0
    else:
        fill_value = None  # will generate random per-position

    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            occluded = image_tensor.clone()
            if occlusion_type == "noise":
                noise = torch.randn(3, patch_size, patch_size)
                occluded[:, y:y+patch_size, x:x+patch_size] = noise
            else:
                occluded[:, y:y+patch_size, x:x+patch_size] = fill_value

            with torch.no_grad():
                out = model(occluded.unsqueeze(0).to(DEVICE))
                prob = F.softmax(out, dim=1)[0, target_class].item()

            drop = baseline_prob - prob
            heatmap[y:y+patch_size, x:x+patch_size] += drop
            count[y:y+patch_size, x:x+patch_size] += 1

    count[count == 0] = 1
    heatmap /= count
    return heatmap, baseline_prob


def find_images(model, testset, num_correct=5, num_incorrect=5):
    """Find correctly and incorrectly classified images from diverse classes."""
    correct_images = []
    incorrect_images = []
    correct_classes_seen = set()
    incorrect_classes_seen = set()

    for i in range(len(testset)):
        img, label = testset[i]
        with torch.no_grad():
            out = model(img.unsqueeze(0).to(DEVICE))
            probs = F.softmax(out, dim=1)
            pred = out.argmax(1).item()
            conf = probs[0, pred].item()

        # Prefer diverse classes
        if pred == label and len(correct_images) < num_correct and label not in correct_classes_seen:
            correct_images.append((img, label, pred, conf, i))
            correct_classes_seen.add(label)
        elif pred != label and len(incorrect_images) < num_incorrect and label not in incorrect_classes_seen:
            incorrect_images.append((img, label, pred, conf, i))
            incorrect_classes_seen.add(label)

        if len(correct_images) >= num_correct and len(incorrect_images) >= num_incorrect:
            break

    # Fill remaining if needed (relax diversity constraint)
    if len(correct_images) < num_correct or len(incorrect_images) < num_incorrect:
        for i in range(len(testset)):
            img, label = testset[i]
            with torch.no_grad():
                out = model(img.unsqueeze(0).to(DEVICE))
                probs = F.softmax(out, dim=1)
                pred = out.argmax(1).item()
                conf = probs[0, pred].item()
            if pred == label and len(correct_images) < num_correct:
                correct_images.append((img, label, pred, conf, i))
            elif pred != label and len(incorrect_images) < num_incorrect:
                incorrect_images.append((img, label, pred, conf, i))
            if len(correct_images) >= num_correct and len(incorrect_images) >= num_incorrect:
                break

    return correct_images, incorrect_images


def plot_occlusion_results(model, images, title_prefix, filename):
    """Generate and plot occlusion heatmaps with overlay for a set of images."""
    n = len(images)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    stats = []
    for i, (img, true_label, pred_label, conf, idx) in enumerate(images):
        heatmap, base_prob = occlusion_sensitivity(model, img, pred_label,
                                                    patch_size=4, stride=1,
                                                    occlusion_type="black")
        original = denormalize(img)

        # Quantitative stats
        avg_drop = np.mean(heatmap)
        max_drop = np.max(heatmap)
        max_pos = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        stats.append({
            "true": CIFAR10_CLASSES[true_label],
            "pred": CIFAR10_CLASSES[pred_label],
            "confidence": base_prob,
            "avg_sensitivity": avg_drop,
            "max_sensitivity": max_drop,
            "max_pos": max_pos
        })

        # Original image
        axes[i, 0].imshow(original)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]} ({base_prob:.2f})",
                             fontsize=9)
        axes[i, 0].axis("off")

        # Heatmap
        im = axes[i, 1].imshow(heatmap, cmap="jet", interpolation="bilinear")
        axes[i, 1].set_title(f"Occlusion Heatmap\navg={avg_drop:.3f}, max={max_drop:.3f}",
                             fontsize=8)
        axes[i, 1].axis("off")
        plt.colorbar(im, ax=axes[i, 1], fraction=0.046)

        # Overlay
        axes[i, 2].imshow(original)
        axes[i, 2].imshow(heatmap, cmap="jet", alpha=0.5, interpolation="bilinear")
        axes[i, 2].set_title("Overlay", fontsize=9)
        axes[i, 2].axis("off")

    fig.suptitle(f"{title_prefix} - Occlusion Sensitivity (patch=4x4, black)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")

    # Print quantitative summary
    print(f"\n  Quantitative Summary ({title_prefix}):")
    print(f"  {'True':>12s} | {'Pred':>12s} | {'Conf':>5s} | {'Avg Sens':>8s} | {'Max Sens':>8s}")
    print(f"  {'-'*60}")
    for s in stats:
        print(f"  {s['true']:>12s} | {s['pred']:>12s} | {s['confidence']:.3f} | "
              f"{s['avg_sensitivity']:.4f}  | {s['max_sensitivity']:.4f}")


def plot_patch_size_comparison(model, images, filename):
    """Compare occlusion heatmaps across different patch sizes for the same images."""
    patch_sizes = [2, 4, 8]
    n = min(3, len(images))  # use first 3 images
    fig, axes = plt.subplots(n, len(patch_sizes) + 1, figsize=(14, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        img, true_label, pred_label, conf, idx = images[i]
        original = denormalize(img)

        axes[i, 0].imshow(original)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]}",
                             fontsize=9)
        axes[i, 0].axis("off")

        for j, ps in enumerate(patch_sizes):
            heatmap, _ = occlusion_sensitivity(model, img, pred_label,
                                               patch_size=ps, stride=1,
                                               occlusion_type="black")
            axes[i, j+1].imshow(original)
            axes[i, j+1].imshow(heatmap, cmap="jet", alpha=0.5, interpolation="bilinear")
            axes[i, j+1].set_title(f"Patch {ps}x{ps}\nmax={np.max(heatmap):.3f}",
                                   fontsize=9)
            axes[i, j+1].axis("off")

    fig.suptitle("Occlusion Sensitivity: Patch Size Comparison",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def plot_occlusion_strategy_comparison(model, images, filename):
    """Compare black vs mean vs noise occlusion strategies."""
    strategies = ["black", "mean", "noise"]
    n = min(3, len(images))
    fig, axes = plt.subplots(n, len(strategies) + 1, figsize=(14, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        img, true_label, pred_label, conf, idx = images[i]
        original = denormalize(img)

        axes[i, 0].imshow(original)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]}",
                             fontsize=9)
        axes[i, 0].axis("off")

        for j, strategy in enumerate(strategies):
            heatmap, _ = occlusion_sensitivity(model, img, pred_label,
                                               patch_size=4, stride=1,
                                               occlusion_type=strategy)
            axes[i, j+1].imshow(original)
            axes[i, j+1].imshow(heatmap, cmap="jet", alpha=0.5, interpolation="bilinear")
            axes[i, j+1].set_title(f"{strategy.capitalize()} occlusion\n"
                                   f"max={np.max(heatmap):.3f}", fontsize=9)
            axes[i, j+1].axis("off")

    fig.suptitle("Occlusion Sensitivity: Strategy Comparison (patch=4x4)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def main():
    print("=" * 60)
    print("Part A: Occlusion Sensitivity (From Scratch)")
    print("=" * 60)

    model = load_model()

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    testset = datasets.CIFAR10(root="./data", train=False, download=True,
                               transform=transform_test)

    print("Finding correctly and incorrectly classified images (diverse classes)...")
    correct, incorrect = find_images(model, testset, num_correct=5, num_incorrect=5)
    print(f"Found {len(correct)} correct, {len(incorrect)} incorrect images")

    print("\n--- Occlusion heatmaps for correctly classified images ---")
    plot_occlusion_results(model, correct, "Correctly Classified",
                          "part_a_occlusion_correct.png")

    print("\n--- Occlusion heatmaps for incorrectly classified images ---")
    plot_occlusion_results(model, incorrect, "Incorrectly Classified",
                          "part_a_occlusion_incorrect.png")

    print("\n--- Patch size comparison (2x2, 4x4, 8x8) ---")
    plot_patch_size_comparison(model, correct, "part_a_patch_size_comparison.png")

    print("\n--- Occlusion strategy comparison (black vs mean vs noise) ---")
    plot_occlusion_strategy_comparison(model, correct, "part_a_strategy_comparison.png")

    print("\nPart A complete!")


if __name__ == "__main__":
    main()
