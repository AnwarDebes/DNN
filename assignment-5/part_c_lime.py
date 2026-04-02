"""
Part C: LIME (Model-Agnostic Local Explanation)
- Uses LIME library to explain individual image predictions via superpixels.
- Visualizes positive/negative contributing superpixels.
- Includes stability analysis: run LIME multiple times and measure consistency.
- Includes top-class comparison: show explanations for top-2 predicted classes.
- Quantitative: reports number of superpixels, top feature weights.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries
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


def batch_predict(images):
    """Prediction function for LIME. Input: numpy array (N, H, W, 3) in [0,1]."""
    model = batch_predict.model
    batch = torch.from_numpy(np.array(images, dtype=np.float32)).permute(0, 3, 1, 2)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    batch = (batch - mean) / std
    batch = batch.to(DEVICE)
    with torch.no_grad():
        outputs = model(batch)
        probs = F.softmax(outputs, dim=1)
    return probs.cpu().numpy()


def find_images(model, testset_raw, num_correct=5, num_incorrect=5):
    """Find images using raw (unnormalized) test set, preferring diverse classes."""
    transform_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    correct_images = []
    incorrect_images = []
    correct_classes_seen = set()
    incorrect_classes_seen = set()

    for i in range(len(testset_raw)):
        img_pil, label = testset_raw[i]
        img_np = np.array(img_pil).astype(np.float32) / 255.0
        img_tensor = transform_norm(img_pil)

        with torch.no_grad():
            out = model(img_tensor.unsqueeze(0).to(DEVICE))
            probs = torch.softmax(out, dim=1)
            pred = out.argmax(1).item()
            prob = probs[0, pred].item()
            # Get top-2
            top2_probs, top2_idx = probs[0].topk(2)

        if pred == label and len(correct_images) < num_correct and label not in correct_classes_seen:
            correct_images.append((img_np, label, pred, prob,
                                   top2_idx[1].item(), top2_probs[1].item()))
            correct_classes_seen.add(label)
        elif pred != label and len(incorrect_images) < num_incorrect and label not in incorrect_classes_seen:
            incorrect_images.append((img_np, label, pred, prob,
                                     top2_idx[1].item(), top2_probs[1].item()))
            incorrect_classes_seen.add(label)

        if len(correct_images) >= num_correct and len(incorrect_images) >= num_incorrect:
            break

    # Fill remaining
    if len(correct_images) < num_correct or len(incorrect_images) < num_incorrect:
        for i in range(len(testset_raw)):
            img_pil, label = testset_raw[i]
            img_np = np.array(img_pil).astype(np.float32) / 255.0
            img_tensor = transform_norm(img_pil)
            with torch.no_grad():
                out = model(img_tensor.unsqueeze(0).to(DEVICE))
                probs = torch.softmax(out, dim=1)
                pred = out.argmax(1).item()
                prob = probs[0, pred].item()
                top2_probs, top2_idx = probs[0].topk(2)
            if pred == label and len(correct_images) < num_correct:
                correct_images.append((img_np, label, pred, prob,
                                       top2_idx[1].item(), top2_probs[1].item()))
            elif pred != label and len(incorrect_images) < num_incorrect:
                incorrect_images.append((img_np, label, pred, prob,
                                         top2_idx[1].item(), top2_probs[1].item()))
            if len(correct_images) >= num_correct and len(incorrect_images) >= num_incorrect:
                break

    return correct_images, incorrect_images


def plot_lime_results(images, title_prefix, filename):
    """LIME explanations with positive/negative superpixels and heatmap."""
    explainer = lime_image.LimeImageExplainer()
    n = len(images)
    fig, axes = plt.subplots(n, 4, figsize=(16, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i, (img_np, true_label, pred_label, prob, second_class, second_prob) in enumerate(images):
        print(f"  Explaining image {i+1}/{n} (True: {CIFAR10_CLASSES[true_label]}, "
              f"Pred: {CIFAR10_CLASSES[pred_label]})...")
        explanation = explainer.explain_instance(
            img_np, batch_predict,
            top_labels=3, hide_color=0, num_samples=1000
        )

        # Positive-only superpixels
        temp_pos, mask_pos = explanation.get_image_and_mask(
            pred_label, positive_only=True, num_features=5, hide_rest=False
        )
        # Positive and negative
        temp_both, mask_both = explanation.get_image_and_mask(
            pred_label, positive_only=False, num_features=10, hide_rest=False
        )
        # Heatmap from weights
        heatmap = np.zeros(img_np.shape[:2])
        local_exp = explanation.local_exp[pred_label]
        segments = explanation.segments
        for seg_id, weight in local_exp:
            heatmap[segments == seg_id] = weight

        # Print quantitative info
        n_segments = len(np.unique(segments))
        top_weights = sorted(local_exp, key=lambda x: abs(x[1]), reverse=True)[:5]
        print(f"    Segments: {n_segments}, Top weights: "
              + ", ".join([f"{w:.3f}" for _, w in top_weights]))

        # Original
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]} ({prob:.2f})",
                             fontsize=9)
        axes[i, 0].axis("off")

        # Positive superpixels
        axes[i, 1].imshow(mark_boundaries(temp_pos, mask_pos))
        axes[i, 1].set_title("Positive Superpixels\n(support prediction)", fontsize=8)
        axes[i, 1].axis("off")

        # Positive + Negative
        axes[i, 2].imshow(mark_boundaries(temp_both, mask_both))
        axes[i, 2].set_title("Pos + Neg Superpixels\n(green=pos, red=neg)", fontsize=8)
        axes[i, 2].axis("off")

        # Weight heatmap
        vmax = max(abs(heatmap.min()), abs(heatmap.max()))
        im = axes[i, 3].imshow(heatmap, cmap="RdBu_r", interpolation="nearest",
                               vmin=-vmax, vmax=vmax)
        axes[i, 3].set_title(f"LIME Weight Heatmap\n({n_segments} superpixels)", fontsize=8)
        axes[i, 3].axis("off")
        plt.colorbar(im, ax=axes[i, 3], fraction=0.046)

    fig.suptitle(f"{title_prefix} - LIME Explanations (1000 samples)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def plot_lime_stability(images, filename):
    """Run LIME 3 times on same images to assess explanation stability."""
    n = min(3, len(images))
    n_runs = 3

    fig, axes = plt.subplots(n, n_runs + 1, figsize=(14, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    print("  Running stability analysis (3 runs per image)...")
    for i in range(n):
        img_np, true_label, pred_label, prob, _, _ = images[i]

        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]}", fontsize=9)
        axes[i, 0].axis("off")

        heatmaps = []
        for r in range(n_runs):
            explainer = lime_image.LimeImageExplainer()
            explanation = explainer.explain_instance(
                img_np, batch_predict,
                top_labels=1, hide_color=0, num_samples=500
            )
            heatmap = np.zeros(img_np.shape[:2])
            local_exp = explanation.local_exp[pred_label]
            segments = explanation.segments
            for seg_id, weight in local_exp:
                heatmap[segments == seg_id] = weight
            heatmaps.append(heatmap)

            temp, mask = explanation.get_image_and_mask(
                pred_label, positive_only=True, num_features=5, hide_rest=False
            )
            axes[i, r+1].imshow(mark_boundaries(temp, mask))
            axes[i, r+1].set_title(f"Run {r+1}", fontsize=9)
            axes[i, r+1].axis("off")

        # Compute pairwise correlation between runs
        corrs = []
        for a in range(n_runs):
            for b in range(a+1, n_runs):
                ha, hb = heatmaps[a].flatten(), heatmaps[b].flatten()
                if np.std(ha) < 1e-10 or np.std(hb) < 1e-10:
                    corrs.append(1.0 if np.allclose(ha, hb) else 0.0)
                else:
                    corrs.append(np.corrcoef(ha, hb)[0, 1])
        avg_corr = np.mean(corrs)
        print(f"    Image {i+1} avg pairwise correlation: {avg_corr:.3f}")

    fig.suptitle("LIME Stability Analysis (3 independent runs per image)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def plot_lime_top2_classes(images, filename):
    """Show LIME explanations for top-1 and top-2 predicted classes side-by-side."""
    n = min(3, len(images))
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    print("  Generating top-2 class comparison...")
    for i in range(n):
        img_np, true_label, pred_label, prob, second_class, second_prob = images[i]
        explainer = lime_image.LimeImageExplainer()
        explanation = explainer.explain_instance(
            img_np, batch_predict,
            top_labels=3, hide_color=0, num_samples=1000
        )

        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"#1: {CIFAR10_CLASSES[pred_label]} ({prob:.2f})\n"
                             f"#2: {CIFAR10_CLASSES[second_class]} ({second_prob:.2f})",
                             fontsize=8)
        axes[i, 0].axis("off")

        # Top-1 class
        temp1, mask1 = explanation.get_image_and_mask(
            pred_label, positive_only=True, num_features=5, hide_rest=False
        )
        axes[i, 1].imshow(mark_boundaries(temp1, mask1))
        axes[i, 1].set_title(f"LIME for #{1}: {CIFAR10_CLASSES[pred_label]}", fontsize=9)
        axes[i, 1].axis("off")

        # Top-2 class
        if second_class in explanation.local_exp:
            temp2, mask2 = explanation.get_image_and_mask(
                second_class, positive_only=True, num_features=5, hide_rest=False
            )
            axes[i, 2].imshow(mark_boundaries(temp2, mask2))
        else:
            axes[i, 2].imshow(img_np)
        axes[i, 2].set_title(f"LIME for #{2}: {CIFAR10_CLASSES[second_class]}", fontsize=9)
        axes[i, 2].axis("off")

    fig.suptitle("LIME: Top-1 vs Top-2 Predicted Class Explanations",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def main():
    print("=" * 60)
    print("Part C: LIME (Model-Agnostic Local Explanation)")
    print("=" * 60)

    model = load_model()
    batch_predict.model = model

    testset_raw = datasets.CIFAR10(root="./data", train=False, download=True,
                                   transform=None)

    print("Finding correctly and incorrectly classified images...")
    correct, incorrect = find_images(model, testset_raw, num_correct=5, num_incorrect=5)
    print(f"Found {len(correct)} correct, {len(incorrect)} incorrect")

    print("\n--- LIME for correctly classified images ---")
    plot_lime_results(correct, "Correctly Classified", "part_c_lime_correct.png")

    print("\n--- LIME for incorrectly classified images ---")
    plot_lime_results(incorrect, "Incorrectly Classified", "part_c_lime_incorrect.png")

    print("\n--- LIME stability analysis ---")
    plot_lime_stability(correct, "part_c_lime_stability.png")

    print("\n--- LIME top-1 vs top-2 class comparison ---")
    plot_lime_top2_classes(correct, "part_c_lime_top2_classes.png")

    print("\nPart C complete!")


if __name__ == "__main__":
    main()
