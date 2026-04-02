"""
Part B: Grad-CAM (Model-Specific Explanation)
- Uses pytorch-grad-cam library to visualize class-specific activation regions.
- Compares Grad-CAM across multiple layers (early, middle, late).
- Compares Grad-CAM vs Grad-CAM++ vs Score-CAM variants.
- Shows class-discriminative maps (predicted vs true class for misclassified).
- Generates heatmaps for correct and incorrect predictions with overlays.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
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
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * STD + MEAN
    return np.clip(img, 0, 1).astype(np.float32)


def find_images(model, testset, num_correct=5, num_incorrect=5):
    correct_images = []
    incorrect_images = []
    correct_classes_seen = set()
    incorrect_classes_seen = set()

    for i in range(len(testset)):
        img, label = testset[i]
        with torch.no_grad():
            out = model(img.unsqueeze(0).to(DEVICE))
            pred = out.argmax(1).item()
            prob = torch.softmax(out, dim=1)[0, pred].item()
        if pred == label and len(correct_images) < num_correct and label not in correct_classes_seen:
            correct_images.append((img, label, pred, prob))
            correct_classes_seen.add(label)
        elif pred != label and len(incorrect_images) < num_incorrect and label not in incorrect_classes_seen:
            incorrect_images.append((img, label, pred, prob))
            incorrect_classes_seen.add(label)
        if len(correct_images) >= num_correct and len(incorrect_images) >= num_incorrect:
            break

    # Fill if needed
    if len(correct_images) < num_correct or len(incorrect_images) < num_incorrect:
        for i in range(len(testset)):
            img, label = testset[i]
            with torch.no_grad():
                out = model(img.unsqueeze(0).to(DEVICE))
                pred = out.argmax(1).item()
                prob = torch.softmax(out, dim=1)[0, pred].item()
            if pred == label and len(correct_images) < num_correct:
                correct_images.append((img, label, pred, prob))
            elif pred != label and len(incorrect_images) < num_incorrect:
                incorrect_images.append((img, label, pred, prob))
            if len(correct_images) >= num_correct and len(incorrect_images) >= num_incorrect:
                break
    return correct_images, incorrect_images


def plot_gradcam_results(model, images, title_prefix, filename):
    """Standard Grad-CAM visualizations with overlay."""
    target_layers = [model.features[-2]]  # last conv before final pool
    cam = GradCAM(model=model, target_layers=target_layers)

    n = len(images)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i, (img, true_label, pred_label, prob) in enumerate(images):
        input_tensor = img.unsqueeze(0).to(DEVICE)
        rgb_img = denormalize(img)

        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]
        cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        axes[i, 0].imshow(rgb_img)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]} ({prob:.2f})",
                             fontsize=9)
        axes[i, 0].axis("off")

        im = axes[i, 1].imshow(grayscale_cam, cmap="jet")
        axes[i, 1].set_title("Grad-CAM Heatmap", fontsize=9)
        axes[i, 1].axis("off")
        plt.colorbar(im, ax=axes[i, 1], fraction=0.046)

        axes[i, 2].imshow(cam_image)
        axes[i, 2].set_title("Overlay", fontsize=9)
        axes[i, 2].axis("off")

    fig.suptitle(f"{title_prefix} - Grad-CAM (Last Conv Layer)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def plot_layer_comparison(model, images, filename):
    """Compare Grad-CAM activations across early, middle, and late layers."""
    # features[0]=conv1, features[3]=conv2, features[7]=conv3, features[10]=conv4, features[14]=conv5
    layer_info = [
        ("Conv1 (early)", [model.features[0]]),
        ("Conv3 (middle)", [model.features[7]]),
        ("Conv5 (late)", [model.features[14]]),
    ]

    n = min(3, len(images))
    fig, axes = plt.subplots(n, len(layer_info) + 1, figsize=(14, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        img, true_label, pred_label, prob = images[i]
        input_tensor = img.unsqueeze(0).to(DEVICE)
        rgb_img = denormalize(img)

        axes[i, 0].imshow(rgb_img)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]}", fontsize=9)
        axes[i, 0].axis("off")

        for j, (name, target_layers) in enumerate(layer_info):
            cam = GradCAM(model=model, target_layers=target_layers)
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]
            cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            axes[i, j+1].imshow(cam_image)
            axes[i, j+1].set_title(name, fontsize=9)
            axes[i, j+1].axis("off")

    fig.suptitle("Grad-CAM: Layer Comparison (Early vs Middle vs Late)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def plot_variant_comparison(model, images, filename):
    """Compare Grad-CAM vs Grad-CAM++ vs Score-CAM."""
    target_layers = [model.features[-2]]
    n = min(3, len(images))

    variants = [
        ("Grad-CAM", GradCAM),
        ("Grad-CAM++", GradCAMPlusPlus),
        ("Score-CAM", ScoreCAM),
    ]

    fig, axes = plt.subplots(n, len(variants) + 1, figsize=(14, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        img, true_label, pred_label, prob = images[i]
        input_tensor = img.unsqueeze(0).to(DEVICE)
        rgb_img = denormalize(img)

        axes[i, 0].imshow(rgb_img)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]}", fontsize=9)
        axes[i, 0].axis("off")

        for j, (name, CamClass) in enumerate(variants):
            cam = CamClass(model=model, target_layers=target_layers)
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]
            cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            axes[i, j+1].imshow(cam_image)
            axes[i, j+1].set_title(name, fontsize=9)
            axes[i, j+1].axis("off")

    fig.suptitle("Grad-CAM Variant Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def plot_class_discriminative(model, incorrect_images, filename):
    """For misclassified images: compare Grad-CAM for predicted vs true class."""
    target_layers = [model.features[-2]]
    cam = GradCAM(model=model, target_layers=target_layers)

    n = min(4, len(incorrect_images))
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        img, true_label, pred_label, prob = incorrect_images[i]
        input_tensor = img.unsqueeze(0).to(DEVICE)
        rgb_img = denormalize(img)

        # Grad-CAM for PREDICTED class
        cam_pred = cam(input_tensor=input_tensor,
                       targets=[ClassifierOutputTarget(pred_label)])[0]
        cam_pred_img = show_cam_on_image(rgb_img, cam_pred, use_rgb=True)

        # Grad-CAM for TRUE class
        cam_true = cam(input_tensor=input_tensor,
                       targets=[ClassifierOutputTarget(true_label)])[0]
        cam_true_img = show_cam_on_image(rgb_img, cam_true, use_rgb=True)

        axes[i, 0].imshow(rgb_img)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]} ({prob:.2f})",
                             fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(cam_pred_img)
        axes[i, 1].set_title(f"Grad-CAM for Pred\n({CIFAR10_CLASSES[pred_label]})",
                             fontsize=9)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(cam_true_img)
        axes[i, 2].set_title(f"Grad-CAM for True\n({CIFAR10_CLASSES[true_label]})",
                             fontsize=9)
        axes[i, 2].axis("off")

    fig.suptitle("Class-Discriminative Grad-CAM: Predicted vs True Class (Misclassified)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def main():
    print("=" * 60)
    print("Part B: Grad-CAM (Model-Specific Explanation)")
    print("=" * 60)

    model = load_model()

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    testset = datasets.CIFAR10(root="./data", train=False, download=True,
                               transform=transform_test)

    print("Finding correctly and incorrectly classified images...")
    correct, incorrect = find_images(model, testset, num_correct=5, num_incorrect=5)
    print(f"Found {len(correct)} correct, {len(incorrect)} incorrect")

    print("\n--- Grad-CAM for correctly classified images ---")
    plot_gradcam_results(model, correct, "Correctly Classified",
                        "part_b_gradcam_correct.png")

    print("\n--- Grad-CAM for incorrectly classified images ---")
    plot_gradcam_results(model, incorrect, "Incorrectly Classified",
                        "part_b_gradcam_incorrect.png")

    print("\n--- Layer comparison (early vs middle vs late) ---")
    plot_layer_comparison(model, correct, "part_b_layer_comparison.png")

    print("\n--- Variant comparison (Grad-CAM vs Grad-CAM++ vs Score-CAM) ---")
    plot_variant_comparison(model, correct, "part_b_variant_comparison.png")

    print("\n--- Class-discriminative maps for misclassified images ---")
    plot_class_discriminative(model, incorrect, "part_b_class_discriminative.png")

    print("\nPart B complete!")


if __name__ == "__main__":
    main()
