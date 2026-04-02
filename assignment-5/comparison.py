"""
Cross-Method Comparison: Occlusion vs Grad-CAM vs LIME vs SHAP
Side-by-side visualization of all four XAI methods on the same images.
This gives strong report material for comparing methods.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap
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


def batch_predict_lime(images):
    model = batch_predict_lime.model
    batch = torch.from_numpy(np.array(images, dtype=np.float32)).permute(0, 3, 1, 2)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    batch = (batch - mean) / std
    batch = batch.to(DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(batch), dim=1)
    return probs.cpu().numpy()


def predict_fn_shap(images):
    model = predict_fn_shap.model
    batch = torch.from_numpy(np.array(images, dtype=np.float32)).permute(0, 3, 1, 2)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    batch = (batch - mean) / std
    batch = batch.to(DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(batch), dim=1)
    return probs.cpu().numpy()


def occlusion_sensitivity(model, image_tensor, target_class, patch_size=4, stride=1):
    _, H, W = image_tensor.shape
    heatmap = np.zeros((H, W))
    count = np.zeros((H, W))
    fill_value = torch.tensor([-m / s for m, s in zip(MEAN, STD)]).view(3, 1, 1)

    with torch.no_grad():
        baseline_out = model(image_tensor.unsqueeze(0).to(DEVICE))
        baseline_prob = F.softmax(baseline_out, dim=1)[0, target_class].item()

    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            occluded = image_tensor.clone()
            occluded[:, y:y+patch_size, x:x+patch_size] = fill_value
            with torch.no_grad():
                out = model(occluded.unsqueeze(0).to(DEVICE))
                prob = F.softmax(out, dim=1)[0, target_class].item()
            drop = baseline_prob - prob
            heatmap[y:y+patch_size, x:x+patch_size] += drop
            count[y:y+patch_size, x:x+patch_size] += 1

    count[count == 0] = 1
    heatmap /= count
    return heatmap


def main():
    print("=" * 60)
    print("Cross-Method Comparison")
    print("=" * 60)

    model = load_model()
    batch_predict_lime.model = model
    predict_fn_shap.model = model

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    testset = datasets.CIFAR10(root="./data", train=False, download=True,
                               transform=transform_test)
    testset_raw = datasets.CIFAR10(root="./data", train=False, download=True,
                                   transform=None)

    # Find 4 diverse correctly classified images
    images = []
    seen = set()
    for i in range(len(testset)):
        img, label = testset[i]
        with torch.no_grad():
            out = model(img.unsqueeze(0).to(DEVICE))
            pred = out.argmax(1).item()
            prob = F.softmax(out, dim=1)[0, pred].item()
        if pred == label and label not in seen:
            img_pil, _ = testset_raw[i]
            img_np = np.array(img_pil).astype(np.float32) / 255.0
            images.append((img, img_np, label, pred, prob))
            seen.add(label)
        if len(images) >= 4:
            break

    n = len(images)
    # Columns: Original | Occlusion | Grad-CAM | LIME | SHAP
    fig, axes = plt.subplots(n, 5, figsize=(20, 4 * n))

    cam = GradCAM(model=model, target_layers=[model.features[-2]])

    for i, (img_tensor, img_np, true_label, pred_label, prob) in enumerate(images):
        rgb_img = denormalize(img_tensor)
        print(f"Processing image {i+1}/{n}: {CIFAR10_CLASSES[true_label]}...")

        # 1. Original
        axes[i, 0].imshow(rgb_img)
        axes[i, 0].set_title(f"True: {CIFAR10_CLASSES[true_label]}\n"
                             f"Pred: {CIFAR10_CLASSES[pred_label]} ({prob:.2f})",
                             fontsize=9)
        axes[i, 0].axis("off")

        # 2. Occlusion
        occ_heatmap = occlusion_sensitivity(model, img_tensor, pred_label)
        axes[i, 1].imshow(rgb_img)
        axes[i, 1].imshow(occ_heatmap, cmap="jet", alpha=0.5, interpolation="bilinear")
        axes[i, 1].set_title("Occlusion\n(model-specific, from scratch)", fontsize=8)
        axes[i, 1].axis("off")

        # 3. Grad-CAM
        input_t = img_tensor.unsqueeze(0).to(DEVICE)
        grayscale_cam = cam(input_tensor=input_t, targets=None)[0]
        cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        axes[i, 2].imshow(cam_image)
        axes[i, 2].set_title("Grad-CAM\n(model-specific, library)", fontsize=8)
        axes[i, 2].axis("off")

        # 4. LIME
        explainer_lime = lime_image.LimeImageExplainer()
        explanation = explainer_lime.explain_instance(
            img_np, batch_predict_lime,
            top_labels=1, hide_color=0, num_samples=500
        )
        temp, mask = explanation.get_image_and_mask(
            pred_label, positive_only=True, num_features=5, hide_rest=False
        )
        axes[i, 3].imshow(mark_boundaries(temp, mask))
        axes[i, 3].set_title("LIME\n(model-agnostic, local)", fontsize=8)
        axes[i, 3].axis("off")

        # 5. SHAP
        masker = shap.maskers.Image("inpaint_telea", img_np.shape)
        explainer_shap = shap.Explainer(predict_fn_shap, masker, output_names=CIFAR10_CLASSES)
        shap_values = explainer_shap(img_np[np.newaxis], max_evals=300, batch_size=50)
        sv = shap_values.values[0, :, :, :, pred_label].sum(axis=-1)
        sv_norm = (sv - sv.min()) / (sv.max() - sv.min() + 1e-8)
        axes[i, 4].imshow(rgb_img)
        axes[i, 4].imshow(sv_norm, cmap="jet", alpha=0.4)
        axes[i, 4].set_title("SHAP\n(model-agnostic, global)", fontsize=8)
        axes[i, 4].axis("off")

    fig.suptitle("Cross-Method Comparison: Occlusion vs Grad-CAM vs LIME vs SHAP",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "comparison_all_methods.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved comparison_all_methods.png")

    # Print method comparison table
    print("\n" + "=" * 70)
    print("Method Comparison Summary:")
    print("=" * 70)
    print(f"{'Method':<15} | {'Type':<20} | {'Granularity':<12} | {'Speed':<8}")
    print("-" * 70)
    print(f"{'Occlusion':<15} | {'Model-specific':<20} | {'Pixel-level':<12} | {'Slow':<8}")
    print(f"{'Grad-CAM':<15} | {'Model-specific':<20} | {'Region-level':<12} | {'Fast':<8}")
    print(f"{'LIME':<15} | {'Model-agnostic':<20} | {'Superpixel':<12} | {'Medium':<8}")
    print(f"{'SHAP':<15} | {'Model-agnostic':<20} | {'Pixel-level':<12} | {'Slow':<8}")
    print("=" * 70)

    print("\nComparison complete!")


if __name__ == "__main__":
    main()
