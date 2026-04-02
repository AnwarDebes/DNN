"""
Part D: Shapley (Model-Agnostic Global Explanation)
1. SHAP on Titanic tabular dataset:
   - Global feature importance (bar + beeswarm)
   - Dependence plots for top features
   - Force plot for individual predictions
   - Interaction values summary
2. SHAP on CIFAR-10 images:
   - Pixel-wise explanations using Partition explainer
   - Positive/negative SHAP maps
   - Summary across multiple images
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from train_model import SimpleCNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
MEAN = np.array([0.4914, 0.4822, 0.4465])
STD = np.array([0.2470, 0.2435, 0.2616])


# ====================== Part D1: Titanic (Tabular SHAP) ======================

def titanic_shap():
    print("\n--- D1: SHAP on Titanic Dataset ---")

    try:
        url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
        df = pd.read_csv(url)
    except Exception:
        print("Could not download Titanic dataset. Creating synthetic version...")
        np.random.seed(42)
        n = 891
        df = pd.DataFrame({
            'Survived': np.random.randint(0, 2, n),
            'Pclass': np.random.choice([1, 2, 3], n),
            'Sex': np.random.choice(['male', 'female'], n),
            'Age': np.random.uniform(1, 80, n),
            'SibSp': np.random.randint(0, 6, n),
            'Parch': np.random.randint(0, 4, n),
            'Fare': np.random.uniform(5, 500, n),
            'Embarked': np.random.choice(['S', 'C', 'Q'], n),
        })

    # Preprocess
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    df = df[['Survived'] + features].dropna()
    le_sex = LabelEncoder()
    le_emb = LabelEncoder()
    df['Sex'] = le_sex.fit_transform(df['Sex'])
    df['Embarked'] = le_emb.fit_transform(df['Embarked'])

    X = df[features]
    y = df['Survived'].values
    feature_names = features

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                         random_state=42)

    clf = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    print(f"Titanic GBM Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["Died", "Survived"]))

    # SHAP TreeExplainer
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test)

    # 1. Bar plot (global importance)
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names,
                      plot_type="bar", show=False)
    plt.title("SHAP Global Feature Importance (Titanic)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_shap_titanic_bar.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved part_d_shap_titanic_bar.png")

    # 2. Beeswarm plot
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.title("SHAP Beeswarm Plot (Titanic)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_shap_titanic_beeswarm.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved part_d_shap_titanic_beeswarm.png")

    # 3. Dependence plots for top-3 features
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top3_idx = np.argsort(mean_abs_shap)[-3:][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for j, feat_idx in enumerate(top3_idx):
        plt.sca(axes[j])
        shap.dependence_plot(feat_idx, shap_values, X_test,
                             feature_names=feature_names, show=False, ax=axes[j])
    fig.suptitle("SHAP Dependence Plots (Top-3 Features)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_shap_titanic_dependence.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved part_d_shap_titanic_dependence.png")

    # 4. Waterfall plots for individual predictions (survived vs died)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    # Find one survived and one died prediction
    survived_idx = np.where(y_pred == 1)[0][0]
    died_idx = np.where(y_pred == 0)[0][0]

    for ax_idx, (sample_idx, label_text) in enumerate([(survived_idx, "Survived"),
                                                        (died_idx, "Died")]):
        plt.sca(axes[ax_idx])
        sv = shap_values[sample_idx]
        base = float(np.atleast_1d(explainer.expected_value)[0])
        feature_vals = X_test.iloc[sample_idx].values

        # Manual waterfall-style bar chart
        sorted_idx = np.argsort(np.abs(sv))[::-1]
        colors = ['#ff0051' if v > 0 else '#008bfb' for v in sv[sorted_idx]]
        axes[ax_idx].barh(range(len(sv)), sv[sorted_idx], color=colors)
        axes[ax_idx].set_yticks(range(len(sv)))
        labels = [f"{feature_names[j]}={feature_vals[j]:.1f}" for j in sorted_idx]
        axes[ax_idx].set_yticklabels(labels, fontsize=8)
        axes[ax_idx].invert_yaxis()
        axes[ax_idx].set_xlabel("SHAP value")
        pred_val = base + sv.sum()
        axes[ax_idx].set_title(f"Prediction: {label_text}\n"
                               f"Base: {base:.3f}, Output: {pred_val:.3f}",
                               fontsize=10)
        axes[ax_idx].axvline(x=0, color='gray', linewidth=0.5)

    fig.suptitle("SHAP Individual Explanations (Titanic)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_shap_titanic_individual.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved part_d_shap_titanic_individual.png")

    # Print summary statistics
    print("\nSHAP Feature Importance Ranking (mean |SHAP|):")
    for idx in np.argsort(mean_abs_shap)[::-1]:
        print(f"  {feature_names[idx]:>12s}: {mean_abs_shap[idx]:.4f}")


# ====================== Part D2: CIFAR-10 Image SHAP ======================

def cifar10_shap():
    print("\n--- D2: SHAP on CIFAR-10 Images (Pixel-wise) ---")

    model = SimpleCNN().to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, "cifar10_cnn.pth"),
                                     map_location=DEVICE))
    model.eval()

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    testset = datasets.CIFAR10(root="./data", train=False, download=True,
                               transform=transform_test)

    def predict_fn(images):
        """images: numpy (N, H, W, C) in [0, 1]"""
        batch = torch.from_numpy(np.array(images, dtype=np.float32)).permute(0, 3, 1, 2)
        mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
        batch = (batch - mean) / std
        batch = batch.to(DEVICE)
        with torch.no_grad():
            out = model(batch)
            probs = F.softmax(out, dim=1)
        return probs.cpu().numpy()

    # Select 10 diverse test images
    selected = []
    seen_classes = set()
    for idx in range(len(testset)):
        img, label = testset[idx]
        if label not in seen_classes:
            seen_classes.add(label)
            img_np = img.cpu().numpy().transpose(1, 2, 0)
            img_np = img_np * STD + MEAN
            img_np = np.clip(img_np, 0, 1)
            selected.append((img_np, label))
        if len(selected) >= 10:
            break

    test_images = np.array([s[0] for s in selected[:8]])
    test_labels = [s[1] for s in selected[:8]]

    print("Computing SHAP values for 8 images (this may take a few minutes)...")
    masker = shap.maskers.Image("inpaint_telea", test_images[0].shape)
    explainer = shap.Explainer(predict_fn, masker, output_names=CIFAR10_CLASSES)
    shap_values = explainer(test_images, max_evals=500, batch_size=50)

    # Plot 1: Individual SHAP explanations (positive + negative)
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    for i in range(min(8, len(test_images))):
        row = (i // 2) * 1
        col_base = (i % 2) * 2

        pred_probs = predict_fn(test_images[i:i+1])
        pred_class = pred_probs.argmax()
        true_class = test_labels[i]

        # Original
        axes[row, col_base].imshow(test_images[i])
        axes[row, col_base].set_title(
            f"True: {CIFAR10_CLASSES[true_class]}\n"
            f"Pred: {CIFAR10_CLASSES[pred_class]} ({pred_probs[0, pred_class]:.2f})",
            fontsize=8)
        axes[row, col_base].axis("off")

        # SHAP heatmap for predicted class
        sv = shap_values.values[i, :, :, :, pred_class]
        sv_sum = sv.sum(axis=-1)

        vmax = max(abs(sv_sum.min()), abs(sv_sum.max()))
        im = axes[row, col_base + 1].imshow(sv_sum, cmap="RdBu_r",
                                              vmin=-vmax, vmax=vmax)
        axes[row, col_base + 1].set_title(f"SHAP ({CIFAR10_CLASSES[pred_class]})", fontsize=8)
        axes[row, col_base + 1].axis("off")

    plt.suptitle("SHAP Pixel-wise Explanations (CIFAR-10)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_shap_cifar10.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved part_d_shap_cifar10.png")

    # Plot 2: SHAP overlay on original images
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i in range(min(8, len(test_images))):
        row = i // 4
        col = i % 4

        pred_probs = predict_fn(test_images[i:i+1])
        pred_class = pred_probs.argmax()

        sv = shap_values.values[i, :, :, :, pred_class]
        sv_sum = sv.sum(axis=-1)

        # Normalize to [0, 1] for overlay
        sv_norm = (sv_sum - sv_sum.min()) / (sv_sum.max() - sv_sum.min() + 1e-8)

        axes[row, col].imshow(test_images[i])
        axes[row, col].imshow(sv_norm, cmap="jet", alpha=0.4)
        axes[row, col].set_title(
            f"True: {CIFAR10_CLASSES[test_labels[i]]}\n"
            f"Pred: {CIFAR10_CLASSES[pred_class]}",
            fontsize=8)
        axes[row, col].axis("off")

    plt.suptitle("SHAP Overlay on Original Images", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_shap_cifar10_overlay.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved part_d_shap_cifar10_overlay.png")

    # Plot 3: Global pixel importance (average absolute SHAP across images)
    # Average over all images and all classes predicted
    all_shap_abs = []
    for i in range(len(test_images)):
        pred_probs = predict_fn(test_images[i:i+1])
        pred_class = pred_probs.argmax()
        sv = shap_values.values[i, :, :, :, pred_class]
        all_shap_abs.append(np.abs(sv).sum(axis=-1))

    global_importance = np.mean(all_shap_abs, axis=0)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(global_importance, cmap="hot")
    ax.set_title("Mean Absolute SHAP Value\n(Averaged Across Images)", fontsize=11)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part_d_shap_cifar10_global.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved part_d_shap_cifar10_global.png")

    # Print summary
    print(f"\nGlobal pixel importance stats:")
    print(f"  Mean: {global_importance.mean():.6f}")
    print(f"  Max:  {global_importance.max():.6f}")
    print(f"  Center vs edge ratio: "
          f"{global_importance[8:24, 8:24].mean() / global_importance.mean():.2f}x")


def main():
    print("=" * 60)
    print("Part D: Shapley (Model-Agnostic Global Explanation)")
    print("=" * 60)

    titanic_shap()
    cifar10_shap()

    print("\nPart D complete!")


if __name__ == "__main__":
    main()
