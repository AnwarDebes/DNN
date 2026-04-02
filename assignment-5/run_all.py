"""
Run all parts of Assignment 5: Explainable AI
This script runs training + all four parts + comparison sequentially.
"""
import subprocess
import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

scripts = [
    ("Training CNN Model", "train_model.py"),
    ("Part A: Occlusion Sensitivity", "part_a_occlusion.py"),
    ("Part B: Grad-CAM", "part_b_gradcam.py"),
    ("Part C: LIME", "part_c_lime.py"),
    ("Part D: SHAP", "part_d_shap.py"),
    ("Cross-Method Comparison", "comparison.py"),
]

for title, script in scripts:
    print(f"\n{'='*60}")
    print(f"  Running: {title}")
    print(f"{'='*60}\n")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\nERROR: {script} failed with return code {result.returncode}")
        sys.exit(1)

print("\n" + "="*60)
print("  All parts completed successfully!")
print("  Results saved in results/ directory:")
print()
print("  Model & Training:")
print("    - cifar10_cnn.pth")
print("    - training_curves.png")
print("    - per_class_accuracy.png")
print("    - training_history.json")
print()
print("  Part A (Occlusion):")
print("    - part_a_occlusion_correct.png")
print("    - part_a_occlusion_incorrect.png")
print("    - part_a_patch_size_comparison.png")
print("    - part_a_strategy_comparison.png")
print()
print("  Part B (Grad-CAM):")
print("    - part_b_gradcam_correct.png")
print("    - part_b_gradcam_incorrect.png")
print("    - part_b_layer_comparison.png")
print("    - part_b_variant_comparison.png")
print("    - part_b_class_discriminative.png")
print()
print("  Part C (LIME):")
print("    - part_c_lime_correct.png")
print("    - part_c_lime_incorrect.png")
print("    - part_c_lime_stability.png")
print("    - part_c_lime_top2_classes.png")
print()
print("  Part D (SHAP):")
print("    - part_d_shap_titanic_bar.png")
print("    - part_d_shap_titanic_beeswarm.png")
print("    - part_d_shap_titanic_dependence.png")
print("    - part_d_shap_titanic_individual.png")
print("    - part_d_shap_cifar10.png")
print("    - part_d_shap_cifar10_overlay.png")
print("    - part_d_shap_cifar10_global.png")
print()
print("  Comparison:")
print("    - comparison_all_methods.png")
print("="*60)
