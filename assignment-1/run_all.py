"""
Main runner: executes all parts (A, B, C, D) and prints a combined summary.
All plots are saved to the results/ directory.
"""
import time
import os

print("=" * 70)
print("  DNN Assignment 1: Depth, Architecture, and Loss Functions")
print("=" * 70)

start = time.time()

print("\n\n" + "#" * 70)
print("# PART A: Shallow vs Deep Networks (Digits Dataset)")
print("#" * 70)
from part_a_shallow_deep import run_part_a
results_a = run_part_a()

print("\n\n" + "#" * 70)
print("# PART B: Loss Function Experiments (Digits Dataset)")
print("#" * 70)
from part_b_loss_functions import run_part_b
results_b = run_part_b()

print("\n\n" + "#" * 70)
print("# PART C: CNN Architectures on CIFAR-10")
print("#" * 70)
from part_c_cnn import run_part_c
results_c = run_part_c()

print("\n\n" + "#" * 70)
print("# PART D: Custom Loss (Symmetric Huber Cross-Entropy)")
print("#" * 70)
from part_d_custom_loss import run_part_d
results_d = run_part_d()

elapsed = time.time() - start

print("\n\n" + "=" * 70)
print(f"  ALL EXPERIMENTS COMPLETE  (Total time: {elapsed/60:.1f} minutes)")
print("=" * 70)

print("\n--- Generated Plots ---")
results_dir = "results"
for f in sorted(os.listdir(results_dir)):
    if f.endswith(".png"):
        print(f"  {results_dir}/{f}")

print("""
========================================================================
  WHAT TO USE FOR YOUR REPORT
========================================================================

PART A (Shallow vs Deep):
  - Summary table with Acc/F1/MAE (mean±std over 3 seeds)
  - Convergence speed (epochs to 95% of final val acc)
  - Overfitting gap (train-val accuracy difference)
  - Plots: part_a_curves.png (loss, accuracy, gap, convergence bar)
  - Plots: part_a_confusion.png (confusion matrices per model+loss)

PART B (Loss Functions):
  - Full results table across 5 outlier levels (0%, 5%, 10%, 20%, 30%)
  - Convergence speed comparison
  - Training stability (batch loss variance)
  - Plots: part_b_clean.png (loss curves, val accuracy, stability)
  - Plots: part_b_robustness.png (accuracy degradation curves)
  - Plots: part_b_convergence.png (convergence speed bar chart)

PART C (CNNs):
  - Summary table with params, test acc, F1, MAE, convergence, overfit gap
  - Per-class classification report for best model
  - Plots: part_c_curves.png (loss, accuracy, gradient norms, overfit gap)
  - Plots: part_c_bar.png (test accuracy bar chart)
  - Plots: part_c_confusion.png (confusion matrices)

PART D (Custom Loss - SHCE):
  - Comparison across ALL architectures from A, B, and C
  - Alpha ablation study
  - Plots: part_d_curves.png (tabular + CNN val accuracy)
  - Plots: part_d_bar.png (CE vs SHCE bar comparison)
  - Plots: part_d_ablation.png (alpha sensitivity)

KEY ANALYSIS DIMENSIONS (for your report narrative):
  1. Effect of depth: shallow vs deep (train speed, overfitting, final acc)
  2. Effect of residual connections: plain deep vs residual (gradient flow)
  3. Loss function impact: convergence speed, stability, robustness to noise
  4. Custom loss justification: when SHCE helps vs standard CE
========================================================================
""")
