"""
Run all parts of Assignment 6: Generative AI
Executes Parts A, B, C, D and the final comparison sequentially.
"""

import subprocess
import sys
import time
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

scripts = [
    ("Part A: Denoising Autoencoder", "part_a_dae.py"),
    ("Part B: Variational Autoencoder", "part_b_vae.py"),
    ("Part C: GAN", "part_c_gan.py"),
    ("Part D: Diffusion Model", "part_d_diffusion.py"),
    ("Comparison", "comparison.py"),
]

total_start = time.time()

for name, script in scripts:
    print(f"\n{'#' * 60}")
    print(f"# Running {name}: {script}")
    print(f"{'#' * 60}\n")

    start = time.time()
    result = subprocess.run([sys.executable, script], cwd=os.path.dirname(os.path.abspath(__file__)))
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\nERROR: {script} failed with return code {result.returncode}")
        sys.exit(1)

    print(f"\n[{name} completed in {elapsed:.1f}s]")

total_elapsed = time.time() - total_start
print(f"\n{'=' * 60}")
print(f"All parts completed successfully in {total_elapsed:.1f}s")
print(f"Results saved in: results/")
print(f"  - results/part_a/  (Denoising Autoencoder)")
print(f"  - results/part_b/  (VAE)")
print(f"  - results/part_c/  (GAN)")
print(f"  - results/part_d/  (Diffusion)")
print(f"  - results/model_comparison.png  (Side-by-side comparison)")
print(f"{'=' * 60}")
