# Assignment 6: Generative AI -- Comparative Study on MNIST

## Introduction

This report compares four generative model families -- Denoising Autoencoders (DAE), Variational Autoencoders (VAE), Generative Adversarial Networks (GAN), and Diffusion Models (DDPM) -- trained on MNIST (28x28 grayscale digits). All models use CNN-based architectures. We evaluate each on sample quality, diversity, and training behavior.

## Part A: Denoising Autoencoder

A CNN encoder-decoder (185K parameters) was trained for 15 epochs with MSE loss to reconstruct clean images from inputs corrupted with Gaussian noise (factor 0.5). We also tested systematic corruption by overlaying digit labels onto images.

**Result:** The DAE converged to a degenerate solution, outputting near-black images (MSE=0.114, PSNR=9.46 dB, SSIM~0). The loss plateaued immediately at epoch 2 with no further improvement. This collapse is a known failure mode: the high noise factor (0.5) combined with the aggressive bottleneck (128 channels at 7x7) caused the model to learn the trivial solution of predicting the mean pixel value (~0 for MNIST). This highlights that DAEs are sensitive to the noise-to-capacity ratio -- a lower noise factor or wider bottleneck would likely resolve this.

![DAE: Original, noisy, and reconstructed samples showing model collapse](results/part_a/random_noise_samples.png)
*Figure 1: DAE reconstruction failure -- the model outputs near-zero values regardless of input.*

## Part B: Variational Autoencoder

The VAE (191K params, latent dim=16) encodes inputs into parameters mu(x) and log sigma^2(x), samples via the reparameterization trick z = mu + sigma * epsilon, and decodes. Training minimizes the ELBO: reconstruction loss (BCE) + KL divergence.

After 20 epochs the model achieved reconstruction MSE=0.012 and PSNR=19.09 dB. The KL divergence stabilized at ~24.15, indicating the encoder learned a structured latent space distinct from the prior. Generated samples from z~N(0,I) are recognizable but characteristically blurry -- the well-known VAE trade-off caused by the KL regularization encouraging smooth interpolation at the cost of sharpness. Latent space interpolation between digits (e.g., 3 to 7) produces smooth, semantically meaningful transitions.

![VAE latent space interpolation from digit 3 to digit 7](results/part_b/interpolation.png)
*Figure 2: VAE latent interpolation -- smooth semantic transitions demonstrate a well-structured latent space.*

## Part C: Generative Adversarial Network

The GAN consists of a CNN generator G(z) (1.9M params) mapping 100-dim noise to images, and a CNN discriminator D(x) (139K params) classifying real vs. fake. Both use BatchNorm and were trained with Adam (lr=2e-4, beta1=0.5) for 30 epochs.

The GAN produced the **sharpest** samples of all models, with clearly recognizable digits across all 10 classes. Training dynamics showed healthy convergence: D loss gradually increased from 0.87 to 1.17 while G loss decreased from 1.35 to 1.05, indicating the generator steadily improved against the discriminator. Mode collapse analysis (pixel-level std=0.188 across 200 samples) and visual inspection confirm good diversity, though some digit classes (e.g., 1, 7) appear more frequently than others.

![GAN final generated samples -- 50 diverse, sharp digits](results/part_c/generated_samples.png)
*Figure 3: GAN generated samples -- the sharpest outputs among all four models.*

## Part D: Diffusion Model (DDPM)

We implemented a DDPM with T=300 timesteps using a linear noise schedule (beta from 1e-4 to 0.02). A small U-Net (457K params) with sinusoidal timestep embeddings and skip connections was trained to predict the noise epsilon added at each step.

The forward diffusion process progressively destroys image structure as alpha_bar decreases from 1.0 to ~0.05. The denoising network's MSE loss decreased steadily from 0.108 to 0.043 over 20 epochs. During sampling, starting from pure noise x_T, the model iteratively recovers digit structure -- with recognizable shapes emerging around t=100 and refining down to t=0.

![Forward diffusion: clean image progressively becomes noise](results/part_d/forward_diffusion.png)
*Figure 4: Forward diffusion process -- the image is gradually destroyed over T=300 steps.*

![Reverse denoising process from noise to generated digits](results/part_d/denoising_movie.png)
*Figure 5: Sampling (reverse) process -- digits emerge from pure noise through iterative denoising.*

## Comparative Analysis

| Property | DAE | VAE | GAN | Diffusion |
|---|---|---|---|---|
| Type | Deterministic | Probabilistic | Adversarial | Score-based |
| Loss | MSE | ELBO (BCE+KL) | BCE (adversarial) | MSE (noise pred.) |
| Can generate new samples? | No (reconstruction only) | Yes | Yes | Yes |
| Sample sharpness | N/A (failed) | Low (blurry) | **Highest** | Medium |
| Sample diversity (L2) | 0.00 | 8.10 | 10.01 | **11.61** |
| Training stability | Stable | Stable | Least stable | Stable |
| Sampling speed | Fast (1 pass) | Fast (1 pass) | Fast (1 pass) | Slow (T=300 steps) |

The **GAN** produced the sharpest, most realistic samples but required careful hyperparameter tuning (learning rate, beta1, architecture balance). The **VAE** offers the most interpretable latent space with smooth interpolations, at the cost of blurriness. The **diffusion model** achieved the highest sample diversity (L2=11.61 vs. 8.76 for real data) with stable training, but sampling requires iterating through all 300 timesteps. The **DAE**, while conceptually simplest, is limited to reconstruction and demonstrated sensitivity to hyperparameter choices. Among the true generative models (VAE, GAN, Diffusion), there is a clear quality-speed-stability trade-off: GANs are fast and sharp but unstable; diffusion models are stable and diverse but slow; VAEs are fast and stable but blurry.
