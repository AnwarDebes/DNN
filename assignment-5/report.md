# Assignment 5: Explainable AI

## Model Overview

A 5-layer CNN was trained on CIFAR-10 for 25 epochs using Adam optimizer with learning rate scheduling, achieving **86.9% test accuracy**. Per-class accuracy ranges from 76.7% (cat) to 94.6% (ship), reflecting the inherent difficulty of fine-grained animal classes versus structurally distinct objects.

<!-- training_curves.png -->

## Part A: Occlusion Sensitivity (From Scratch)

We implemented occlusion sensitivity by sliding a patch across the image and measuring the confidence drop for the predicted class. For **correctly classified** images, heatmaps concentrate on semantically meaningful regions: the cat's face (max sensitivity 0.028), the automobile's body (0.594). High-confidence predictions (frog: 1.00, ship: 1.00) show minimal sensitivity, indicating the model uses distributed features. For **misclassified** images, sensitivity maps are diffuse and noisy --- the dog misclassified as deer shows high average sensitivity (0.250), suggesting the model lacks a focused discriminative region.

**Patch size comparison** (2x2, 4x4, 8x8) reveals a granularity trade-off: smaller patches yield fine-grained but noisy maps, while larger patches produce smoother but less localized heatmaps. **Strategy comparison** (black, mean, noise) shows that black occlusion produces the strongest signal since it introduces the largest distributional shift, while mean-value occlusion yields subtler maps as it stays closer to the data distribution.

<!-- part_a_patch_size_comparison.png -->

## Part B: Grad-CAM (Model-Specific Explanation)

Using the pytorch-grad-cam library, we applied Grad-CAM to the last convolutional layer. For correct predictions, heatmaps tightly localize on the object of interest --- the ship's hull, the frog's body, and the automobile's chassis. For incorrect predictions, activations are often misaligned: a dog misclassified as deer shows activation on the background vegetation rather than the animal itself.

**Layer comparison** across early (Conv1), middle (Conv3), and late (Conv5) layers demonstrates that early layers produce scattered, edge-like activations while later layers yield semantically coherent, object-focused regions --- consistent with the hierarchical feature learning theory of CNNs.

**Class-discriminative analysis** on misclassified images compares Grad-CAM for the predicted vs. true class. For the bird misclassified as ship (0.86 confidence), the "ship" heatmap activates on the background water region while the "bird" heatmap correctly targets the animal, revealing that the model's error stems from attending to contextual cues rather than the object.

<!-- part_b_class_discriminative.png -->

## Part C: LIME (Model-Agnostic Local Explanation)

LIME generates local explanations by perturbing superpixel regions and fitting a linear surrogate model. On CIFAR-10's 32x32 images, LIME produces only 1--2 superpixels, making explanations coarse. For the cat image (confidence 1.00), one superpixel carries weight 0.949, meaning nearly all explanatory power is concentrated in a single region. For misclassified images, LIME weights are weaker and less decisive, reflecting the model's uncertainty.

**Stability analysis** reveals a key limitation: running LIME three times on the same image produces inconsistent explanations (pairwise correlation as low as -0.33 for the ship image), demonstrating LIME's inherent stochasticity due to random perturbation sampling. This is an important consideration when using LIME for trust-critical applications. **Top-1 vs. Top-2 class comparison** shows that LIME highlights different superpixels for competing classes, confirming its class-discriminative capability despite the coarse segmentation.

<!-- part_c_lime_correct.png -->

## Part D: Shapley-Based Explanations

**Titanic (Tabular):** Using SHAP TreeExplainer on a Gradient Boosting classifier (78.3% accuracy), global feature importance ranking is: Sex (1.52) > Pclass (0.84) > Age (0.66) > Fare (0.44). The beeswarm plot shows clear directionality: being female (Sex=0) strongly pushes predictions toward survival, while higher Pclass (lower socioeconomic status) reduces survival probability. Individual waterfall plots show Sex and Pclass dominate both survived (output: 3.84) and died (output: -0.40) predictions, shifting the base value of -0.61 in opposite directions.

<!-- part_d_shap_titanic_beeswarm.png -->

**CIFAR-10 (Image):** Pixel-wise SHAP explanations using partition-based masking reveal sparse attribution maps on the 32x32 images. The global importance analysis shows center pixels carry 1.70x more importance than edge pixels on average, confirming the model's spatial attention bias toward centrally-located objects --- a known property of CIFAR-10's centered composition.

## Cross-Method Comparison

<!-- comparison_all_methods.png -->

| Method | Type | Granularity | Key Strength | Key Limitation |
|--------|------|-------------|-------------|----------------|
| Occlusion | Model-specific | Pixel-level | Intuitive, no library needed | Slow; patch size sensitive |
| Grad-CAM | Model-specific | Region-level | Fast; layer-level insight | Coarse resolution; CNN-only |
| LIME | Model-agnostic | Superpixel | Works on any model | Stochastic; coarse on small images |
| SHAP | Model-agnostic | Pixel-level | Theoretically grounded | Computationally expensive |

Occlusion and Grad-CAM, being model-specific, consistently produce the most visually informative heatmaps on CIFAR-10. LIME struggles with the low resolution, producing overly coarse superpixels. SHAP provides the strongest theoretical guarantees (additivity, consistency) but requires significantly more computation for images. For tabular data, SHAP excels at both global and local explanation. The choice of method depends on the use case: Grad-CAM for fast debugging, SHAP for rigorous audit, and LIME for black-box model explanations.
