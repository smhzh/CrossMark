# CrossMark

**Towards Robust Image Watermarking Under Cross-Model Regeneration**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Framework-EE4C2C)
![Status](https://img.shields.io/badge/Status-Under%20Development-orange)

## Overview

CrossMark is a frequency-domain image watermarking framework that investigates watermark robustness against regeneration attacks across different generative models.

The framework uses principal component analysis (PCA) on the frequency spectra of image noise residuals to identify common spectral regions across multiple regeneration configurations. These regions are subsequently used for watermark embedding and detection.

This repository contains the experimental implementation of CrossMark and is currently under active development.

## Methodology

The CrossMark pipeline consists of five stages:

1. **Image Generation** — Generate source images using diffusion models conditioned on MS COCO text prompts.
2. **Residual Extraction** — Extract image noise residuals using a pretrained DnCNN.
3. **Cross-Model Regeneration** — Regenerate source images using different diffusion models and denoising strengths.
4. **PCA and Mask Construction** — Analyse residual frequency spectra and construct a common spectral mask.
5. **Watermark Embedding and Evaluation** — Embed frequency-domain perturbations and evaluate their robustness against regeneration attacks.

## Repository Structure

```text
CrossMark/
├── generate.py
├── residuals.py
├── cross_model_regen.py
├── pca_and_mask.py
├── perturbation.py
├── sd35_pipeline_utils.py
├── 13_sd35_pipeline.py
└── README.md
```

| File | Description |
|---|---|
| `generate.py` | Source image generation |
| `residuals.py` | DnCNN residual extraction |
| `cross_model_regen.py` | Cross-model regeneration |
| `pca_and_mask.py` | Spectral PCA and mask construction |
| `perturbation.py` | Watermark embedding, detection and evaluation |
| `sd35_pipeline_utils.py` | Shared model loaders and utility functions |
| `13_sd35_pipeline.py` | End-to-end experimental pipeline |

## Experimental Setup

### Source Models

- Stable Diffusion 3.5 Medium
- Stable Diffusion 1.5

### Regeneration Models

- Stable Diffusion 1.5
- Stable Diffusion XL
- Stable Diffusion Turbo
- Stable Diffusion XL Turbo
- Stable Diffusion 3.5 Medium
- FLUX.1-schnell
- PixArt-Sigma
- Playground v2.5

Regeneration attacks are evaluated at configurable denoising strengths, including 0.2, 0.4 and 0.6.

### Dataset

Source images are generated using text prompts from the MS COCO prompt collection provided by [Stable Signature](https://huggingface.co/datasets/pierrefdz/stable-signature).

### Evaluation Metrics

Watermark detection:

- Area Under the ROC Curve (AUC)
- True Positive Rate at 1% False Positive Rate
- True Positive Rate at 0.1% False Positive Rate

Image fidelity:

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)
- Learned Perceptual Image Patch Similarity (LPIPS)

## Usage

Run the complete experimental pipeline:

```bash
python 13_sd35_pipeline.py \
    --data_root ./data \
    --dncnn_path ./models/dncnn_color_blind.pth \
    --out_dir ./results/sd35 \
    --source_model sd35 \
    --attack_models sdxl sd15 sdturbo flux \
    --strengths 0.2 0.4 0.6 \
    --n_images 200 \
    --n_components 10 \
    --top_k_fraction 0.15 \
    --pert_strength 50.0
```

Previously completed stages can be skipped using the `--skip_stages` argument, provided the corresponding experimental outputs are available.