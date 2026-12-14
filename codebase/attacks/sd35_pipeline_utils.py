"""
13_sd35_pipeline.py

End-to-end pipeline with SD3.5 as the source model.

Stages:
  1. Generate 200 SD3.5 images → data/generated/sd35/
  2. Extract DnCNN residuals from SD3.5 images → data/residuals/sd35/
  3. Cross-model regeneration at 20%, 40%, and 60% through all 5 attack models
     → data/cross_model_sd35/regen_<model>_<strength>/
  4. Extract residuals from regenerated images
     → data/cross_model_sd35/residuals_<model>_<strength>/
  5. PCA one-at-a-time on each (model, strength) combination
  6. Find hard intersection → common region mask
  7. Perturbation experiment: embed into intersection mask, attack, measure
     AUC + TPR@1%FPR + TPR@0.1%FPR, plus pre-attack image quality (PSNR/SSIM/LPIPS)
  8. Plot all results

Usage:
  python 13_sd35_pipeline.py \
      --data_root     /srv/scratch/z5428209/fingerprint/data \
      --dncnn_path    /srv/scratch/z5428209/fingerprint/models/dncnn_color_blind.pth \
      --out_dir       /srv/scratch/z5428209/fingerprint/results/sd35_pipeline \
      --attack_models sdxl sd15 sdturbo flux playground \
      --strengths     0.2 0.4 0.6 \
      --n_images      200 \
      --pert_strength 50.0 \
      --top_k_fraction 0.15

  # Skip already-completed stages with --skip_stages N
  python 13_sd35_pipeline.py ... --skip_stages 1 2

  # In-family run (DiT) reusing a fixed universal mask:
  python 13_sd35_pipeline.py ... --skip_stages 1 2 3 4 --attack_models flux sd35 pixart
  # Across-family run (UNet) reusing the same mask:
  python 13_sd35_pipeline.py ... --skip_stages 1 2 3 4 --attack_models sd15 sdxl sdturbo playground

Extra deps for the new metrics (install in the fingerprint venv):
  pip install scikit-image lpips --break-system-packages
SSIM degrades to NaN if scikit-image is missing; LPIPS degrades to NaN if the
lpips package or its AlexNet weights can't be loaded (e.g. offline node).
"""

import argparse
import hashlib
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download


# False-positive-rate operating points for TPR reporting.
FPR_TARGETS = [0.01, 0.001]

# Hard cap on how many source images any stage will use. Set in main() from
# --n_images. Guards against a pre-existing larger dataset (e.g. 1000 images)
# being silently picked up by the glob-based stages. None = no cap.
IMAGE_CAP = None

def list_images(directory, pattern="*.png"):
    """Sorted image paths in `directory`, truncated to IMAGE_CAP if set."""
    files = sorted(directory.glob(pattern))
    return files[:IMAGE_CAP] if IMAGE_CAP is not None else files

# COCO prompts
def load_coco_prompts():
    file_path = hf_hub_download(
        repo_id="pierrefdz/stable-signature",
        filename="coco-prompts-5k.txt",
        repo_type="dataset"
    )

    with open(file_path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(prompts)} COCO prompts.")
    print(f"First prompt: {prompts[0]}")

    return prompts

PROMPTS = load_coco_prompts()

# ── DnCNN ─────────────────────────────────────────────────────────────────────

class DnCNN(nn.Module):
    def __init__(self, channels=3, num_layers=20):
        super().__init__()
        layers = [nn.Conv2d(channels, 64, 3, padding=1, bias=True),
                  nn.ReLU(inplace=True)]
        for _ in range(num_layers - 2):
            layers += [nn.Conv2d(64, 64, 3, padding=1, bias=True),
                       nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(64, channels, 3, padding=1, bias=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x - self.net(x)


def load_dncnn(model_path: str, device: str) -> DnCNN:
    model = DnCNN(channels=3, num_layers=20).to(device)
    state = torch.load(model_path, map_location=device)
    if any(k.startswith("model.") for k in state.keys()):
        state = {k.replace("model.", ""): v for k, v in state.items()}
    new_state = {}
    conv_idx = layer_idx = 0
    for k, v in state.items():
        if "weight" in k or "bias" in k:
            param_type = "weight" if "weight" in k else "bias"
            new_state[f"net.{layer_idx}.{param_type}"] = v
            if param_type == "bias":
                conv_idx += 1
                layer_idx += 1
                if conv_idx < 20:
                    layer_idx += 1
        else:
            new_state[k] = v
    model.load_state_dict(new_state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def extract_residual(image: np.ndarray, dncnn: DnCNN, device: str) -> np.ndarray:
    t = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
    residual = (t - dncnn(t)).squeeze(0).cpu().numpy()
    return residual


# ── Image utilities ───────────────────────────────────────────────────────────

def load_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"),
                    dtype=np.float32) / 255.0


def save_image(arr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8)).save(path)


# ── img2img pipelines ─────────────────────────────────────────────────────────

def load_img2img_pipe(model_name: str, device: str):
    import os
    token = os.environ.get("HF_TOKEN", None)

    if model_name == "sdturbo":
        from diffusers import AutoPipelineForImage2Image
        pipe = AutoPipelineForImage2Image.from_pretrained(
            "stabilityai/sd-turbo",
            torch_dtype=torch.float16, variant="fp16").to(device)
    elif model_name == "sdxlturbo":
        # SDXL-Turbo: ADD-distilled SDXL running at 512px — same architecture as
        # SDXL but lower resolution. Key experiment: if it fails like SD1.5/sdturbo,
        # resolution (not SDXL's architecture) is the governing factor.
        from diffusers import AutoPipelineForImage2Image
        pipe = AutoPipelineForImage2Image.from_pretrained(
            "stabilityai/sdxl-turbo",
            torch_dtype=torch.float16, variant="fp16").to(device)
    elif model_name == "flux":
        from diffusers import FluxImg2ImgPipeline
        pipe = FluxImg2ImgPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-schnell",
            torch_dtype=torch.bfloat16, token=token).to(device)
    elif model_name == "sd15":
        from diffusers import StableDiffusionImg2ImgPipeline
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            torch_dtype=torch.float16, safety_checker=None).to(device)
    elif model_name == "sdxl":
        from diffusers import StableDiffusionXLImg2ImgPipeline
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16).to(device)
    elif model_name == "sdxl_512":
        # SDXL forced to operate at 512px. IDENTICAL weights to "sdxl" — only
        # input/output resolution differs. Decisive ablation for the resolution
        # hypothesis: if this fails like sd15/sdturbo despite being the same
        # model that succeeds at 1024px, resolution is unambiguously the driver.
        from diffusers import StableDiffusionXLImg2ImgPipeline
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16).to(device)
    elif model_name == "playground":
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(
            "playgroundai/playground-v2.5-1024px-aesthetic",
            torch_dtype=torch.float16,
            use_safetensors=True, add_watermarker=False).to(device)
        # SDXL-style text encoders may have float32 weights that didn't follow
        # torch_dtype; cast them to fp16 or text_projection throws float vs Half.
        for attr in ("text_encoder", "text_encoder_2"):
            if hasattr(pipe, attr) and getattr(pipe, attr) is not None:
                setattr(pipe, attr, getattr(pipe, attr).to(torch.float16))
    elif model_name == "sd35":
        from diffusers import StableDiffusion3Img2ImgPipeline
        pipe = StableDiffusion3Img2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-3.5-medium",
            torch_dtype=torch.bfloat16, token=token).to(device)
        # CLIP text encoders are stored as float16 but the pipeline runs bfloat16;
        # cast them to match or text_projection gets a Half vs BFloat16 dtype error.
        for attr in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            if hasattr(pipe, attr) and getattr(pipe, attr) is not None:
                setattr(pipe, attr, getattr(pipe, attr).to(torch.bfloat16))
    elif model_name == "pixart":
        # PixArt-Sigma is a pure DiT (cross-attention, not MM-DiT). diffusers has
        # NO PixArt img2img pipeline, so we load the text-to-image pipeline and do
        # img2img manually in regenerate() via _pixart_img2img(). Load follows the
        # official PixArt-sigma README: MS transformer + the sdxlvae_T5 base.
        from diffusers import PixArtSigmaPipeline
        try:
            from diffusers import PixArtTransformer2DModel as _PXT
        except ImportError:
            from diffusers import Transformer2DModel as _PXT
        transformer = _PXT.from_pretrained(
            "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", subfolder="transformer",
            torch_dtype=torch.float16, use_safetensors=True, token=token)
        pipe = PixArtSigmaPipeline.from_pretrained(
            "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers",
            transformer=transformer, torch_dtype=torch.float16,
            use_safetensors=True, token=token).to(device)
        pipe.vae = pipe.vae.to(torch.float32)  # SDXL VAE overflows in fp16
    else:
        raise ValueError(f"Unknown model: {model_name}")

    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def _pixart_img2img(pipe, src_pil, prompt, strength, num_inference_steps,
                    guidance_scale=4.5):
    """Manual img2img for PixArt-Sigma (no native diffusers pipeline exists).

    Encode the source image to latents, add noise at the timestep implied by
    `strength`, run the partial DiT denoising loop, decode. Mirrors the standard
    diffusers img2img recipe but uses PixArt's transformer call signature
    (T5 encoder_hidden_states + encoder_attention_mask, learned-sigma split).

    NOTE: sanity-check a couple of outputs by eye before trusting the AUC — this
    path has no official reference impl, so a silent failure would look like
    plausible-but-wrong regenerations rather than a crash.
    """
    device  = next(pipe.transformer.parameters()).device
    t_dtype = pipe.transformer.dtype
    v_dtype = pipe.vae.dtype

    pe, pmask, ne, nmask = pipe.encode_prompt(
        prompt, do_classifier_free_guidance=True, negative_prompt="",
        num_images_per_prompt=1, device=device,
        clean_caption=False, max_sequence_length=300)
    prompt_embeds = torch.cat([ne, pe], dim=0).to(t_dtype)
    attn_mask     = torch.cat([nmask, pmask], dim=0)

    img = pipe.image_processor.preprocess(src_pil).to(device=device, dtype=v_dtype)
    latents = pipe.vae.encode(img).latent_dist.sample()
    latents = (latents * pipe.vae.config.scaling_factor).to(t_dtype)

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    init_t   = min(int(round(num_inference_steps * strength)), num_inference_steps)
    t_start  = max(num_inference_steps - init_t, 0)
    timesteps = pipe.scheduler.timesteps[t_start:]
    if len(timesteps) == 0:
        return src_pil
    latent_timestep = timesteps[:1].repeat(latents.shape[0])
    noise   = torch.randn(latents.shape, device=device, dtype=t_dtype)
    latents = pipe.scheduler.add_noise(latents, noise, latent_timestep)

    latent_channels = pipe.transformer.config.in_channels
    added = {"resolution": None, "aspect_ratio": None}
    for t in timesteps:
        lm_in = torch.cat([latents] * 2)
        lm_in = pipe.scheduler.scale_model_input(lm_in, t)
        cur_t = t.expand(lm_in.shape[0]).to(device)
        noise_pred = pipe.transformer(
            lm_in, encoder_hidden_states=prompt_embeds,
            encoder_attention_mask=attn_mask, timestep=cur_t,
            added_cond_kwargs=added, return_dict=False)[0]
        n_uncond, n_cond = noise_pred.chunk(2)
        noise_pred = n_uncond + guidance_scale * (n_cond - n_uncond)
        if pipe.transformer.config.out_channels // 2 == latent_channels:
            noise_pred = noise_pred.chunk(2, dim=1)[0]
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    image = pipe.vae.decode(
        (latents / pipe.vae.config.scaling_factor).to(v_dtype),
        return_dict=False)[0]
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


def regenerate(image_path: Path, model_name: str,
               strength: float, pipe) -> np.ndarray:
    src = Image.open(image_path).convert("RGB")

    if model_name in ("sdturbo", "sd15", "sdxlturbo", "sdxl_512"):
        target_size = (512, 512)
    else:
        target_size = (1024, 1024)
    src = src.resize(target_size, Image.LANCZOS)

    if model_name in ("sdturbo", "sdxlturbo"):
        steps = max(10, int(np.ceil(1.0 / max(strength, 0.01))))
        result = pipe(prompt="a high quality photograph", image=src,
                      strength=strength, num_inference_steps=steps,
                      guidance_scale=0.0).images[0]
    elif model_name == "flux":
        steps = max(8, int(np.ceil(1.0 / max(strength, 0.01))))
        result = pipe(prompt="a high quality photograph", image=src,
                      strength=strength, num_inference_steps=steps).images[0]
    elif model_name == "pixart":
        result = _pixart_img2img(pipe, src, prompt="a high quality photograph",
                                 strength=strength, num_inference_steps=20)
    else:
        result = pipe(prompt="a high quality photograph", image=src,
                      strength=strength, num_inference_steps=30,
                      guidance_scale=7.5).images[0]

    result = result.resize((256, 256), Image.LANCZOS)
    return np.array(result, dtype=np.float32) / 255.0


# ── PCA (numpy) ───────────────────────────────────────────────────────────────

class NumpyPCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit_transform(self, X):
        self.mean_ = X.mean(axis=0)
        X_c = X - self.mean_
        U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
        U  = U[:, :self.n_components]
        S  = S[:self.n_components]
        Vt = Vt[:self.n_components]
        self.components_ = Vt
        ev = (S ** 2) / (X.shape[0] - 1)
        tv = ((X_c ** 2).sum()) / (X.shape[0] - 1)
        self.explained_variance_ratio_ = ev / tv
        self.n_components_ = self.n_components
        return U * S


def run_pca(X, n_components):
    try:
        from sklearn.decomposition import PCA as SPCA
        from sklearn.preprocessing import StandardScaler
        X_c = StandardScaler(with_std=False).fit_transform(X)
        pca = SPCA(n_components=n_components, random_state=42)
        Xp  = pca.fit_transform(X_c)
    except ImportError:
        pca = NumpyPCA(n_components)
        Xp  = pca.fit_transform(X)
    return pca, Xp


def build_importance_mask(pca, n_components, h, w, top_k_fraction):
    n_use      = min(n_components, pca.n_components_)
    importance = np.zeros(h * w)
    for i in range(n_use):
        importance += pca.explained_variance_ratio_[i] * np.abs(pca.components_[i])
    importance_map = importance.reshape(h, w)
    n_total  = h * w
    n_keep   = int(n_total * top_k_fraction)
    flat_idx = np.argsort(importance)[-n_keep:]
    mask     = np.zeros(n_total, dtype=bool)
    mask[flat_idx] = True
    mask_map = mask.reshape(h, w)
    cy, cx   = h // 2, w // 2
    mask_map[cy-2:cy+3, cx-2:cx+3] = False
    return importance_map, mask_map


# ── Perturbation & detection ──────────────────────────────────────────────────

def make_perturbation(mask, seed=42, strength=50.0):
    rng     = np.random.default_rng(seed=seed)
    pattern = np.zeros(mask.shape, dtype=np.float32)
    n_mask  = mask.sum()
    pattern[mask] = rng.choice([-1.0, 1.0], size=n_mask)
    return pattern * strength


def inject_perturbation(image, pattern):
    h, w, c = image.shape
    out = np.zeros_like(image)
    for ch in range(c):
        F  = np.fft.fftshift(np.fft.fft2(image[:, :, ch]))
        F += pattern
        out[:, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(F)))
    return np.clip(out, 0, 1)


def score_image(image, pattern, mask):
    gray  = image.mean(axis=2)
    F     = np.fft.fftshift(np.fft.fft2(gray))
    return float(np.sum(np.real(F)[mask] * pattern[mask]))


def compute_auc(scores_clean, scores_perturbed):
    concordant = sum(1 for sp in scores_perturbed for sc in scores_clean if sp > sc)
    ties       = sum(0.5 for sp in scores_perturbed for sc in scores_clean if sp == sc)
    return (concordant + ties) / (len(scores_clean) * len(scores_perturbed))


def tpr_at_fpr(scores_clean, scores_perturbed, fpr):
    """Set the detection threshold at the (1 - fpr) quantile of the CLEAN
    (unwatermarked) scores, then return the fraction of PERTURBED scores above
    it. Higher score = more likely watermarked, matching score_image()."""
    sc = np.asarray(scores_clean,     dtype=np.float64)
    sp = np.asarray(scores_perturbed, dtype=np.float64)
    if sc.size == 0 or sp.size == 0:
        return float("nan")
    thr = np.quantile(sc, 1.0 - fpr)
    return float(np.mean(sp > thr))


# ── Image quality metrics ─────────────────────────────────────────────────────

def psnr(original, modified):
    mse = np.mean((original - modified) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def ssim(original, modified):
    """Structural similarity (skimage). NaN if scikit-image is unavailable."""
    try:
        from skimage.metrics import structural_similarity as _ssim
    except ImportError:
        return float("nan")
    return float(_ssim(original, modified, channel_axis=2, data_range=1.0))


_LPIPS_MODEL = None
def lpips_distance(original, modified, device="cpu"):
    """Perceptual LPIPS (AlexNet). NaN if lpips/weights can't be loaded."""
    global _LPIPS_MODEL
    if _LPIPS_MODEL is False:
        return float("nan")
    if _LPIPS_MODEL is None:
        try:
            import lpips as _lpips_pkg
            _LPIPS_MODEL = _lpips_pkg.LPIPS(net="alex").to(device).eval()
        except Exception as e:
            print(f"  [warn] LPIPS unavailable ({e}); reporting NaN for LPIPS.")
            _LPIPS_MODEL = False
            return float("nan")

    def _to_tensor(x):
        # x: (H,W,3) float in [0,1] -> (1,3,H,W) in [-1,1]
        t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float() * 2.0 - 1.0
        return t.to(device)

    with torch.no_grad():
        return float(_LPIPS_MODEL(_to_tensor(original), _to_tensor(modified)).item())


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_auc_results(results, strengths, out_dir, baseline_auc):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = plt.cm.tab10.colors
    x       = [0.0] + list(strengths)

    for i, (model, model_r) in enumerate(results.items()):
        y = [baseline_auc] + [model_r.get(s, {}).get("auc", 0.5)
                              for s in strengths]
        ax.plot(x, y, "o-", color=colors[i], linewidth=2,
                markersize=7, label=model)

    ax.axhline(0.5,  color="gray",   linestyle="--", linewidth=1,
               label="random (AUC=0.5)")
    ax.axhline(0.75, color="orange", linestyle=":",  linewidth=1,
               label="threshold (AUC=0.75)")
    ax.set_xlabel("img2img denoising strength", fontsize=12)
    ax.set_ylabel("AUC", fontsize=12)
    ax.set_title("PCA-guided perturbation — AUC survival\n"
                 "Source: SD3.5, intersection mask (cross-model PCA)",
                 fontsize=12)
    ax.set_xlim(-0.02, max(strengths) + 0.05)
    ax.set_ylim(0.45, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(["baseline\n(no attack)"] +
                       [f"{s:.0%}" for s in strengths])
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "auc_survival.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


def plot_tpr_results(results, strengths, out_dir, fpr, baseline_tpr):
    """TPR @ a fixed FPR vs denoising strength (one line per attack model)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = plt.cm.tab10.colors
    x       = [0.0] + list(strengths)
    key     = f"tpr@{fpr:g}"
    base    = baseline_tpr.get(fpr, float("nan"))

    for i, (model, model_r) in enumerate(results.items()):
        y = [base] + [model_r.get(s, {}).get(key, 0.0) for s in strengths]
        ax.plot(x, y, "o-", color=colors[i], linewidth=2,
                markersize=7, label=model)

    ax.set_xlabel("img2img denoising strength", fontsize=12)
    ax.set_ylabel(f"TPR @ {fpr:.0%} FPR", fontsize=12)
    ax.set_title(f"Perturbation survival — TPR @ {fpr:.0%} FPR\n"
                 "Source: SD3.5, intersection mask (cross-model PCA)",
                 fontsize=12)
    ax.set_xlim(-0.02, max(strengths) + 0.05)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(["baseline\n(no attack)"] +
                       [f"{s:.0%}" for s in strengths])
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / f"tpr_survival_fpr{fpr:g}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


def plot_masks(all_masks, vote_map, intersection, out_dir):
    labels = list(all_masks.keys())
    n      = len(labels)
    h = w  = 256

    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.5))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i, label in enumerate(labels):
        imp  = all_masks[label]["importance_map"]
        mask = all_masks[label]["mask"]
        axes[0, i].imshow(imp, cmap="hot")
        axes[0, i].set_title(label, fontsize=8, fontweight="bold")
        axes[0, i].axis("off")
        axes[1, i].imshow(mask.astype(np.float32), cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"mask ({mask.sum()})", fontsize=8)
        axes[1, i].axis("off")

    fig.suptitle("Per-combination PCA masks — source: SD3.5", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_dir / "all_masks.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Common region
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    im0 = axes[0].imshow(vote_map, cmap="YlOrRd", vmin=0, vmax=n)
    axes[0].set_title(f"Vote map (max={n})", fontweight="bold")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].imshow(intersection.astype(np.float32), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Hard intersection\n{intersection.sum()} coefficients",
                      fontweight="bold")
    axes[1].axis("off")

    avg_imp = np.mean([all_masks[l]["importance_map"] for l in labels], axis=0)
    axes[2].imshow(avg_imp, cmap="hot")
    axes[2].set_title("Average importance", fontweight="bold")
    axes[2].axis("off")

    fig.suptitle("Common region — SD3.5 cross-model PCA", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / "common_region.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: all_masks.png, common_region.png")
