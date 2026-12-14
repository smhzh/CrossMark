## 3_cross_model_regen.py
## Purpose:
## This is the third stage of the process.
## Regenerate images through different models and extract residuals of regenerated images.

from __future__ import annotations
import torch
from tqdm import tqdm

from sd35_pipeline_utils import (
    extract_residual,
    list_images,
    load_dncnn,
    load_image,
    load_img2img_pipe,
    regenerate,
    save_image,
)


def stage3_cross_model_regen(gen_dir, data_root, attack_models,
                              strengths, dncnn_path, device,
                              source_model="sd35"):
    """Regenerate source-model images through all attack models, extract residuals."""
    cross_dir = data_root/f"cross_model_{source_model}"
    cross_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(gen_dir)

    # Load the DnCNN model for residual extraction.
    dncnn = load_dncnn(dncnn_path, device)

    # Regenerate source image with different model and extract residual.
    for model_name in attack_models:
        print(f"\n  Attack model: {model_name}")
        pipe = load_img2img_pipe(model_name, device)

        for strength in strengths:
            regen_dir = cross_dir / f"regen_{model_name}_{int(strength*100):03d}"
            resid_dir = cross_dir / f"residuals_{model_name}_{int(strength*100):03d}"
            regen_dir.mkdir(exist_ok=True)
            resid_dir.mkdir(exist_ok=True)

            for img_path in tqdm(images, desc=f"{model_name} @ {strength:.0%}"):
                regen_path = regen_dir / img_path.name
                resid_path = resid_dir / (img_path.stem + ".pt")

                if not regen_path.exists():
                    regen = regenerate(img_path, model_name, strength, pipe)
                    save_image(regen, regen_path)

                if not resid_path.exists():
                    img = load_image(regen_path)
                    r = extract_residual(img, dncnn, device)
                    torch.save(torch.from_numpy(r), resid_path)

        del pipe
        torch.cuda.empty_cache()
        print(f"  {model_name} done")

    del dncnn
    torch.cuda.empty_cache()
    return cross_dir