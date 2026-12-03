## residuals.py
## Purpose:
## This is the second stage of the process.
## Get the image residuals from AI generated images (fingerprints).

from __future__ import annotations
import torch
from tqdm import tqdm
from sd35_pipeline_utils import extract_residual, load_dncnn, load_image, list_images

def stage2_residuals(gen_dir, data_root, dncnn_path, device, source_model="sd35"):
    """Extract DnCNN residuals from source-model images."""
    resid_dir = data_root/"residuals"/source_model
    resid_dir.mkdir(parents=True, exist_ok=True)

    existing = len(list(resid_dir.glob("*.pt")))
    images = list_images(gen_dir)
    if existing >= len(images):
        return resid_dir

    # Load the DnCNN model for residual extraction.
    dncnn = load_dncnn(dncnn_path, device)

    # Extract the residuals form the generated images and save them.
    print(f"  Extracting residuals from {len(images)} images.")
    for img_path in tqdm(images):
        out_path = resid_dir/(img_path.stem + ".pt")
        if out_path.exists():
            continue
        img = load_image(img_path)
        r = extract_residual(img, dncnn, device)
        torch.save(torch.from_numpy(r), out_path)

    del dncnn
    torch.cuda.empty_cache()
    print(f"  Residuals saved to: {resid_dir}")
    return resid_dir