## generate.py
## Purpose:
## This is the first stage of the process (image generation)
## Generate images from a source model (SD1.5 or SD3.5) for CrossMark experiments.

from __future__ import annotations
import os
import torch
from diffusers import StableDiffusion3Pipeline, StableDiffusionPipeline
from tqdm import tqdm

from sd35_pipeline_utils import PROMPTS

## Change to "sd15" to generate from SD1.5 instead of SD3.5
SOURCE = "sd35"

def stage1_generate(data_root, n_images, device, out_dir, source_model=SOURCE):
    """Generate n_images from the chosen source model."""
    gen_dir = data_root/"generated"/source_model
    gen_dir.mkdir(parents=True, exist_ok=True)

    existing = len(list(gen_dir.glob("*.png")))
    if existing >= n_images:
        return gen_dir
    
    # Load SD3.5 for image generation
    if source_model == "sd35":
        pipe = StableDiffusion3Pipeline.from_pretrained(
            "stabilityai/stable-diffusion-3.5-medium",
            torch_dtype=torch.bfloat16,
            token=os.environ.get("HF_TOKEN", None),
        ).to(device)
        gen_kwargs = dict(num_inference_steps=40, guidance_scale=4.5)
    # Load SD1.5 for image generation
    elif source_model == "sd15":
        pipe = StableDiffusionPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            torch_dtype=torch.float16, safety_checker=None,
        ).to(device)
        gen_kwargs = dict(num_inference_steps=30, guidance_scale=7.5,
                          height=512, width=512)
    else:
        raise ValueError(f"Unknown source_model")
    pipe.set_progress_bar_config(disable=True)

    # Generate images
    print(f"  Generating {n_images} images...")
    for i in tqdm(range(n_images)):
        out_path = gen_dir / f"{i:05d}.png"
        if out_path.exists():
            continue
        image = pipe(prompt=PROMPTS[i % len(PROMPTS)], **gen_kwargs).images[0]
        # resize for common comparison.
        image.resize((256, 256)).save(out_path)

    del pipe
    torch.cuda.empty_cache()
    print(f"  Images generated and saved to: {gen_dir}")
    return gen_dir