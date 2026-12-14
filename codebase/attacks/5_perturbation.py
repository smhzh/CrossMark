from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from sd35_pipeline_utils import (
    FPR_TARGETS,
    compute_auc,
    inject_perturbation,
    list_images,
    load_image,
    load_img2img_pipe,
    lpips_distance,
    make_perturbation,
    psnr,
    regenerate,
    save_image,
    score_image,
    ssim,
    tpr_at_fpr,
)


def stage5_perturbation(gen_dir, intersection_mask, attack_models,
                         strengths, pert_strength, out_dir, device):
    """Embed perturbation, regenerate, detect, compute AUC + TPR@FPR."""
    images = list_images(gen_dir)

    print(f"\n  Intersection mask: {intersection_mask.sum()} coefficients")
    pattern = make_perturbation(intersection_mask, seed=42, strength=pert_strength)

    clean_dir = out_dir / "clean"
    pert_dir = out_dir / "perturbed"
    clean_dir.mkdir(exist_ok=True)
    pert_dir.mkdir(exist_ok=True)

    print(f"  Embedding perturbations + measuring image quality...")
    quality = {"psnr": [], "ssim": [], "lpips": []}
    for img_path in tqdm(images):
        c_out = clean_dir / img_path.name
        p_out = pert_dir / img_path.name
        img = load_image(img_path)
        if not c_out.exists():
            save_image(img, c_out)
        if not p_out.exists():
            pert = inject_perturbation(img, pattern)
            save_image(pert, p_out)
        else:
            pert = load_image(p_out)
        quality["psnr"].append(psnr(img, pert))
        quality["ssim"].append(ssim(img, pert))
        quality["lpips"].append(lpips_distance(img, pert, device))

    quality_mean = {k: (float(np.nanmean(v)) if len(v) else float("nan"))
                    for k, v in quality.items()}
    print(f"  Image quality (watermarked vs original): PSNR {quality_mean['psnr']:.2f} dB | SSIM {quality_mean['ssim']:.4f} | LPIPS {quality_mean['lpips']:.4f}")

    sc_base = [score_image(load_image(p), pattern, intersection_mask)
               for p in list_images(clean_dir)]
    sp_base = [score_image(load_image(p), pattern, intersection_mask)
               for p in list_images(pert_dir)]
    baseline_auc = compute_auc(sc_base, sp_base)
    baseline_tpr = {f: tpr_at_fpr(sc_base, sp_base, f) for f in FPR_TARGETS}
    print(f"  Baseline AUC: {baseline_auc:.3f} | TPR@1%FPR: {baseline_tpr[0.01]:.3f} | TPR@0.1%FPR: {baseline_tpr[0.001]:.3f}")

    results = {}
    for model_name in attack_models:
        results[model_name] = {}
        print(f"\n  Attack: {model_name}")
        pipe = load_img2img_pipe(model_name, device)

        for strength in strengths:
            rc_dir = out_dir / f"regen_clean_{model_name}_{int(strength*100):03d}"
            rp_dir = out_dir / f"regen_pert_{model_name}_{int(strength*100):03d}"
            rc_dir.mkdir(exist_ok=True)
            rp_dir.mkdir(exist_ok=True)

            scores_c, scores_p = [], []

            for img_path in tqdm(list_images(clean_dir), desc=f"    clean@{strength:.0%}", leave=False):
                out_path = rc_dir / img_path.name
                if not out_path.exists():
                    regen = regenerate(img_path, model_name, strength, pipe)
                    save_image(regen, out_path)
                scores_c.append(score_image(load_image(out_path), pattern, intersection_mask))

            for img_path in tqdm(list_images(pert_dir), desc=f"    pert@{strength:.0%}", leave=False):
                out_path = rp_dir / img_path.name
                if not out_path.exists():
                    regen = regenerate(img_path, model_name, strength, pipe)
                    save_image(regen, out_path)
                scores_p.append(score_image(load_image(out_path), pattern, intersection_mask))

            auc = compute_auc(scores_c, scores_p)
            tprs = {f: tpr_at_fpr(scores_c, scores_p, f) for f in FPR_TARGETS}
            results[model_name][strength] = {"auc": auc, "tpr@0.01": tprs[0.01], "tpr@0.001": tprs[0.001]}
            print(f"    {model_name} @ {strength:.0%}  AUC={auc:.3f}  TPR@1%={tprs[0.01]:.3f}  TPR@0.1%={tprs[0.001]:.3f}")

        del pipe
        torch.cuda.empty_cache()

    return results, baseline_auc, baseline_tpr, quality_mean