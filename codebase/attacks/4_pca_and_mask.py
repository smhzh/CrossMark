## 4_pca_and_mask.py
## Purpose:
## This is the fourth stage of the process.
## Perform PCA on residuals and create masks.

from __future__ import annotations
import numpy as np
import torch
from sd35_pipeline_utils import build_importance_mask, plot_masks, run_pca


def stage4_pca_and_mask(cross_dir, attack_models, strengths,
                         source_model, n_components, top_k_fraction, out_dir):
    """Run PCA on each combination, find hard intersection."""
    h = w = 256
    combos = [(m, s) for m in attack_models for s in strengths]
    all_masks = {}

    for model, strength in combos:
        label = f"{source_model}→{model}@{strength:.0%}"
        resid_dir = cross_dir / f"residuals_{model}_{int(strength*100):03d}"
        files = sorted(resid_dir.glob("*.pt"))

        if not files:
            raise FileNotFoundError(
                f"No residuals found in {resid_dir}"
            )

        print(f"  PCA: {label} ({len(files)} residuals)")
        features = []
        for f in files:
            residual = torch.load(f, map_location="cpu").numpy()
            gray = residual.mean(axis=0)

            spectrum = np.fft.fftshift(np.fft.fft2(gray))
            features.append(np.log(np.abs(spectrum) + 1e-8).ravel())

        X = np.stack(features, axis=0)
        pca, _ = run_pca(X, n_components)
        imp_map, mask = build_importance_mask(pca, n_components, h, w, top_k_fraction)

        evr = pca.explained_variance_ratio_
        print(f"    PC1={evr[0]*100:.1f}%  total={evr.sum()*100:.1f}%  mask={mask.sum()} coeff")

        all_masks[label] = {"importance_map": imp_map, "mask": mask}
        np.save(out_dir / f"mask_{model}_{int(strength*100):03d}.npy", mask)

    n = len(all_masks)
    if n == 0:
        raise RuntimeError("No (model, strength) combinations produced residuals — "
                            "cannot build an intersection mask.")
    vote = np.zeros((h, w), dtype=int)
    for d in all_masks.values():
        vote += d["mask"].astype(int)

    intersection = (vote == n)
    if not intersection.any():
        raise ValueError("The intersection mask is empty")
    np.save(out_dir / "intersection_mask.npy", intersection)
    np.save(out_dir / "vote_map.npy", vote)

    print(f"\n  Hard intersection: {intersection.sum()} coefficients (selected by all {n} combinations)")

    plot_masks(all_masks, vote, intersection, out_dir)
    return intersection, all_masks