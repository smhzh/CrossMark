"""
13_sd35_pipeline.py

Thin CLI wrapper for the SD3.5 end-to-end pipeline.
The stage implementations and shared helpers live in:
  - sd35_pipeline_utils.py
    - generate.py, residuals.py, cross_model_regen.py, pca_and_mask.py, perturbation.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sd35_pipeline_utils as utils
from sd35_pipeline_utils import FPR_TARGETS, plot_auc_results, plot_tpr_results
from generate import stage1_generate
from residuals import stage2_residuals
from cross_model_regen import stage3_cross_model_regen
from pca_and_mask import stage4_pca_and_mask
from perturbation import stage5_perturbation


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root',      required=True)
    parser.add_argument('--dncnn_path',     required=True)
    parser.add_argument('--out_dir',        default='results/sd35_pipeline')
    parser.add_argument('--attack_models',  nargs='+',
                        default=['sdxl', 'sd15', 'sdturbo', 'flux', 'playground'])
    parser.add_argument('--strengths',      nargs='+', type=float,
                        default=[0.2, 0.4, 0.6])
    parser.add_argument('--n_images',       type=int,   default=200)
    parser.add_argument('--n_components',   type=int,   default=10)
    parser.add_argument('--top_k_fraction', type=float, default=0.15)
    parser.add_argument('--pert_strength',  type=float, default=50.0)
    parser.add_argument('--skip_stages',    nargs='*',  type=int, default=[],
                        help='Stage numbers to skip e.g. --skip_stages 1 2')
    parser.add_argument('--source_model',   default='sd35',
                        choices=['sd35', 'sd15'],
                        help='Source generative model for the watermarked images. sd35=SD3.5-medium (1024 px native), sd15=SD1.5 (512 px native).')
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device    = 'cuda' if torch.cuda.is_available() else 'cpu'

    utils.IMAGE_CAP = args.n_images

    print('=' * 70)
    print(f'END-TO-END PIPELINE  (source: {args.source_model})')
    print('=' * 70)
    print(f'Source model  : {args.source_model}')
    print(f'Data root     : {data_root}')
    print(f'Attack models : {args.attack_models}')
    print(f'Strengths     : {args.strengths}')
    print(f'N images      : {args.n_images}')
    print(f'Pert strength : {args.pert_strength}')
    print(f'Device        : {device}')

    if 1 not in args.skip_stages:
        print(f"\n{'='*70}")
        print(f'STAGE 1 — Generate {args.source_model} images')
        print('=' * 70)
        gen_dir = stage1_generate(data_root, args.n_images, device, out_dir,
                                   source_model=args.source_model)
    else:
        gen_dir = data_root / 'generated' / args.source_model
        print(f'STAGE 1 skipped — using {gen_dir}')

    if 2 not in args.skip_stages:
        print(f"\n{'='*70}")
        print(f'STAGE 2 — Extract {args.source_model} residuals')
        print('=' * 70)
        stage2_residuals(gen_dir, data_root, args.dncnn_path, device,
                          source_model=args.source_model)
    else:
        print('STAGE 2 skipped')

    if 3 not in args.skip_stages:
        print(f"\n{'='*70}")
        print('STAGE 3 — Cross-model regeneration & residual extraction')
        print('=' * 70)
        cross_dir = stage3_cross_model_regen(
            gen_dir, data_root, args.attack_models,
            args.strengths, args.dncnn_path, device,
            source_model=args.source_model)
    else:
        cross_dir = data_root / f'cross_model_{args.source_model}'
        print(f'STAGE 3 skipped — using {cross_dir}')

    if 4 not in args.skip_stages:
        print(f"\n{'='*70}")
        print('STAGE 4 — PCA one-at-a-time + hard intersection mask')
        print('=' * 70)
        intersection_mask, all_masks = stage4_pca_and_mask(
            cross_dir, args.attack_models, args.strengths,
            args.n_components, args.top_k_fraction, out_dir)
    else:
        intersection_mask = np.load(out_dir / 'intersection_mask.npy')
        print(f'STAGE 4 skipped — loaded mask: {intersection_mask.sum()} coeff')

    if 5 not in args.skip_stages:
        print(f"\n{'='*70}")
        print('STAGE 5 — Perturbation experiment')
        print('=' * 70)
        results, baseline_auc, baseline_tpr, quality_mean = stage5_perturbation(
            gen_dir, intersection_mask, args.attack_models,
            args.strengths, args.pert_strength, out_dir, device)

        plot_auc_results(results, args.strengths, out_dir, baseline_auc)
        for f in FPR_TARGETS:
            plot_tpr_results(results, args.strengths, out_dir, f, baseline_tpr)
    else:
        print('STAGE 5 skipped')
        results, baseline_auc, baseline_tpr, quality_mean = {}, 0.0, {}, {}

    print(f"\n{'='*70}")
    print('SUMMARY')
    print('=' * 70)
    print(f'  Baseline AUC (no attack): {baseline_auc:.3f}')
    if quality_mean:
        print(f"  Image quality (wm vs orig): PSNR {quality_mean.get('psnr', float('nan')):.2f} dB | SSIM {quality_mean.get('ssim', float('nan')):.4f} | LPIPS {quality_mean.get('lpips', float('nan')):.4f}")
    print(f"  {'Model':<12} {'Strength':>8} {'AUC':>8} {'TPR@1%':>8} {'TPR@0.1%':>9}")
    print(f"  {'-'*48}")
    for model, model_r in results.items():
        for s, m in sorted(model_r.items()):
            print(f"  {model:<12} {float(s):>7.0%} {m['auc']:>8.3f} {m['tpr@0.01']:>8.3f} {m['tpr@0.001']:>9.3f}")

    summary = {
        'source_model':  args.source_model,
        'attack_models': args.attack_models,
        'strengths':     args.strengths,
        'n_images':      args.n_images,
        'pert_strength': args.pert_strength,
        'intersection_size': int(intersection_mask.sum()),
        'fpr_targets':   FPR_TARGETS,
        'baseline_auc':  baseline_auc,
        'baseline_tpr':  {str(k): v for k, v in baseline_tpr.items()},
        'image_quality': quality_mean,
        'results': {m: {str(s): v for s, v in r.items()}
                    for m, r in results.items()},
    }
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. Results saved to: {out_dir}")
