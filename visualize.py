"""
Saves a grid of input / prediction / ground-truth overlays for a handful
of held-out test slices -- the qualitative evidence that's usually more
convincing than any single number.

Usage:
    python visualize.py --name gcon_run1 --num-samples 6
    python visualize.py --name agcon_run1 --use-ava True --mhcgat True --branch-specific True
"""
import os
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch

from dataset.Dataset import Dataset
from model import unet
from model.layer import get_norm_layer, str2bool

arch_names = list(unet.__dict__.keys())

# Must match OUTPUT_DIR in train.py so the same splits.json/checkpoints/logs are found.
DEFAULT_OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN\gcon_fixed\models"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--arch', default='model', choices=arch_names)
    p.add_argument('--width', default=64, type=int)
    p.add_argument('--norm-layer', default='group')
    p.add_argument('--num-samples', default=6, type=int)
    p.add_argument('--seed', default=0, type=int)

    p.add_argument('--use-ava', default=False, type=str2bool)
    p.add_argument('--v-min', default=4, type=int)
    p.add_argument('--v-max', default=8, type=int)
    p.add_argument('--mhcgat', default=False, type=str2bool)
    p.add_argument('--num-heads', default=4, type=int)
    p.add_argument('--branch-specific', default=False, type=str2bool)

    p.add_argument('--save', default=None, help='defaults to <output-dir>/<name>/qualitative_examples.png')
    return p.parse_args()


def overlay(image_slice: np.ndarray, mask: np.ndarray, color) -> np.ndarray:
    """image_slice: (H,W) grayscale in [0,1]; mask: (H,W) binary; returns (H,W,3) RGB."""
    rgb = np.stack([image_slice] * 3, axis=-1)
    alpha = 0.4
    for c in range(3):
        rgb[..., c] = np.where(mask, (1 - alpha) * rgb[..., c] + alpha * color[c], rgb[..., c])
    return np.clip(rgb, 0, 1)


def main():
    args = parse_args()
    checkpoint = args.checkpoint or os.path.join(args.output_dir, args.name, 'model_best.pth')
    save_path = args.save or os.path.join(args.output_dir, args.name, 'qualitative_examples.png')

    splits_path = os.path.join(args.output_dir, 'splits.json')
    with open(splits_path, 'r') as f:
        splits = json.load(f)
    test_img_paths, test_mask_paths = splits['test_img'], splits['test_mask']

    rng = np.random.default_rng(args.seed)
    n = min(args.num_samples, len(test_img_paths))
    idx = rng.choice(len(test_img_paths), size=n, replace=False)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu")

    class DummyArgs:
        pass
    dataset = Dataset(DummyArgs(), [test_img_paths[i] for i in idx],
                       [test_mask_paths[i] for i in idx], aug=False)

    model_maker = getattr(unet, args.arch)
    model = model_maker(
        4, 3, width=args.width, norm_layer=get_norm_layer(args.norm_layer),
        use_ava=args.use_ava, v_min=args.v_min, v_max=args.v_max,
        mhcgat=args.mhcgat, num_heads=args.num_heads, branch_specific=args.branch_specific)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device).eval()

    # WT=red, TC=green, ET=blue -- chosen purely for visual separability,
    # not tied to any clinical color convention.
    colors = {'WT': (1, 0, 0), 'TC': (0, 1, 0), 'ET': (0, 0, 1)}
    class_names = ['WT', 'TC', 'ET']

    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    with torch.no_grad():
        for row, (img, mask) in enumerate(dataset):
            img = torch.from_numpy(img) if isinstance(img, np.ndarray) else img
            mask = torch.from_numpy(mask) if isinstance(mask, np.ndarray) else mask
            input_ = img.unsqueeze(0).to(device)
            if args.use_ava:
                region, out_contour, out_region, c_pred = model(input_)
            else:
                region, out_contour, out_region = model(input_)
            pred = (torch.sigmoid(region).cpu().numpy()[0] > 0.5)  # (3,H,W)

            # Display channel: T1ce (index 2 per processing.py's stacking order) as grayscale base.
            base = img.numpy()[2]
            base = (base - base.min()) / (base.max() - base.min() + 1e-6)

            gt_np = mask.numpy() > 0.5  # (3,H,W)

            axes[row, 0].imshow(base, cmap='gray')
            axes[row, 0].set_title('Input (T1ce)' if row == 0 else '')
            axes[row, 0].axis('off')

            gt_overlay = base.copy()
            gt_rgb = np.stack([gt_overlay] * 3, axis=-1)
            for ci, cname in enumerate(class_names):
                gt_rgb_masked = overlay(gt_overlay, gt_np[ci], colors[cname])
                gt_rgb = np.where(gt_np[ci][..., None], gt_rgb_masked, gt_rgb)
            axes[row, 1].imshow(gt_rgb)
            axes[row, 1].set_title('Ground truth' if row == 0 else '')
            axes[row, 1].axis('off')

            pred_overlay = base.copy()
            pred_rgb = np.stack([pred_overlay] * 3, axis=-1)
            for ci, cname in enumerate(class_names):
                pred_rgb_masked = overlay(pred_overlay, pred[ci], colors[cname])
                pred_rgb = np.where(pred[ci][..., None], pred_rgb_masked, pred_rgb)
            axes[row, 2].imshow(pred_rgb)
            axes[row, 2].set_title('Prediction' if row == 0 else '')
            axes[row, 2].axis('off')

    legend_text = "  ".join(f"{c}={colors[c]}" for c in class_names)
    fig.suptitle(f"{args.name} -- qualitative examples ({legend_text})", fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    print(f"Saved: {save_path}")


if __name__ == '__main__':
    main()
