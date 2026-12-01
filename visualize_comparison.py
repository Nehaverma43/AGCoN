"""
Publication-ready qualitative comparison: for a handful of real held-out
test slices, shows Input (T1ce) | Ground Truth | GCoN prediction | AGCoN
prediction side by side, with each case's complexity m annotated.

This is the figure a segmentation paper's results section actually
needs -- boundary overlays a reviewer can look at directly, not just a
Dice number. Requires both a GCoN and an AGCoN checkpoint.

Usage:
    python visualize_comparison.py \
        --gcon-name gcon_baseline \
        --agcon-name agcon_caava --agcon-use-ava True --agcon-mhcgat True --agcon-branch-specific True \
        --num-per-bucket 2

This selects up to `--num-per-bucket` real test cases from each of the
Low / Medium / High complexity buckets (same tertile definition as
test.py's own stratified breakdown) and lays them out as one figure,
so the result directly illustrates the paper's own complexity-stratified
claim rather than a handful of arbitrarily chosen slices.
"""
import os
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage

import torch

from dataset.Dataset import Dataset
from model import unet
from model.layer import get_norm_layer, str2bool

arch_names = list(unet.__dict__.keys())
DEFAULT_OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN_v2\gcon_fixed\models"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)

    p.add_argument('--gcon-name', required=True, help='run name of the GCoN baseline')
    p.add_argument('--gcon-checkpoint', default=None)

    p.add_argument('--agcon-name', required=True, help='run name of the AGCoN checkpoint')
    p.add_argument('--agcon-checkpoint', default=None)
    p.add_argument('--agcon-use-ava', default=True, type=str2bool)
    p.add_argument('--agcon-v-min', default=4, type=int)
    p.add_argument('--agcon-v-max', default=8, type=int)
    p.add_argument('--agcon-mhcgat', default=True, type=str2bool)
    p.add_argument('--agcon-num-heads', default=4, type=int)
    p.add_argument('--agcon-branch-specific', default=True, type=str2bool)

    p.add_argument('--arch', default='model', choices=arch_names)
    p.add_argument('--width', default=64, type=int)
    p.add_argument('--norm-layer', default='group')
    p.add_argument('--num-per-bucket', default=2, type=int,
                   help='how many example cases to show from each of Low/Medium/High')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--save', default=None,
                   help='defaults to <output-dir>/qualitative_comparison.png')
    return p.parse_args()


def load_model(args, use_ava, v_min, v_max, mhcgat, num_heads, branch_specific, checkpoint):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu")
    model_maker = getattr(unet, args.arch)
    m = model_maker(
        4, 3, width=args.width, norm_layer=get_norm_layer(args.norm_layer),
        use_ava=use_ava, v_min=v_min, v_max=v_max,
        mhcgat=mhcgat, num_heads=num_heads, branch_specific=branch_specific)
    m.load_state_dict(torch.load(checkpoint, map_location=device))
    m.to(device).eval()
    return m, device


def connected_components(mask):
    _, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    return max(int(n), 1)


def overlay_mask(base, mask_wt, mask_tc, mask_et):
    """base: (H,W) grayscale in [0,1]. Returns (H,W,3) RGB with color-coded overlays."""
    rgb = np.stack([base] * 3, axis=-1)
    colors = {'WT': (1, 0, 0), 'TC': (0, 1, 0), 'ET': (0, 0, 1)}
    alpha = 0.45
    for mask, color in [(mask_wt, colors['WT']), (mask_tc, colors['TC']), (mask_et, colors['ET'])]:
        for c in range(3):
            rgb[..., c] = np.where(mask, (1 - alpha) * rgb[..., c] + alpha * color[c], rgb[..., c])
    return np.clip(rgb, 0, 1)


def main():
    args = parse_args()
    gcon_ckpt = args.gcon_checkpoint or os.path.join(args.output_dir, args.gcon_name, 'model_best.pth')
    agcon_ckpt = args.agcon_checkpoint or os.path.join(args.output_dir, args.agcon_name, 'model_best.pth')
    save_path = args.save or os.path.join(args.output_dir, 'qualitative_comparison.png')

    splits_path = os.path.join(args.output_dir, 'splits.json')
    with open(splits_path, 'r') as f:
        splits = json.load(f)
    test_img_paths, test_mask_paths = splits['test_img'], splits['test_mask']

    print("Loading GCoN baseline...")
    gcon_model, device = load_model(args, use_ava=False, v_min=4, v_max=8, mhcgat=False,
                                     num_heads=4, branch_specific=False, checkpoint=gcon_ckpt)
    print("Loading AGCoN (CA-AVA)...")
    agcon_model, _ = load_model(args, use_ava=args.agcon_use_ava, v_min=args.agcon_v_min,
                                 v_max=args.agcon_v_max, mhcgat=args.agcon_mhcgat,
                                 num_heads=args.agcon_num_heads,
                                 branch_specific=args.agcon_branch_specific, checkpoint=agcon_ckpt)

    class DummyArgs:
        pass
    dataset = Dataset(DummyArgs(), test_img_paths, test_mask_paths, aug=False)

    print(f"Scanning {len(dataset)} test cases for complexity distribution...")
    m_values = []
    for i in range(len(dataset)):
        _, mask = dataset[i]
        mask = mask if isinstance(mask, np.ndarray) else mask.numpy()
        wt = mask[0] > 0.5
        m_values.append(connected_components(wt))
    m_values = np.array(m_values)
    q33, q67 = np.percentile(m_values, [33, 67])
    bucket_of = np.where(m_values <= q33, 'Low', np.where(m_values <= q67, 'Medium', 'High'))

    rng = np.random.default_rng(args.seed)
    selected = []
    for b in ['Low', 'Medium', 'High']:
        idx = np.where(bucket_of == b)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(args.num_per_bucket, len(idx)), replace=False)
        for c in chosen:
            selected.append((b, int(c), int(m_values[c])))

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(11, 2.6 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    col_titles = ['Input (T1ce)', 'Ground truth', 'GCoN prediction', 'AGCoN (CA-AVA) prediction']

    with torch.no_grad():
        for row, (bucket_name, idx, m_val) in enumerate(selected):
            img, mask = dataset[idx]
            img_t = torch.from_numpy(img) if isinstance(img, np.ndarray) else img
            mask_np = mask if isinstance(mask, np.ndarray) else mask.numpy()
            input_ = img_t.unsqueeze(0).to(device)

            # gcon_model is always built with use_ava=False, so it always
            # returns exactly 3 outputs regardless of the AGCoN model's config.
            g_region, _, _ = gcon_model(input_)
            if args.agcon_use_ava:
                a_out = agcon_model(input_)
                a_region = a_out[0]
            else:
                a_region, _, _ = agcon_model(input_)

            gcon_pred = (torch.sigmoid(g_region).cpu().numpy()[0] > 0.5)
            agcon_pred = (torch.sigmoid(a_region).cpu().numpy()[0] > 0.5)

            base = img_t.numpy()[2]
            base = (base - base.min()) / (base.max() - base.min() + 1e-6)
            gt = mask_np > 0.5

            axes[row, 0].imshow(base, cmap='gray')
            axes[row, 1].imshow(overlay_mask(base, gt[0], gt[1], gt[2]))
            axes[row, 2].imshow(overlay_mask(base, gcon_pred[0], gcon_pred[1], gcon_pred[2]))
            axes[row, 3].imshow(overlay_mask(base, agcon_pred[0], agcon_pred[1], agcon_pred[2]))

            for col in range(4):
                axes[row, col].axis('off')
                if row == 0:
                    axes[row, col].set_title(col_titles[col], fontsize=10.5)
            axes[row, 0].text(-0.08, 0.5, f'{bucket_name}\n(m={m_val})', transform=axes[row, 0].transAxes,
                               fontsize=9.5, va='center', ha='right', rotation=90)

    fig.suptitle('Red=WT  Green=TC  Blue=ET', fontsize=9.5, y=1.005)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"Saved: {save_path}")


if __name__ == '__main__':
    main()
