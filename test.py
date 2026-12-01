"""
Evaluate a trained GCoN/AGCoN checkpoint on the held-out test split.

Usage (matches the flags you trained with):
    python test.py --name gcon_baseline_pt
    python test.py --name caava_pt --use-ava True --mhcgat True --branch-specific True

By default this loads models/<name>/model_best.pth and models/splits_patient.json
(the patient-level split cached by train.py), so it evaluates on patients that never
influenced training or early-stopping/checkpoint selection.
"""
import os
import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from dataset.Dataset import Dataset
from model import unet
from model.layer import get_norm_layer, str2bool

arch_names = list(unet.__dict__.keys())

# Must match OUTPUT_DIR in train.py so the same split/checkpoints are found.
DEFAULT_OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN\gcon_fixed\models"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True, help='run name used in train.py (models/<name>/)')
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--checkpoint', default=None,
                   help='defaults to <output-dir>/<name>/model_best.pth')
    p.add_argument('--arch', default='model', choices=arch_names)
    p.add_argument('--width', default=64, type=int)
    p.add_argument('--norm-layer', default='group')
    p.add_argument('--batch-size', default=4, type=int)

    # Must match how the checkpoint was trained.
    p.add_argument('--use-ava', default=False, type=str2bool)
    p.add_argument('--v-min', default=4, type=int)
    p.add_argument('--v-max', default=8, type=int)
    p.add_argument('--ava-mode', default='ava',
                   choices=['ava', 'fixed', 'average', 'random', 'oracle'])
    p.add_argument('--mhcgat', default=False, type=str2bool)
    p.add_argument('--num-heads', default=4, type=int)
    p.add_argument('--branch-specific', default=False, type=str2bool)
    p.add_argument('--cc-min', default=1.0, type=float)
    p.add_argument('--cc-max', default=8.0, type=float)

    p.add_argument('--splits-file', default='splits_patient.json',
                   help='split cached by train.py (patient-level by default)')
    p.add_argument('--save-csv', default=None, help='defaults to <output-dir>/<name>/test_results.csv')
    return p.parse_args()


def dice_per_class(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-5) -> float:
    inter = (pred_bin & gt_bin).sum()
    return float((2 * inter + eps) / (pred_bin.sum() + gt_bin.sum() + eps))


def hd95(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    if pred_bin.sum() == 0 and gt_bin.sum() == 0:
        return 0.0
    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return float(np.sqrt(pred_bin.shape[0] ** 2 + pred_bin.shape[1] ** 2))
    dt_gt = ndimage.distance_transform_edt(~gt_bin)
    dt_pred = ndimage.distance_transform_edt(~pred_bin)
    pred_boundary = pred_bin & ~ndimage.binary_erosion(pred_bin)
    gt_boundary = gt_bin & ~ndimage.binary_erosion(gt_bin)
    d1 = dt_gt[pred_boundary] if pred_boundary.any() else np.array([0.0])
    d2 = dt_pred[gt_boundary] if gt_boundary.any() else np.array([0.0])
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def connected_components(mask: np.ndarray) -> int:
    _, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    return max(int(n), 1)


def main():
    args = parse_args()
    checkpoint = args.checkpoint or os.path.join(args.output_dir, args.name, 'model_best.pth')
    save_csv = args.save_csv or os.path.join(args.output_dir, args.name, 'test_results.csv')

    splits_path = os.path.join(args.output_dir, args.splits_file)
    if not os.path.exists(splits_path):
        raise RuntimeError(
            f"No split file found at {splits_path}. Run train.py at least once first "
            "(it creates and caches the train/val/test split test.py needs)."
        )
    with open(splits_path, 'r') as f:
        splits = json.load(f)
    if splits.get('level') != 'patient':
        print("WARNING: this split is not patient-level; test slices may share patients "
              "with training slices, so the results can be optimistic.")
    test_img_paths, test_mask_paths = splits['test_img'], splits['test_mask']
    print(f"Evaluating on {len(test_img_paths)} held-out test slices "
          f"(never used for training or checkpoint selection).")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu")
    print("Using device:", device)

    class DummyArgs:
        pass
    dummy = DummyArgs()
    test_dataset = Dataset(dummy, test_img_paths, test_mask_paths, aug=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model_maker = getattr(unet, args.arch)
    model = model_maker(
        4, 3, width=args.width, norm_layer=get_norm_layer(args.norm_layer),
        use_ava=args.use_ava, v_min=args.v_min, v_max=args.v_max,
        mhcgat=args.mhcgat, num_heads=args.num_heads, branch_specific=args.branch_specific)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {checkpoint}")

    class_names = ['WT', 'TC', 'ET']  # matches dataset/Dataset.py channel order
    rows = []

    with torch.no_grad():
        for input_, target in tqdm(test_loader, total=len(test_loader)):
            input_ = input_.to(device)
            target_np = target.numpy()  # (B, 3, H, W)

            if args.use_ava:
                from model.ava import (fixed_vmax_mask, random_allocation_mask,
                                        oracle_vertex_budget, build_vertex_mask)
                override_mask = None
                if args.ava_mode == 'fixed':
                    override_mask = fixed_vmax_mask(input_.size(0), args.v_max, device)
                elif args.ava_mode == 'random':
                    override_mask = random_allocation_mask(input_.size(0), args.v_min, args.v_max, device)
                elif args.ava_mode == 'oracle':
                    wt_mask = target[:, 0].to(device)
                    v = oracle_vertex_budget(wt_mask, args.v_min, args.v_max, args.cc_min, args.cc_max)
                    override_mask = build_vertex_mask(v, args.v_max)
                region, out_contour, out_region, c_pred = model(input_, vertex_mask=override_mask)
            else:
                region, out_contour, out_region = model(input_)

            pred_np = torch.sigmoid(region).cpu().numpy() > 0.5  # (B, 3, H, W)

            for b in range(pred_np.shape[0]):
                wt_gt = target_np[b, 0] > 0.5
                m = connected_components(wt_gt)
                row = {'m_complexity': m}
                for ci, cname in enumerate(class_names):
                    pred_c = pred_np[b, ci]
                    gt_c = target_np[b, ci] > 0.5
                    row[f'dice_{cname}'] = dice_per_class(pred_c, gt_c)
                    row[f'hd95_{cname}'] = hd95(pred_c, gt_c)
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(save_csv, index=False)

    print("\n=== Overall results (per-class, averaged over all test slices) ===")
    for cname in class_names:
        print(f"  {cname}: Dice = {df[f'dice_{cname}'].mean():.4f}  "
              f"HD95 = {df[f'hd95_{cname}'].mean():.4f}")
    avg_dice = df[[f'dice_{c}' for c in class_names]].values.mean()
    avg_hd95 = df[[f'hd95_{c}' for c in class_names]].values.mean()
    print(f"  Avg Dice = {avg_dice:.4f}   Avg HD95 = {avg_hd95:.4f}")

    if args.use_ava:
        print("\n=== Complexity-stratified breakdown (Section 4.6 protocol) ===")
        q33, q67 = df['m_complexity'].quantile([0.33, 0.67])
        bucket = np.where(df['m_complexity'] <= q33, 'Low',
                           np.where(df['m_complexity'] <= q67, 'Medium', 'High'))
        df['bucket'] = bucket
        for b in ['Low', 'Medium', 'High']:
            sub = df[df['bucket'] == b]
            if len(sub) == 0:
                continue
            avg_d = sub[[f'dice_{c}' for c in class_names]].values.mean()
            avg_h = sub[[f'hd95_{c}' for c in class_names]].values.mean()
            print(f"  {b:7s} (n={len(sub):3d}): Avg Dice = {avg_d:.4f}   Avg HD95 = {avg_h:.4f}")
        df.to_csv(save_csv, index=False)  # re-save with bucket column

    print(f"\nPer-case results saved to: {save_csv}")


if __name__ == '__main__':
    main()