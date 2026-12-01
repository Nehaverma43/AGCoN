"""
Per-patient (volumetric, 3D) evaluation of a trained GCoN/AGCoN checkpoint.

Slices of each test patient are stacked back into a 160x160xZ volume and
Dice / HD95 are computed in 3D per patient, then averaged over patients.

Requirements
  * The checkpoint must have been trained with a PATIENT-LEVEL split
    (dataset/splits_patient.py). The script refuses to run otherwise, because
    on a slice-level split the test patients' other slices were seen in training.

Usage (flags must match how the checkpoint was trained), from the gcon_fixed folder:
    python test_volumetric.py --name gcon_baseline_pt
    python test_volumetric.py --name caava_pt --use-ava True --mhcgat True --branch-specific True

Conventions (documented so the paper can state them)
  * Voxel spacing is taken as 1 mm isotropic (the preprocessing does not store spacing).
  * processing.py keeps only slices whose ground truth is non-empty, so the volume
    covers tumour-bearing slices only; missing slices are treated as empty in both
    prediction and ground truth. This is NOT identical to the official full-volume
    BraTS evaluation and should be described as such.
  * Class empty in both masks: Dice = 1, HD95 = 0. Empty in exactly one: Dice = 0,
    HD95 = 373.13 mm (the BraTS challenge penalty).
"""
import os
import json
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from dataset.Dataset import Dataset
from model import unet
from model.layer import get_norm_layer, str2bool

DEFAULT_OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN\gcon_fixed\models"
BRATS_PENALTY = 373.13
CLASSES = ['WT', 'TC', 'ET']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--splits-file', default='splits_patient.json')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--arch', default='model', choices=list(unet.__dict__.keys()))
    p.add_argument('--width', default=64, type=int)
    p.add_argument('--norm-layer', default='group')
    p.add_argument('--batch-size', default=4, type=int)
    p.add_argument('--use-ava', default=False, type=str2bool)
    p.add_argument('--v-min', default=4, type=int)
    p.add_argument('--v-max', default=8, type=int)
    p.add_argument('--mhcgat', default=False, type=str2bool)
    p.add_argument('--num-heads', default=4, type=int)
    p.add_argument('--branch-specific', default=False, type=str2bool)
    p.add_argument('--save-csv', default=None)
    return p.parse_args()


def patient_and_slice(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    pid, idx = stem.rsplit('_', 1)
    return pid, int(idx)


def dice_3d(pred, gt):
    if not pred.any() and not gt.any():
        return 1.0
    return float(2.0 * (pred & gt).sum() / (pred.sum() + gt.sum()))


def hd95_3d(pred, gt):
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return BRATS_PENALTY
    ps = pred & ~ndimage.binary_erosion(pred)
    gs = gt & ~ndimage.binary_erosion(gt)
    d_to_gt = ndimage.distance_transform_edt(~gs)[ps]
    d_to_pred = ndimage.distance_transform_edt(~ps)[gs]
    return float(np.percentile(np.concatenate([d_to_gt, d_to_pred]), 95))


def main():
    a = parse_args()
    ckpt = a.checkpoint or os.path.join(a.output_dir, a.name, 'model_best.pth')
    save_csv = a.save_csv or os.path.join(a.output_dir, a.name, 'test_results_volumetric.csv')

    with open(os.path.join(a.output_dir, a.splits_file)) as f:
        sp = json.load(f)
    if sp.get('level') != 'patient':
        raise RuntimeError(f"{a.splits_file} is not a patient-level split; refusing to run.")
    train_pids = {patient_and_slice(p)[0] for p in sp['train_img'] + sp['val_img']}
    test_pids = {patient_and_slice(p)[0] for p in sp['test_img']}
    assert not (train_pids & test_pids), "Patient overlap between train/val and test!"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = Dataset(type('A', (), {})(), sp['test_img'], sp['test_mask'], aug=False)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False)

    model = getattr(unet, a.arch)(
        4, 3, width=a.width, norm_layer=get_norm_layer(a.norm_layer),
        use_ava=a.use_ava, v_min=a.v_min, v_max=a.v_max,
        mhcgat=a.mhcgat, num_heads=a.num_heads, branch_specific=a.branch_specific)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()

    preds, gts, keys = [], [], []
    with torch.no_grad():
        for x, y in tqdm(loader):
            out = model(x.to(device))
            region = out[0]
            preds.append((torch.sigmoid(region).cpu().numpy() > 0.5))
            gts.append(y.numpy() > 0.5)
    preds = np.concatenate(preds); gts = np.concatenate(gts)
    keys = [patient_and_slice(p) for p in sp['test_img']]

    vols = defaultdict(list)
    for i, (pid, z) in enumerate(keys):
        vols[pid].append((z, i))

    rows = []
    for pid, items in vols.items():
        zmax = max(z for z, _ in items) + 1
        P = np.zeros((3, zmax, 160, 160), bool); G = np.zeros_like(P)
        for z, i in items:
            P[:, z] = preds[i]; G[:, z] = gts[i]
        row = {'patient': pid, 'n_slices': len(items)}
        for ci, c in enumerate(CLASSES):
            row[f'dice_{c}'] = dice_3d(P[ci], G[ci])
            row[f'hd95_{c}'] = hd95_3d(P[ci], G[ci])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(save_csv, index=False)
    print(f"\n{len(df)} test patients (3D, per-patient mean)")
    for c in CLASSES:
        print(f"  {c}: Dice = {df[f'dice_{c}'].mean() * 100:.2f}   HD95 = {df[f'hd95_{c}'].mean():.3f}")
    print(f"  Avg Dice = {df[[f'dice_{c}' for c in CLASSES]].values.mean() * 100:.2f}   "
          f"Avg HD95 = {df[[f'hd95_{c}' for c in CLASSES]].values.mean():.3f}")
    print(f"Saved: {save_csv}")


if __name__ == '__main__':
    main()