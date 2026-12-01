"""
Evaluate every finished run in the experiment manifest on the validation or the
held-out patient-level test split, with one shared, fixed protocol.

    python evaluate.py --split val
    python evaluate.py --split test --confirm-final      # lockbox: once, at the end

Per run it writes (into the run directory):
    eval_<split>_slices.csv    one row per slice: 2D Dice/HD95 per class, GT complexity,
                               vertex budget actually used (AVA runs)
    eval_<split>_patients.csv  one row per patient: 3D Dice/HD95 per class

Test-split lockbox: the test split may only be evaluated with --confirm-final, and by
default only once every run in the manifest has finished, so that no configuration,
seed or hyper-parameter can be chosen after seeing test numbers. Every test access is
appended to models/TEST_ACCESS_LOG.jsonl.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch.utils.data import DataLoader
from tqdm import tqdm

import experiments as E
from dataset.Dataset import Dataset
from model import unet
from model.ava import vertex_budget_from_c
from model.layer import get_norm_layer

CLASSES = ['WT', 'TC', 'ET']
BRATS_PENALTY = 373.13
STRUCT2D = np.ones((3, 3), dtype=int)


def patient_and_slice(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    pid, idx = stem.rsplit('_', 1)
    return pid, int(idx)


# ---------------- metrics ----------------
def dice(pred, gt):
    """Empty in both -> 1; empty in exactly one -> 0."""
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else float(2.0 * (pred & gt).sum() / s)


def hd95(pred, gt, penalty):
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return penalty
    ps = pred & ~ndimage.binary_erosion(pred)
    gs = gt & ~ndimage.binary_erosion(gt)
    d1 = ndimage.distance_transform_edt(~gs)[ps]
    d2 = ndimage.distance_transform_edt(~ps)[gs]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def n_cc(mask):
    return int(ndimage.label(mask, structure=STRUCT2D)[1])


# ---------------- model ----------------
def build_model(run_path, device):
    a = joblib.load(os.path.join(run_path, 'args.pkl'))
    m = unet.model(4, 3, width=a.width, norm_layer=get_norm_layer(a.norm_layer),
                   use_ava=a.use_ava, v_min=a.v_min, v_max=a.v_max, mhcgat=a.mhcgat,
                   num_heads=a.num_heads, branch_specific=a.branch_specific,
                   ava_variant=getattr(a, 'ava_variant', 'ca'))
    m.load_state_dict(torch.load(os.path.join(run_path, 'model_best.pth'), map_location=device,
                                 weights_only=True))
    return m.to(device).eval(), a


def evaluate_run(run_path, img_paths, mask_paths, device, batch_size):
    model, a = build_model(run_path, device)
    loader = DataLoader(Dataset(None, img_paths, mask_paths), batch_size=batch_size,
                        shuffle=False, num_workers=4)
    preds, gts, vs = [], [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc=os.path.basename(run_path), leave=False):
            out = model(x.to(device))
            preds.append((torch.sigmoid(out[0]) > 0.5).cpu().numpy())
            gts.append(y.numpy() > 0.5)
            if a.use_ava:
                vs.append(vertex_budget_from_c(out[3], a.v_min, a.v_max).cpu().numpy())
            else:
                vs.append(np.full(x.shape[0], a.v_max))
    preds, gts, vs = np.concatenate(preds), np.concatenate(gts), np.concatenate(vs)

    keys = [patient_and_slice(p) for p in img_paths]
    rows = []
    for i, (pid, z) in enumerate(keys):
        cc = [n_cc(gts[i, c]) for c in range(3)]
        r = {'patient': pid, 'slice': z, 'vertices_used': int(vs[i]),
             'cc_WT': cc[0], 'cc_TC': cc[1], 'cc_ET': cc[2], 'cc_max': max(cc)}
        for c, cn in enumerate(CLASSES):
            r[f'gt_{cn}'] = int(gts[i, c].sum())
            r[f'dice_{cn}'] = dice(preds[i, c], gts[i, c])
            r[f'hd95_{cn}'] = hd95(preds[i, c], gts[i, c], penalty=float(np.hypot(160, 160)))
        rows.append(r)
    slices = pd.DataFrame(rows)

    vols = defaultdict(list)
    for i, (pid, z) in enumerate(keys):
        vols[pid].append((z, i))
    prow = []
    for pid, items in vols.items():
        zmax = max(z for z, _ in items) + 1
        P = np.zeros((3, zmax, 160, 160), bool)
        G = np.zeros_like(P)
        for z, i in items:
            P[:, z], G[:, z] = preds[i], gts[i]
        r = {'patient': pid, 'n_slices': len(items)}
        for c, cn in enumerate(CLASSES):
            r[f'dice_{cn}'] = dice(P[c], G[c])
            r[f'hd95_{cn}'] = hd95(P[c], G[c], penalty=BRATS_PENALTY)
        prow.append(r)
    return slices, pd.DataFrame(prow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['val', 'test'], required=True)
    ap.add_argument('--confirm-final', action='store_true',
                    help='required for --split test (lockbox evaluation)')
    ap.add_argument('--allow-partial', action='store_true',
                    help='evaluate test even though some manifest runs are unfinished (logged)')
    ap.add_argument('--force', action='store_true', help='re-evaluate runs that already have results')
    ap.add_argument('--batch-size', type=int, default=16)
    a = ap.parse_args()

    runs = E.all_runs()
    done = [(c, s) for c, s in runs if E.status(E.run_name(c, s)) == 'done']
    missing = [E.run_name(c, s) for c, s in runs if (c, s) not in done]

    if a.split == 'test':
        if not a.confirm_final:
            raise SystemExit('Refusing to touch the test split without --confirm-final.')
        if missing and not a.allow_partial:
            raise SystemExit(f'{len(missing)} manifest runs are unfinished ({", ".join(missing[:6])}...). '
                             'Finish all runs first so test results cannot influence any choice.')
        with open(os.path.join(E.MODELS, 'TEST_ACCESS_LOG.jsonl'), 'a') as f:
            f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                                'runs': [E.run_name(c, s) for c, s in done],
                                'unfinished': missing, 'force': a.force}) + '\n')

    sp = json.load(open(os.path.join(E.MODELS, 'splits_patient.json')))
    assert sp.get('level') == 'patient'
    tr = {patient_and_slice(p)[0] for p in sp['train_img']}
    va = {patient_and_slice(p)[0] for p in sp['val_img']}
    te = {patient_and_slice(p)[0] for p in sp['test_img']}
    assert not (tr & va) and not (tr & te) and not (va & te), 'patient overlap between splits'
    imgs, masks = sp[f'{a.split}_img'], sp[f'{a.split}_mask']
    print(f'{a.split}: {len({patient_and_slice(p)[0] for p in imgs})} patients, {len(imgs)} slices; '
          f'{len(done)} finished runs')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for c, s in done:
        name = E.run_name(c, s)
        d = E.run_dir(name)
        out_s = os.path.join(d, f'eval_{a.split}_slices.csv')
        out_p = os.path.join(d, f'eval_{a.split}_patients.csv')
        if os.path.exists(out_p) and not a.force:
            continue
        t0 = time.time()
        slices, patients = evaluate_run(d, imgs, masks, device, a.batch_size)
        slices.to_csv(out_s, index=False)
        patients.to_csv(out_p, index=False)
        m = patients[[f'dice_{k}' for k in CLASSES]].values.mean() * 100
        print(f'{name:22s} 3D avg Dice {m:.2f}  ({time.time() - t0:.0f}s)')
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
