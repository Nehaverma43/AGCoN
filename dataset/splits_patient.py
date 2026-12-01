"""
Patient-level train/val/test split (drop-in replacement for dataset/splits.py).

The original splits.py shuffles individual 2D slices, so neighbouring slices
of the same patient can land in train and test. This version splits by
patient ID first (filenames look like <patient_id>_<slice>.npy), so no
patient contributes slices to more than one partition.

Usage in train.py (replace the two lines that import/call get_or_create_splits):

    from dataset.splits_patient import get_or_create_patient_splits
    splits = get_or_create_patient_splits(img_paths, mask_paths, OUTPUT_DIR,
                                          test_size=0.15, val_size=0.2, seed=41)

The split is cached in splits_patient.json (separate from the old splits.json,
which is left untouched).
"""
import os
import json
from collections import defaultdict
from sklearn.model_selection import train_test_split


def patient_and_slice(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    pid, idx = stem.rsplit('_', 1)
    return pid, int(idx)


def get_or_create_patient_splits(img_paths, mask_paths, output_dir, test_size=0.15,
                                 val_size=0.2, seed=41, splits_filename='splits_patient.json'):
    os.makedirs(output_dir, exist_ok=True)
    splits_path = os.path.join(output_dir, splits_filename)
    if os.path.exists(splits_path):
        with open(splits_path, 'r') as f:
            return json.load(f)

    by_patient = defaultdict(list)
    for ip, mp in sorted(zip(img_paths, mask_paths)):
        by_patient[patient_and_slice(ip)[0]].append((ip, mp))
    pids = sorted(by_patient)

    trainval, test = train_test_split(pids, test_size=test_size, random_state=seed)
    train, val = train_test_split(trainval, test_size=val_size, random_state=seed)

    def collect(ids):
        pairs = [p for pid in ids for p in by_patient[pid]]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    tr_i, tr_m = collect(train)
    va_i, va_m = collect(val)
    te_i, te_m = collect(test)
    splits = {'train_img': tr_i, 'train_mask': tr_m, 'val_img': va_i, 'val_mask': va_m,
              'test_img': te_i, 'test_mask': te_m, 'test_size': test_size,
              'val_size': val_size, 'seed': seed, 'level': 'patient',
              'n_patients': {'train': len(train), 'val': len(val), 'test': len(test)}}
    with open(splits_path, 'w') as f:
        json.dump(splits, f)
    print(f"Created patient-level split: {len(train)}/{len(val)}/{len(test)} patients "
          f"({len(tr_i)}/{len(va_i)}/{len(te_i)} slices) -> {splits_path}")
    return splits