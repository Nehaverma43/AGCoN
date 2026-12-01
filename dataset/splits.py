"""
Shared train/val/test split.

The original codebase only ever split into train/val (80/20), which means
--resume/model_best.pth was selected using the *only* held-out data that
existed. That's fine for early stopping, but it means there was no data
left to report a genuinely unbiased final Dice/HD95 on.

This carves out a further test_size fraction *before* the train/val split,
and caches the resulting file lists to `splits.json` next to the model
outputs so that train.py and test.py -- run at different times, possibly
after code changes -- always agree on exactly which slices are test data.
"""
import os
import json
from sklearn.model_selection import train_test_split


def get_or_create_splits(img_paths, mask_paths, output_dir, test_size=0.15,
                          val_size=0.2, seed=41, splits_filename='splits.json'):
    os.makedirs(output_dir, exist_ok=True)
    splits_path = os.path.join(output_dir, splits_filename)

    if os.path.exists(splits_path):
        with open(splits_path, 'r') as f:
            splits = json.load(f)
        # Sanity check: warn (don't silently continue) if the dataset on
        # disk has since changed size in a way that would make the cached
        # split stale.
        cached_total = len(splits['train_img']) + len(splits['val_img']) + len(splits['test_img'])
        if cached_total != len(img_paths):
            print(f"WARNING: cached splits.json covers {cached_total} slices, "
                  f"but {len(img_paths)} were found on disk. Using the cached "
                  f"split anyway for reproducibility -- delete {splits_path} "
                  f"to regenerate if this is unexpected.")
        return splits

    # Sort first so the split is deterministic regardless of filesystem
    # iteration order (glob order is not guaranteed across platforms).
    paired = sorted(zip(img_paths, mask_paths))
    img_paths_sorted = [p[0] for p in paired]
    mask_paths_sorted = [p[1] for p in paired]

    trainval_img, test_img, trainval_mask, test_mask = train_test_split(
        img_paths_sorted, mask_paths_sorted, test_size=test_size, random_state=seed)

    train_img, val_img, train_mask, val_mask = train_test_split(
        trainval_img, trainval_mask, test_size=val_size, random_state=seed)

    splits = {
        'train_img': train_img, 'train_mask': train_mask,
        'val_img': val_img, 'val_mask': val_mask,
        'test_img': test_img, 'test_mask': test_mask,
        'test_size': test_size, 'val_size': val_size, 'seed': seed,
    }
    with open(splits_path, 'w') as f:
        json.dump(splits, f)
    print(f"Created new split: {len(train_img)} train / {len(val_img)} val / "
          f"{len(test_img)} test slices -> saved to {splits_path}")
    return splits
