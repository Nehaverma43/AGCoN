"""
Plots training curves from the log.csv that train.py writes every epoch.

Usage:
    python plot_training.py --name gcon_run1
    python plot_training.py --name agcon_run1   # also plots complexity_loss if present
"""
import os
import argparse

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Must match OUTPUT_DIR in train.py so the same splits.json/checkpoints/logs are found.
DEFAULT_OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN\gcon_fixed\models"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--save', default=None, help='defaults to <output-dir>/<name>/training_curves.png')
    return p.parse_args()


def main():
    args = parse_args()
    log_path = os.path.join(args.output_dir, args.name, 'log.csv')
    save_path = args.save or os.path.join(args.output_dir, args.name, 'training_curves.png')

    if not os.path.exists(log_path):
        raise RuntimeError(f"No log.csv found at {log_path} -- has training started/finished for this run?")

    df = pd.read_csv(log_path)
    has_complexity = 'complexity_loss' in df.columns and df['complexity_loss'].notna().any()

    n_panels = 3 if has_complexity else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.2))

    axes[0].plot(df['epoch'], df['loss'], label='train', marker='o', markersize=3)
    axes[0].plot(df['epoch'], df['val_loss'], label='val', marker='o', markersize=3)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Total loss')
    axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(linestyle='--', alpha=0.4)

    axes[1].plot(df['epoch'], df['dice'], label='train', marker='o', markersize=3)
    axes[1].plot(df['epoch'], df['val_dice'], label='val', marker='o', markersize=3)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Dice')
    axes[1].set_title('Dice Coefficient'); axes[1].legend(); axes[1].grid(linestyle='--', alpha=0.4)

    if has_complexity:
        axes[2].plot(df['epoch'], df['complexity_loss'], label='train', marker='o', markersize=3)
        axes[2].plot(df['epoch'], df['val_complexity_loss'], label='val', marker='o', markersize=3)
        axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('MSE')
        axes[2].set_title('Complexity Estimator Loss (AVA)')
        axes[2].legend(); axes[2].grid(linestyle='--', alpha=0.4)

    fig.suptitle(f"Training curves -- {args.name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    print(f"Saved: {save_path}")

    best_epoch = df['val_loss'].idxmin()
    print(f"\nBest epoch: {int(df.loc[best_epoch, 'epoch'])} "
          f"(val_loss={df.loc[best_epoch, 'val_loss']:.4f}, "
          f"val_dice={df.loc[best_epoch, 'val_dice']:.4f})")


if __name__ == '__main__':
    main()
