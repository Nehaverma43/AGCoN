"""
Train GCoN / AGCoN variants on the fixed patient-level train/val split.

The patient-level test split (models/splits_patient.json, 'test_*') is never
read here; checkpoint selection and early stopping use the validation split only.
"""
import os
import argparse
import time
from glob import glob
from collections import OrderedDict
import warnings

import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import joblib

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from dataset.Dataset import Dataset

from dataset.metric import dice_coef, iou_score
from dataset import loss
from model.layer import count_parameters, str2bool
import pandas as pd
from model.layer import get_norm_layer
from model import unet
from dataset.loss import BCEDiceLoss, Cross_entropy_loss
from model.ava import (connected_component_target, fixed_vmax_mask, average_budget_mask,
                        random_allocation_mask, oracle_vertex_budget, build_vertex_mask, RunningAverage)


arch_names = list(unet.__dict__.keys())
loss_names = list(loss.__dict__.keys())
loss_names.append('BCEWithLogitsLoss')

# --- Data and output paths -------------------------------------------------
# EDIT THESE THREE LINES
IMG_PATH = glob(r"D:\Graph-Co-reasoning_AGCoN_v2\gcon_fixed\data\outputImg\*.npy")
MASK_PATH = glob(r"D:\Graph-Co-reasoning_AGCoN_v2\gcon_fixed\data\outputMask\*.npy")
OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN_v2\gcon_fixed\models"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='gcon_model',
                         help='model name: (default: arch+timestamp)')
    parser.add_argument('--arch', '-a', metavar='ARCH', default='model',
                         choices=arch_names,
                         help='model architecture: ' +
                              ' | '.join(arch_names) +
                              ' (default: model)')
    parser.add_argument('--deepsupervision', default=False, type=str2bool)
    parser.add_argument('--dataset', default="brats19",
                         help='dataset name')
    parser.add_argument('--input-channels', default=4, type=int,
                         help='input channels')
    parser.add_argument('--aug', default=False, type=str2bool)
    parser.add_argument('--loss', default='BCEDiceLoss',
                         choices=loss_names,
                         help='loss: ' +
                              ' | '.join(loss_names) +
                              ' (default: BCEDiceLoss)')
    parser.add_argument('--epochs', default=100, type=int, metavar='N',
                         help='number of total epochs to run')
    parser.add_argument('--early-stop', default=20, type=int,
                         metavar='N', help='early stopping (default: 20)')
    parser.add_argument('-b', '--batch-size', default=4, type=int,
                         metavar='N', help='mini-batch size (default: 4, safer for 16GB GPUs)')
    parser.add_argument('--optimizer', default='Adam',
                         choices=['Adam', 'SGD'],
                         help='loss: ' +
                              ' | '.join(['Adam', 'SGD']) +
                              ' (default: Adam)')
    parser.add_argument('--lr', '--learning-rate', default=3e-4, type=float,
                         metavar='LR', help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float,
                         help='momentum')
    parser.add_argument('--weight-decay', default=1e-4, type=float,
                         help='weight decay')
    parser.add_argument('--nesterov', default=False, type=str2bool,
                         help='nesterov')
    parser.add_argument('--num_classes', default=4, type=int,
                         help='num_classes')
    parser.add_argument('--width', default=64, type=int,
                         help='width')
    parser.add_argument('--norm_layer', default='group')
    parser.add_argument('--dropout', type=float, help="amount of dropout to use", default=0.)
    parser.add_argument('--resume', default='', help='path to checkpoint dir to resume from')
    parser.add_argument('--seed', default=None, type=int,
                         help='training seed (weights init / shuffling). The patient split is fixed '
                              'separately (seed 41) so all seeds use the same train/val/test patients.')

    # --- AGCoN additions (opt-in; all default to the original GCoN behaviour) ---
    parser.add_argument('--use-ava', default=False, type=str2bool,
                         help='enable Adaptive Vertex Allocation (default: False = original fixed-V GCoN)')
    parser.add_argument('--v-min', default=4, type=int, help='minimum graph vertex budget for AVA')
    parser.add_argument('--v-max', default=8, type=int,
                         help='maximum graph vertex budget for AVA (also the fixed node count when --use-ava False)')
    parser.add_argument('--ava-mode', default='ava', choices=['ava', 'fixed', 'average', 'random', 'oracle'],
                         help='necessity control for AVA (Table 3): ava=learned (default), '
                              'fixed=Fixed-Vmax, average=Average-budget, random=Random allocation, '
                              'oracle=Oracle allocation (uses ground truth, not deployable). '
                              'Only meaningful when --use-ava True.')
    parser.add_argument('--mhcgat', default=False, type=str2bool,
                         help='enable Multi-head Correlation-guided Graph Attention '
                              '(default: False = original single shared-weight GAT)')
    parser.add_argument('--num-heads', default=4, type=int, help='number of attention heads for MH-CGAT')
    parser.add_argument('--branch-specific', default=False, type=str2bool,
                         help='use independent attention parameters per relation '
                              '(region/contour/cross) instead of one shared GAT instance')
    parser.add_argument('--ava-variant', default='ca', choices=['ca', 'wt'],
                         help="ca = Category-Aware AVA (max CC over WT/TC/ET target, estimator also sees "
                              "per-class region logits); wt = original AVA (WT-only CC target, feature-only estimator)")
    parser.add_argument('--workers', default=4, type=int, help='DataLoader worker processes')
    parser.add_argument('--beta-complexity', default=0.1, type=float,
                         help='weight of the complexity-estimation auxiliary loss (only used if --use-ava)')
    parser.add_argument('--cc-min', default=1.0, type=float, help='expected minimum connected-component count')
    parser.add_argument('--cc-max', default=8.0, type=float, help='expected maximum connected-component count')

    args = parser.parse_args()

    return args


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def format_duration(seconds):
    """Turn a seconds count into a human-readable Hh Mm Ss string."""
    seconds = int(max(seconds, 0))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def get_vertex_mask_override(args, batch_size, device, target=None, running_avg=None):
    """
    Resolves which vertex-mask override (if any) should be passed to the
    model this batch, based on --ava-mode. Returns None for 'ava' (the
    model computes its own mask internally from the learned estimator).
    """
    if not args.use_ava or args.ava_mode == 'ava':
        return None
    if args.ava_mode == 'fixed':
        return fixed_vmax_mask(batch_size, args.v_max, device)
    if args.ava_mode == 'average':
        v_avg = running_avg.value if (running_avg is not None and running_avg.value is not None) \
            else (args.v_min + args.v_max) / 2
        return average_budget_mask(batch_size, v_avg, args.v_min, args.v_max, device)
    if args.ava_mode == 'random':
        return random_allocation_mask(batch_size, args.v_min, args.v_max, device)
    if args.ava_mode == 'oracle':
        assert target is not None, "oracle mode requires the ground-truth mask"
        v = oracle_vertex_budget(target, args.v_min, args.v_max, args.cc_min, args.cc_max)
        return build_vertex_mask(v, args.v_max)
    raise ValueError(f"unknown ava_mode: {args.ava_mode}")


def train(args, train_loader, model, criterion, optimizer, device, running_avg=None):
    losses = AverageMeter()
    dices_s = AverageMeter()
    complexity_losses = AverageMeter()

    model.train()

    for i, (input, target) in tqdm(enumerate(train_loader), total=len(train_loader)):
        input = input.to(device)
        target = target.to(device)

        override_mask = get_vertex_mask_override(args, input.size(0), device, target, running_avg)

        if args.use_ava:
            region, out_contour, out_region, c_pred = model(input, vertex_mask=override_mask)
        else:
            region, out_contour, out_region = model(input)
            c_pred = None

        loss_region = criterion(out_region, target)
        loss_contour = Cross_entropy_loss(out_contour, target)
        loss_fusion = criterion(region, target)
        total_loss = loss_contour + loss_region + loss_fusion

        if c_pred is not None:
            c_target = connected_component_target(target, args.v_min, args.v_max, args.cc_min, args.cc_max,
                                                  category_aware=(args.ava_variant == 'ca'))
            loss_complexity = torch.nn.functional.mse_loss(c_pred, c_target)
            total_loss = total_loss + args.beta_complexity * loss_complexity
            complexity_losses.update(loss_complexity.item(), input.size(0))

            if running_avg is not None and args.ava_mode == 'ava':
                from model.ava import vertex_budget_from_c
                v_used = vertex_budget_from_c(c_pred.detach(), args.v_min, args.v_max)
                running_avg.update(v_used.float().mean().item())

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        dice = dice_coef(region, target)

        losses.update(total_loss.item(), input.size(0))
        dices_s.update(torch.tensor(dice), input.size(0))

    log = OrderedDict([
        ('loss', losses.avg),
        ('dice', dices_s.avg),
        ('complexity_loss', complexity_losses.avg),
    ])

    return log


def validate(args, val_loader, model, criterion, device, running_avg=None):
    losses = AverageMeter()
    dices_s = AverageMeter()
    complexity_losses = AverageMeter()

    model.eval()

    with torch.no_grad():
        for i, (input, target) in tqdm(enumerate(val_loader), total=len(val_loader)):
            input = input.to(device)
            target = target.to(device)

            override_mask = get_vertex_mask_override(args, input.size(0), device, target, running_avg)

            if args.use_ava:
                region, out_contour, out_region, c_pred = model(input, vertex_mask=override_mask)
            else:
                region, out_contour, out_region = model(input)
                c_pred = None

            loss_region = criterion(out_region, target)
            loss_contour = Cross_entropy_loss(out_contour, target)
            loss_fusion = criterion(region, target)
            total_loss = loss_contour + loss_region + loss_fusion

            if c_pred is not None:
                c_target = connected_component_target(target, args.v_min, args.v_max, args.cc_min, args.cc_max,
                                                      category_aware=(args.ava_variant == 'ca'))
                loss_complexity = torch.nn.functional.mse_loss(c_pred, c_target)
                total_loss = total_loss + args.beta_complexity * loss_complexity
                complexity_losses.update(loss_complexity.item(), input.size(0))

            dice = dice_coef(region, target)

            losses.update(total_loss.item(), input.size(0))
            dices_s.update(torch.tensor(dice), input.size(0))

    log = OrderedDict([
        ('loss', losses.avg),
        ('dice', dices_s.avg),
        ('complexity_loss', complexity_losses.avg),
    ])

    return log


def main():
    args = parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    save_dir = os.path.join(OUTPUT_DIR, args.name)
    os.makedirs(save_dir, exist_ok=True)

    print('Config -----')
    for arg in vars(args):
        print('%s: %s' % (arg, getattr(args, arg)))
    print('------------')

    with open(os.path.join(save_dir, 'args.txt'), 'w') as f:
        for arg in vars(args):
            print('%s: %s' % (arg, getattr(args, arg)), file=f)

    joblib.dump(args, os.path.join(save_dir, 'args.pkl'))

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("Using device:", device)

    criterion = BCEDiceLoss().to(device)

    cudnn.benchmark = True

    img_paths = IMG_PATH
    mask_paths = MASK_PATH

    if len(img_paths) == 0:
        raise RuntimeError(
            f"No .npy files found under the configured IMG_PATH ({IMG_PATH!r}). "
            "Check that processing.py has been run and IMG_PATH/MASK_PATH at the "
            "top of this file point at the right folder."
        )

    # Patient-level split: no patient contributes slices to more than one of
    # train/val/test (the old slice-level split leaked patients across them).
    from dataset.splits_patient import get_or_create_patient_splits
    splits = get_or_create_patient_splits(img_paths, mask_paths, OUTPUT_DIR,
                                          test_size=0.15, val_size=0.2, seed=41)
    train_img_paths, train_mask_paths = splits['train_img'], splits['train_mask']
    val_img_paths, val_mask_paths = splits['val_img'], splits['val_mask']
    # test_img/test_mask are intentionally not touched anywhere in this file.

    print("=> creating model %s" % args.arch)
    model_maker = getattr(unet, args.arch)

    model = model_maker(
        4, 3,
        width=args.width, deep_supervision=args.deepsupervision,
        norm_layer=get_norm_layer(args.norm_layer), dropout=args.dropout,
        use_ava=args.use_ava, v_min=args.v_min, v_max=args.v_max,
        mhcgat=args.mhcgat, num_heads=args.num_heads, branch_specific=args.branch_specific,
        ava_variant=getattr(args, 'ava_variant', 'ca'))

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    model = model.to(device)

    if args.optimizer == 'Adam':
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    elif args.optimizer == 'SGD':
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr,
                               momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov)

    start_epoch = 0
    if args.resume:
        ckpt_model_path = os.path.join(args.resume, 'model.pth')
        ckpt_opt_path = os.path.join(args.resume, 'optimizer.pth')
        ckpt_meta_path = os.path.join(args.resume, 'meta.pth')
        if os.path.exists(ckpt_model_path):
            print(f"=> resuming from {args.resume}")
            model.load_state_dict(torch.load(ckpt_model_path, map_location=device))
            if os.path.exists(ckpt_opt_path):
                optimizer.load_state_dict(torch.load(ckpt_opt_path, map_location=device))
            if os.path.exists(ckpt_meta_path):
                start_epoch = torch.load(ckpt_meta_path)['epoch'] + 1
            print(f"=> resuming at epoch {start_epoch}")
        else:
            print(f"=> WARNING: --resume path {args.resume} has no model.pth, starting fresh")

    train_dataset = Dataset(args, train_img_paths, train_mask_paths, args.aug)
    val_dataset = Dataset(args, val_img_paths, val_mask_paths)

    g = torch.Generator()
    g.manual_seed(args.seed if args.seed is not None else torch.initial_seed() % 2**31)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        generator=g)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
        num_workers=args.workers,
        persistent_workers=args.workers > 0)

    log_path = os.path.join(save_dir, 'log.csv')
    if os.path.exists(log_path):
        log = pd.read_csv(log_path)
        log = log[log['epoch'] < start_epoch]
        print(f"=> loaded existing log.csv with {len(log)} prior epoch(s); "
              f"new epochs will be appended, not overwritten")
    else:
        log = pd.DataFrame(index=[], columns=['epoch', 'lr', 'loss', 'dice', 'val_loss', 'val_dice',
                                               'complexity_loss', 'val_complexity_loss'])

    running_avg = RunningAverage() if args.use_ava else None

    # Checkpoint / early-stopping criterion: validation Dice (higher is better).
    best_val_dice = -1.0
    trigger = 0
    if len(log) > 0 and 'val_dice' in log.columns:
        # resumed run: keep the best Dice seen so far
        best_val_dice = float(pd.to_numeric(log['val_dice']).max())
        best_epoch = int(pd.to_numeric(log['val_dice']).idxmax())
        trigger = max(0, len(log) - 1 - best_epoch)

    epoch_durations = []
    total_epochs_remaining_at_start = args.epochs - start_epoch

    stop_reason = 'max_epochs'
    for epoch in range(start_epoch, args.epochs):
        print('Epoch [%d/%d]' % (epoch, args.epochs))
        epoch_start_time = time.time()

        train_log = train(args, train_loader, model, criterion, optimizer, device, running_avg)
        val_log = validate(args, val_loader, model, criterion, device, running_avg)

        epoch_duration = time.time() - epoch_start_time
        epoch_durations.append(epoch_duration)
        avg_epoch_duration = sum(epoch_durations[-5:]) / len(epoch_durations[-5:])
        epochs_left = args.epochs - (epoch + 1)
        eta_seconds = avg_epoch_duration * epochs_left

        print('loss %.4f - dice %.4f - val_loss %.4f - val_dice %.4f'
              % (train_log['loss'], train_log['dice'], val_log['loss'], val_log['dice']))
        if args.use_ava:
            print('complexity_loss %.4f - val_complexity_loss %.4f - avg vertex budget %.2f'
                  % (train_log['complexity_loss'], val_log['complexity_loss'],
                     running_avg.value if running_avg.value is not None else float('nan')))
        print('epoch time: %s | avg epoch time: %s | estimated time remaining: %s'
              % (format_duration(epoch_duration), format_duration(avg_epoch_duration), format_duration(eta_seconds)))

        tmp = pd.DataFrame([{
            'epoch': epoch,
            'lr': args.lr,
            'loss': train_log['loss'],
            'dice': float(train_log['dice']),
            'val_loss': val_log['loss'],
            'val_dice': float(val_log['dice']),
            'complexity_loss': train_log['complexity_loss'],
            'val_complexity_loss': val_log['complexity_loss'],
            'epoch_seconds': epoch_duration,
        }])

        log = pd.concat([log, tmp], ignore_index=True)
        log.to_csv(log_path, index=False)

        torch.save(model.state_dict(), os.path.join(save_dir, 'model.pth'))
        torch.save(optimizer.state_dict(), os.path.join(save_dir, 'optimizer.pth'))
        torch.save({'epoch': epoch}, os.path.join(save_dir, 'meta.pth'))

        val_dice_now = float(val_log['dice'])
        if val_dice_now > best_val_dice:
            best_val_dice = val_dice_now
            torch.save(model.state_dict(), os.path.join(save_dir, 'model_best.pth'))
            print("=> saved new best model (val_dice=%.4f)" % val_dice_now)
            trigger = 0
        else:
            trigger += 1

        if args.early_stop is not None and trigger >= args.early_stop:
            print("=> early stopping")
            stop_reason = 'early_stop'
            break

        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # Completion marker used by run_experiments.py to skip finished runs.
    import json
    vd = pd.to_numeric(log['val_dice'])
    with open(os.path.join(save_dir, 'done.json'), 'w') as f:
        json.dump({'stop_reason': stop_reason, 'epochs_run': int(len(log)),
                   'best_epoch': int(log['epoch'].iloc[int(vd.values.argmax())]),
                   'best_val_dice': float(vd.max())}, f, indent=2)


if __name__ == '__main__':
    main()