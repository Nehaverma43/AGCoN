
# How to use it


## step 1 data process


`python preprocess.py`

you can get the data like this,each npy file shape is  `160*160*4`,use each slice below and above as input image,the mid slice as mask(`160*160`)

```
data---
    trainImage---
        BraTS19_Training_001_0.npy
        BraTS19_Training_001_1.npy
        ......
    trainMask---
        BraTS19_Training_001_0.npy
        BraTS19_Training_001_1.npy
        ......
    testImage---
        BraTS19_Testing_001_0.npy
        BraTS19_Testing_001_1.npy
        ......
    testMask---
        BraTS19_Testing_001_0.npy
        BraTS19_Testing_001_1.npy
        ......
```

## step 2 Train the model


`python train.py`

## step 3 Test the model


`python test.py`

you can download the models from : [BaiduNetdisk]https://pan.baidu.com/s/1j_N2I1yhbWHhn2X9cW_h1A) code: 45rm 

---

# AGCoN additions (AVA + MH-CGAT)

This codebase's graph co-reasoning stage (`MutualNet` / `GraphNet` /
`ModifiedMutualModule` / `GATLayer` in `model/unet.py`) had two structural
properties worth addressing:

1. **Fixed vertex count.** `GraphNet` always used `node_num=8`
   regardless of input complexity, and `ModifiedMutualModule` had this
   `8` hardcoded a second time in its tensor-splitting logic. This bounds
   the rank of the graph-reasoning correction to at most 8, independent
   of how complex a given tumor's morphology actually is.
2. **Single, shared, degenerate attention.** `GATLayer` accepted a
   `num_heads` argument that was silently ignored -- it always built
   exactly one `nn.Linear`, and used that same projection for both query
   and key (`q = k = attn_layer(x)`), so it wasn't computing a real
   compatibility function at all. `ModifiedMutualModule` also reused one
   shared `GATLayer` instance across three different relations
   (intra-contour, intra-region, and the cross-graph).

Both are now fixed, **as opt-in additions with every new default set to
reproduce the original, unmodified behaviour exactly** -- calling
`unet.model(4, 3, width=64)` with no new keyword arguments is
byte-for-byte identical to the code before these changes (same parameter
count, same forward pass, same everything).

## What's new

| Flag | Default | Effect when changed |
|---|---|---|
| `--use-ava` | `False` | Enables Adaptive Vertex Allocation: a small learned head predicts a per-image complexity score and the graph vertex budget scales with it (between `--v-min` and `--v-max`) instead of being fixed. |
| `--v-min`, `--v-max` | `4`, `8` | Vertex budget range for AVA. With `--use-ava False`, `--v-max` alone sets the fixed node count (matches the original `node_num=8`). |
| `--ava-mode` | `ava` | Necessity controls to isolate *why* AVA helps (if it does): `fixed` (always use v_max, no adaptivity), `average` (always use AVA's running-average budget), `random` (uniform random budget per sample), `oracle` (budget computed from ground-truth mask complexity -- not deployable, upper-bounds achievable benefit). |
| `--mhcgat` | `False` | Replaces the broken single-head, Q=K attention with real multi-head attention (independent Q/K/V projections per head). |
| `--num-heads` | `4` | Number of attention heads when `--mhcgat True`. |
| `--branch-specific` | `False` | Gives intra-contour, intra-region, and cross-graph attention their own independent parameters instead of one shared instance. |
| `--beta-complexity` | `0.1` | Weight of the complexity-estimator auxiliary loss (only active when `--use-ava True`). |

## Example commands

```bash
# Original GCoN, unchanged (this is also just the plain default):
python train.py --epochs 100 --batch-size 12

# Full AGCoN (both fixes enabled):
python train.py --epochs 100 --batch-size 12 --use-ava True --mhcgat True --branch-specific True

# Necessity control example -- isolate whether AVA's benefit is from
# adaptivity or just from having a larger fixed budget:
python train.py --epochs 100 --batch-size 12 --use-ava True --ava-mode fixed
```

## Evaluation and visualization scripts (new)

The original repo's README mentioned `test.py` but it wasn't included in
this zip -- it's added now, along with two more scripts. All three read
whatever flags you trained with, so pass the same `--use-ava --mhcgat
--branch-specific` flags to `test.py`/`visualize.py` that you used for
`train.py`.

- **`test.py`** -- evaluates a checkpoint on a genuinely held-out test
  split (see below), reporting per-class (WT/TC/ET) Dice and HD95, and
  a complexity-stratified breakdown (Low/Medium/High tumor complexity)
  when `--use-ava True`.
  ```bash
  python test.py --name agcon_run1 --use-ava True --mhcgat True --branch-specific True
  ```
- **`plot_training.py`** -- plots loss/Dice curves (and complexity loss,
  if applicable) from the `log.csv` `train.py` already writes every epoch.
  ```bash
  python plot_training.py --name agcon_run1
  ```
- **`visualize.py`** -- saves a grid of input/ground-truth/prediction
  overlay images for qualitative inspection.
  ```bash
  python visualize.py --name agcon_run1 --use-ava True --mhcgat True --branch-specific True --num-samples 6
  ```

### A genuine held-out test sets

The original `train.py` only ever split data into train/val (80/20), so
whatever was used for early-stopping/checkpoint selection was the *only*
held-out data that existed -- there was nothing left to report an
unbiased final number on. `train.py` now carves out a further 15% test
split *before* the train/val split, and caches the resulting file lists
to `models/splits.json` the first time it runs, so `test.py` and
`visualize.py` always agree on exactly which slices were never touched
during training.

# CA-AVA: Category-Aware Complexity Refinement (latest update)

A completed evaluation run (BraTS2019 test set, n=3322) was analyzed
case-by-case and found that 128 of 130 catastrophic-failure cases were
driven specifically by the enhancing-tumor (ET) class -- AGCoN's ET
complete-failure rate (5.42%) exceeded GCoN's (4.30%). The original
complexity signal (`c(x)`, Eq. 4 in the paper) is derived solely from
whole-tumor (WT) morphology, which does not necessarily track ET's own
fragmentation. This has been fixed:

- **Complexity target** (`model/ava.py::connected_component_target`) now
  uses `max(CC(WT), CC(TC), CC(ET))` instead of `CC(WT)` alone by
  default (`category_aware=True`).
- **Complexity estimator** (`model/ava.py::ComplexityEstimator`) now also
  takes the pre-graph, per-class region prediction (`out_region`) as
  input, alongside the shared bottleneck feature -- giving it direct
  visibility into per-class structure.
- `model/unet.py`'s `MutualNet` and top-level `model` classes were
  updated to thread this `region_pred` signal through automatically --
  no change needed at your training command's call site.

**This changes the AVA mechanism itself, so any checkpoint trained
before this update is not compatible and should be retrained.** Use the
same commands as before (see "Example commands" above) -- the CLI
interface is unchanged.

# Two other fixes in this version

## 1. No more Kaggle-path fallback

`train.py`, `test.py`, `plot_training.py`, and `visualize.py` previously
fell back to a hardcoded `/kaggle/working/...` path whenever a local
`data/outputImg` folder wasn't found next to the script -- which silently
misdirected checkpoints/logs on non-Kaggle machines. All four now use a
single, explicit hardcoded path with no fallback:

```python
OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN\gcon_fixed\models"          # train.py
DEFAULT_OUTPUT_DIR = r"D:\Graph-Co-reasoning_AGCoN\gcon_fixed\models"  # the other three
```

**Edit these (and `IMG_PATH`/`MASK_PATH` in `train.py`, and the three
path variables in `processing.py` if you need to re-preprocess) to match
your actual folders before running anything.** All four scripts must
point at the *same* `OUTPUT_DIR` so they agree on where `splits.json`
and checkpoints live.

## 2. log.csv now appends across resumed sessions instead of overwriting

Previously, every time `train.py` started -- including with `--resume`
-- it created a brand-new, empty log table and overwrote `log.csv`,
silently discarding the history of any earlier session. This is fixed:
on startup, if `log.csv` already exists, its contents are loaded and any
rows at or after the resume point are dropped (in case a crash left a
partial row), then new epochs are appended to it. You'll see a
confirmation line printed on resume:

```
=> loaded existing log.csv with N prior epoch(s); new epochs will be appended, not overwritten
```

This was verified end-to-end: training 1 epoch, interrupting, and
resuming for a 2nd epoch now produces a `log.csv` with **both** epochs
present, not just the most recent session's.

## Running it

```bash
pip install -r requirements.txt

# Always include --resume from the start -- harmless on a fresh run
# (no checkpoint exists yet), and means you never lose progress if
# training is interrupted:
python train.py --epochs 100 --batch-size 12 --name gcon_baseline --resume models/gcon_baseline
python train.py --epochs 100 --batch-size 12 --name agcon_caava --use-ava True --mhcgat True --branch-specific True --resume models/agcon_caava

python test.py --name gcon_baseline
python test.py --name agcon_caava --use-ava True --mhcgat True --branch-specific True

python plot_training.py --name gcon_baseline
python plot_training.py --name agcon_caava

python visualize.py --name gcon_baseline
python visualize.py --name agcon_caava --use-ava True --mhcgat True --branch-specific True
```
