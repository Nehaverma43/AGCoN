# Revision protocol: evaluation integrity, ablations, seeds, vertex capacity

## 1. Test-set integrity (reviewer point 1)

**What happened.** The CA-AVA revision was motivated by a failure analysis
(128/130 catastrophic cases driven by ET) carried out on the *old slice-level*
test split (`models/splits.json`, n = 3322 slices). That split sampled slices
at random, so its "test" slices came from nearly all of the 335 BraTS2019
training patients. As a result, **every patient in the dataset has influenced
at least one design decision**. The current patient-level split
(`models/splits_patient.json`: 227 train / 57 val / 51 test patients, seed 41)
removes patient leakage between partitions. The earlier `*_pt` / `*_s1`
runs had also already been scored on its 51 test patients.

**Why a fully untouched test set is not possible here.** The only labelled
data available locally is the BraTS2019 training set (`D:\brats2019_raw`). The
official BraTS validation and test labels are not public, and no other
labelled cohort (for example, BraTS2020/2021-only cases) is on disk. Making a
new partition would not help, because the contamination comes from the
researcher's design choices, not from model weights, and those choices were
informed by slices from essentially every patient.

**Mitigations adopted.**

1. *Frozen manifest.* All configurations, seeds and the training protocol are
   fixed in `experiments.py` **before** any revision run touches the test
   split. Nothing in that file is to be changed after test evaluation.
2. *Test lockbox.* `evaluate.py --split test` refuses to run without
   `--confirm-final`, and by default refuses until every manifest run has
   finished. Every access is appended to `models/TEST_ACCESS_LOG.jsonl`.
   Checkpoint selection and early stopping use the validation split only.
   `train.py` never reads the test lists.
3. *Patient disjointness is asserted* at evaluation time (train/val/test).
4. *Robustness instead of a single number.* Results are reported as
   mean ± SD over 3 training seeds. Paired per-patient Wilcoxon tests and
   patient-bootstrap 95% CIs are given, with Holm correction. Both
   per-patient 3D and per-slice 2D metrics are reported, along with
   complexity-stratified Dice and the ET catastrophic-failure rate. Results
   are reported on **both** the validation and the test split, together with
   the Spearman correlation between the two config rankings. A claim is only
   treated as supported if it holds on both splits.
5. *Explicit limitation for the paper* (suggested text):

   > Because the category-aware refinement was motivated by an error analysis
   > on an earlier slice-level split that included slices from all BraTS2019
   > training patients, no subset of BraTS2019 is fully independent of model
   > development. We therefore fixed all configurations in advance, evaluated
   > the patient-level test split once, and report seed variance, paired
   > per-patient significance tests, and validation/test agreement.
   > Confirmation on an external cohort remains future work.

## 2. Ablation (reviewer point 2)

| Config | Flags |
|---|---|
| GCoN | (defaults; V = 8) |
| GCoN + MH-CGAT | `--mhcgat True --branch-specific True` |
| GCoN + AVA | `--use-ava True --ava-variant wt` (WT-only CC target, feature-only estimator) |
| GCoN + CA-AVA | `--use-ava True --ava-variant ca` |
| AGCoN | CA-AVA + MH-CGAT |

`--ava-variant wt` is new; it restores the pre-CA-AVA mechanism so that the
category-aware change can be isolated.

## 3. Seeds (reviewer point 3)

Seeds 1, 2, 3 for every config. Two existing runs with identical protocol and
seed 1 are reused: `gcon_baseline_s1` → `gcon_s1` and `caava_s1` → `agcon_s1`.

## 4. Fixed-vertex capacity (reviewer point 4)

GCoN with fixed V ∈ {4, 6, 8, 10, 12} (3 seeds each). AGCoN with adaptive V in
[4, 12] is added as well, so that AVA is allowed to *exceed* GCoN's capacity.
The vertex budget actually used by every adaptive model is logged per slice.

## Shared protocol

Batch 4, Adam lr 3e-4, max 100 epochs, early stopping on validation Dice
(patience 20), `model_best.pth` = best validation Dice.

## Code changes in this revision

- `model/unet.py`: `ava_variant` (`ca`/`wt`). The unused transformer branch is
  no longer run in `forward` (its output was never consumed; outputs were
  verified bit-identical on an existing checkpoint). The per-batch debug
  `print` calls were removed.
- `train.py`: `--ava-variant`, `--workers`, seeded DataLoader generator, and a
  `done.json` completion marker.
- `model/unet.py` `GraphNet` (2026-11-10): the per-vertex Python loop was replaced
  by an equivalent batched-matmul computation (`GraphNet.USE_LOOP = False`).
  The model is the same function. Its float32 deviation from a float64
  reference equals the original loop's own float32 deviation (outputs and
  gradients, V = 4/8/12, with and without vertex masks). An existing
  checkpoint (`caava_s1`) gives 100% identical voxel predictions on validation
  slices with either implementation. Training is 1.5–1.9× faster. Runs
  finished before this date (seeds 1–2 of the ablation) used the loop
  implementation; later runs use the vectorized one. This difference is at
  floating-point rounding level, the same order as GPU non-determinism
  between repeated runs.
- `experiments.py`: ablation extended to seeds 1–5 (vertex sweep: seeds 1–3).
- New: `experiments.py` (manifest + runner), `evaluate.py` (val/test, 2D + 3D,
  lockbox), `aggregate.py` (tables, statistics, plot → `results/<split>/`).

## How to reproduce

```bash
python experiments.py list
python experiments.py run --parallel 3
python evaluate.py --split val && python aggregate.py --split val
python evaluate.py --split test --confirm-final && python aggregate.py --split test
```
