# Revision experiments — val split

Patients: 57 · slices: 3786 · metric: per-patient 3D Dice (%) / HD95 (mm, BraTS penalty 373.13 when one mask is empty), mean ± SD across seeds (each seed = mean over patients).


## Component ablation

| Model | seeds | Dice WT | Dice TC | Dice ET | Dice avg | HD95 avg | ET fail % (2D) |
|---|---|---|---|---|---|---|---|
| GCoN (baseline, V=8) | 1 | 90.49 | 81.36 | 76.06 | 82.63 | 13.69 | 10.58 |
| AGCoN (CA-AVA + MH-CGAT) | 1 | 90.28 | 80.67 | 73.02 | 81.33 | 17.99 | 8.40 |


## Paired per-patient comparisons (avg 3D Dice, seed-averaged per patient)

Δ in Dice points; 95% CI = patient bootstrap (10k); Wilcoxon signed-rank; Holm correction across all comparisons listed.

| Model | vs | Δ Dice | 95% CI | W/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| AGCoN (CA-AVA + MH-CGAT) | GCoN (baseline, V=8) | -1.31 | [-3.37, +0.19] | 28/29 | 0.33 | 0.33 |


## Fixed-vertex capacity sweep (GCoN, no AVA)

| V | seeds | Dice WT | Dice TC | Dice ET | Dice avg | HD95 avg |
|---|---|---|---|---|---|---|
| 8 | 1 | 90.49 | 81.36 | 76.06 | 82.63 | 13.69 |


Adaptive models for reference (vertex budget actually used on this split):

| Model | Dice avg | HD95 avg | mean V used | V range used |
|---|---|---|---|---|
| AGCoN (CA-AVA + MH-CGAT) | 81.33 | 17.99 | 5.33 ± 0.47 | 5–6 |


## Complexity-stratified 2D Dice (tumour slices; strata by GT connected components, max over WT/TC/ET)

| Model | Low (1 CC) n=910 | Med (2 CC) n=847 | High (≥3 CC) n=2029 |
|---|---|---|---|
| GCoN (baseline, V=8) | 78.38 | 79.80 | 76.38 |
| AGCoN (CA-AVA + MH-CGAT) | 77.94 | 79.99 | 76.54 |


## Slice-level (2D) summary

| Model | Dice avg (2D) | HD95 avg (2D, px) |
|---|---|---|
| GCoN (baseline, V=8) | 77.63 | 22.75 |
| AGCoN (CA-AVA + MH-CGAT) | 77.65 | 21.28 |
