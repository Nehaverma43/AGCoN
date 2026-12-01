"""
Aggregate evaluate.py outputs into the revision tables.

    python aggregate.py --split val
    python aggregate.py --split test

Writes results/<split>/: RESULTS.md, ablation.csv, vertex_sweep.csv, paired_tests.csv,
complexity_strata.csv, vertex_sweep.png. Primary metric: per-patient 3D Dice / HD95
(mean over patients), reported as mean +- SD over training seeds.
"""
import argparse
import sys
import os

import numpy as np
import pandas as pd
from scipy import stats

import experiments as E

CLASSES = ['WT', 'TC', 'ET']
RNG = np.random.default_rng(0)
sys.stdout.reconfigure(encoding='utf-8')


def load(split, level):
    frames = []
    for cfg, seed in E.all_runs():
        name = E.run_name(cfg, seed)
        p = os.path.join(E.run_dir(name), f'eval_{split}_{level}.csv')
        if os.path.exists(p):
            df = pd.read_csv(p)
            df['config'], df['seed'] = cfg, seed
            frames.append(df)
    if not frames:
        raise SystemExit(f'No eval_{split}_{level}.csv found; run evaluate.py --split {split} first.')
    df = pd.concat(frames, ignore_index=True)
    df['dice_avg'] = df[[f'dice_{c}' for c in CLASSES]].mean(axis=1)
    df['hd95_avg'] = df[[f'hd95_{c}' for c in CLASSES]].mean(axis=1)
    return df


def per_seed_summary(df, cols):
    """mean over cases within each (config, seed), then mean/SD across seeds."""
    seed_means = df.groupby(['config', 'seed'])[cols].mean()
    g = seed_means.groupby('config')
    out = g.mean().add_suffix('_mean').join(g.std(ddof=1).add_suffix('_sd'))
    out['n_seeds'] = g.size()
    return out, seed_means


def fmt(row, col, scale=1.0, nd=2):
    m, s = row[f'{col}_mean'] * scale, row[f'{col}_sd'] * scale
    return f'{m:.{nd}f} ± {s:.{nd}f}' if np.isfinite(s) else f'{m:.{nd}f}'


def bootstrap_ci(x, n=10000):
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    b = x[idx].mean(axis=1)
    return np.percentile(b, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_tests(pat, reference, configs, metric='dice_avg'):
    """Per-patient paired comparison, each patient's score averaged over seeds."""
    piv = pat.groupby(['config', 'patient'])[metric].mean().unstack('config')
    rows = []
    for c in configs:
        if c == reference or c not in piv or reference not in piv:
            continue
        d = (piv[c] - piv[reference]).dropna().values
        try:
            p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        lo, hi = bootstrap_ci(d)
        rows.append({'config': c, 'vs': reference, 'metric': metric, 'n_patients': len(d),
                     'mean_diff': d.mean(), 'ci95_lo': lo, 'ci95_hi': hi,
                     'wins': int((d > 0).sum()), 'losses': int((d < 0).sum()), 'p_wilcoxon': p})
    df = pd.DataFrame(rows)
    if len(df):
        df['p_holm'] = holm(df['p_wilcoxon'])
    return df


def md_table(headers, rows):
    s = '| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---'] * len(headers)) + '|\n'
    for r in rows:
        s += '| ' + ' | '.join(str(x) for x in r) + ' |\n'
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['val', 'test'], required=True)
    a = ap.parse_args()
    out_dir = os.path.join(E.ROOT, 'results', a.split)
    os.makedirs(out_dir, exist_ok=True)

    pat = load(a.split, 'patients')
    sl = load(a.split, 'slices')
    label = {k: v[2] for k, v in E.CONFIGS.items()}
    present = [c for c in E.CONFIGS if c in set(pat['config'])]

    dcols = [f'dice_{c}' for c in CLASSES] + ['dice_avg']
    hcols = [f'hd95_{c}' for c in CLASSES] + ['hd95_avg']
    summ, seed_means = per_seed_summary(pat, dcols + hcols)
    seed_means.to_csv(os.path.join(out_dir, 'per_seed_patient3d.csv'))
    summ.to_csv(os.path.join(out_dir, 'summary_patient3d.csv'))

    # Slice-level ET catastrophic-failure rate (GT ET present, Dice_ET < 0.1)
    et = sl[sl['gt_ET'] > 0].assign(et_fail=lambda d: (d['dice_ET'] < 0.1).astype(float))
    et_summ, _ = per_seed_summary(et, ['et_fail'])
    slice_summ, _ = per_seed_summary(sl, ['dice_avg', 'hd95_avg'])

    md = [f'# Revision experiments — {a.split} split\n',
          f'Patients: {pat["patient"].nunique()} · slices: {sl.groupby(["config","seed"]).size().iloc[0]} · '
          'metric: per-patient 3D Dice (%) / HD95 (mm, BraTS penalty 373.13 when one mask is empty), '
          'mean ± SD across seeds (each seed = mean over patients).\n']

    def table(configs, title, fname):
        rows, csv = [], []
        for c in configs:
            if c not in summ.index:
                continue
            r = summ.loc[c]
            rows.append([label[c], int(r['n_seeds'])] + [fmt(r, k, 100) for k in dcols] +
                        [fmt(r, 'hd95_avg')] +
                        [fmt(et_summ.loc[c], 'et_fail', 100) if c in et_summ.index else '-'])
            csv.append({'config': c, **r.to_dict(),
                        'et_fail_mean': et_summ.loc[c, 'et_fail_mean'] if c in et_summ.index else np.nan})
        pd.DataFrame(csv).to_csv(os.path.join(out_dir, fname), index=False)
        md.append(f'\n## {title}\n\n' + md_table(
            ['Model', 'seeds', 'Dice WT', 'Dice TC', 'Dice ET', 'Dice avg', 'HD95 avg', 'ET fail % (2D)'], rows))

    abl = [c for c in present if E.CONFIGS[c][0] == 'ablation']
    table(abl, 'Component ablation', 'ablation.csv')

    pt = paired_tests(pat, 'gcon', abl + [c for c in present if c not in abl])
    pt2 = paired_tests(pat, 'gcon_ava', ['gcon_caava'])        # does category-awareness matter?
    pt3 = paired_tests(pat, 'gcon_caava', ['agcon'])           # does MH-CGAT add on top of CA-AVA?
    pt4 = paired_tests(pat, 'gcon_mhcgat', ['agcon'])          # does CA-AVA add on top of MH-CGAT?
    allp = pd.concat([pt, pt2, pt3, pt4], ignore_index=True)
    if len(allp):
        allp['p_holm_all'] = holm(allp['p_wilcoxon'])
    allp.to_csv(os.path.join(out_dir, 'paired_tests.csv'), index=False)
    md.append('\n## Paired per-patient comparisons (avg 3D Dice, seed-averaged per patient)\n\n'
              'Δ in Dice points; 95% CI = patient bootstrap (10k); Wilcoxon signed-rank; '
              'Holm correction across all comparisons listed.\n\n' + md_table(
                  ['Model', 'vs', 'Δ Dice', '95% CI', 'W/L', 'p', 'p (Holm)'],
                  [[label[r.config], label[r.vs], f'{r.mean_diff*100:+.2f}',
                    f'[{r.ci95_lo*100:+.2f}, {r.ci95_hi*100:+.2f}]', f'{r.wins}/{r.losses}',
                    f'{r.p_wilcoxon:.3g}', f'{r.p_holm_all:.3g}'] for r in allp.itertuples()]))

    # ---- vertex sweep
    vcfg = {'gcon_v4': 4, 'gcon_v6': 6, 'gcon': 8, 'gcon_v10': 10, 'gcon_v12': 12}
    vrows, vcsv = [], []
    for c, v in vcfg.items():
        if c in summ.index:
            r = summ.loc[c]
            vrows.append([v, int(r['n_seeds'])] + [fmt(r, k, 100) for k in dcols] + [fmt(r, 'hd95_avg')])
            vcsv.append({'V': v, 'config': c, **r.to_dict()})
    adaptive = [c for c in ['gcon_caava', 'agcon', 'agcon_v4_12'] if c in summ.index]
    md.append('\n## Fixed-vertex capacity sweep (GCoN, no AVA)\n\n' + md_table(
        ['V', 'seeds', 'Dice WT', 'Dice TC', 'Dice ET', 'Dice avg', 'HD95 avg'], vrows))
    if adaptive:
        vu = sl[sl['config'].isin(adaptive)].groupby('config')['vertices_used'].agg(['mean', 'std', 'min', 'max'])
        md.append('\nAdaptive models for reference (vertex budget actually used on this split):\n\n' + md_table(
            ['Model', 'Dice avg', 'HD95 avg', 'mean V used', 'V range used'],
            [[label[c], fmt(summ.loc[c], 'dice_avg', 100), fmt(summ.loc[c], 'hd95_avg'),
              f'{vu.loc[c, "mean"]:.2f} ± {vu.loc[c, "std"]:.2f}',
              f'{int(vu.loc[c, "min"])}–{int(vu.loc[c, "max"])}'] for c in adaptive]))
    pd.DataFrame(vcsv).to_csv(os.path.join(out_dir, 'vertex_sweep.csv'), index=False)
    if vcsv:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 3.4))
            V = [r['V'] for r in vcsv]
            ax.errorbar(V, [r['dice_avg_mean'] * 100 for r in vcsv],
                        yerr=[np.nan_to_num(r['dice_avg_sd']) * 100 for r in vcsv],
                        marker='o', capsize=3, label='GCoN, fixed V')
            for c, mk in zip(adaptive, ['s', 'D', '^']):
                ax.axhline(summ.loc[c, 'dice_avg_mean'] * 100, ls='--', lw=1, label=label[c])
            ax.set_xlabel('graph vertices V')
            ax.set_ylabel('avg 3D Dice (%)')
            ax.set_xticks(V)
            ax.legend(fontsize=7, frameon=False)
            ax.set_title(f'Capacity sweep ({a.split})', fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, 'vertex_sweep.png'), dpi=200)
        except Exception as e:  # plotting is optional
            print('plot skipped:', e)

    # ---- complexity strata (slice level, GT max-CC over WT/TC/ET; fixed bins)
    tumour = sl[sl['gt_WT'] > 0].copy()
    tumour['stratum'] = pd.cut(tumour['cc_max'], [0, 1, 2, np.inf], labels=['Low (1 CC)', 'Med (2 CC)', 'High (≥3 CC)'])
    srows, scsv = [], []
    strata = tumour['stratum'].cat.categories
    for c in present:
        sub = tumour[tumour['config'] == c]
        sm = sub.groupby(['seed', 'stratum'], observed=True)['dice_avg'].mean().unstack()
        cells = []
        for st in strata:
            vals = sm[st].values * 100 if st in sm else np.array([])
            cells.append(f'{vals.mean():.2f} ± {vals.std(ddof=1):.2f}' if len(vals) > 1 else
                         (f'{vals.mean():.2f}' if len(vals) else '-'))
            scsv.append({'config': c, 'stratum': st, 'mean': vals.mean() if len(vals) else np.nan,
                         'sd': vals.std(ddof=1) if len(vals) > 1 else np.nan})
        srows.append([label[c]] + cells)
    counts = tumour[(tumour['config'] == present[0]) & (tumour['seed'] == tumour['seed'].min())]['stratum'].value_counts()
    pd.DataFrame(scsv).to_csv(os.path.join(out_dir, 'complexity_strata.csv'), index=False)
    md.append('\n## Complexity-stratified 2D Dice (tumour slices; strata by GT connected components, max over WT/TC/ET)\n\n'
              + md_table(['Model'] + [f'{s} n={counts.get(s, 0)}' for s in strata], srows))

    md.append('\n## Slice-level (2D) summary\n\n' + md_table(
        ['Model', 'Dice avg (2D)', 'HD95 avg (2D, px)'],
        [[label[c], fmt(slice_summ.loc[c], 'dice_avg', 100), fmt(slice_summ.loc[c], 'hd95_avg')]
         for c in present if c in slice_summ.index]))

    # ---- val/test ranking consistency
    other = 'val' if a.split == 'test' else 'test'
    op = os.path.join(E.ROOT, 'results', other, 'summary_patient3d.csv')
    if os.path.exists(op):
        o = pd.read_csv(op, index_col=0)
        common = [c for c in present if c in o.index]
        if len(common) >= 3:
            rho, p = stats.spearmanr(summ.loc[common, 'dice_avg_mean'], o.loc[common, 'dice_avg_mean'])
            md.append(f'\n## Ranking consistency\n\nSpearman ρ between {a.split} and {other} config '
                      f'rankings (avg 3D Dice, {len(common)} configs): ρ = {rho:.2f} (p = {p:.3g}).\n')

    with open(os.path.join(out_dir, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print('\n'.join(md))
    print(f'\nwritten to {out_dir}')


if __name__ == '__main__':
    main()
