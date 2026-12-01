"""
Frozen experiment manifest + resumable runner for the revision experiments.

    python experiments.py list                # show every run and its status
    python experiments.py run [--parallel 2]  # train everything not yet done (resumable)
    python experiments.py run --group ablation --seeds 1

All runs share one protocol: patient-level split (models/splits_patient.json,
227/57/51 patients), batch 4, Adam lr 3e-4, max 100 epochs, early stopping on
validation Dice with patience 20, model_best.pth selected on validation only.
The configuration list below was fixed BEFORE any of these runs were evaluated on
the test split; do not edit it after looking at test results.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, 'models')
PY = sys.executable

SEEDS = [1, 2, 3]
# Seeds per group. Ablation extended to 5 seeds (added 2026-11-10, before any test-split
# evaluation); the vertex sweep keeps 3.
GROUP_SEEDS = {'ablation': [1, 2, 3, 4, 5], 'vertex': [1, 2, 3]}
# --workers 0: DataLoader worker processes hung indefinitely on Windows at epoch start.
COMMON = ['--epochs', '100', '--early-stop', '20', '--batch-size', '4', '--lr', '3e-4', '--workers', '0']
STALL_SECONDS = 20 * 60   # watchdog: no log output for this long -> kill and resume the run
MAX_RESTARTS = 3

AVA_WT = ['--use-ava', 'True', '--ava-variant', 'wt']
AVA_CA = ['--use-ava', 'True', '--ava-variant', 'ca']
MHCGAT = ['--mhcgat', 'True', '--branch-specific', 'True']

# config name -> (group, extra flags, human label)
CONFIGS = {
    # ---- component ablation (vertex range 4..8 for AVA variants, fixed 8 otherwise)
    'gcon':        ('ablation', [], 'GCoN (baseline, V=8)'),
    'gcon_mhcgat': ('ablation', MHCGAT, 'GCoN + MH-CGAT'),
    'gcon_ava':    ('ablation', AVA_WT, 'GCoN + AVA (WT-only)'),
    'gcon_caava':  ('ablation', AVA_CA, 'GCoN + CA-AVA'),
    'agcon':       ('ablation', AVA_CA + MHCGAT, 'AGCoN (CA-AVA + MH-CGAT)'),
    # ---- fixed-vertex capacity sweep (GCoN, no AVA). V=8 is 'gcon' above.
    'gcon_v4':     ('vertex', ['--v-max', '4'], 'GCoN, fixed V=4'),
    'gcon_v6':     ('vertex', ['--v-max', '6'], 'GCoN, fixed V=6'),
    'gcon_v10':    ('vertex', ['--v-max', '10'], 'GCoN, fixed V=10'),
    'gcon_v12':    ('vertex', ['--v-max', '12'], 'GCoN, fixed V=12'),
    # ---- AVA allowed to exceed GCoN's capacity
    'agcon_v4_12': ('vertex', AVA_CA + MHCGAT + ['--v-min', '4', '--v-max', '12'],
                    'AGCoN, adaptive V in [4,12]'),
}

# Pre-existing runs trained with the identical protocol/code path and seed,
# reused instead of retraining. run name -> existing directory name.
ALIASES = {
    'gcon_s1': 'gcon_baseline_s1',
    'agcon_s1': 'caava_s1',
}


def run_name(cfg, seed):
    return f'{cfg}_s{seed}'


def run_dir(name):
    return os.path.join(MODELS, ALIASES.get(name, name))


def all_runs(groups=None, seeds=None, configs=None):
    out = []
    for seed in (seeds or sorted(set(s for v in GROUP_SEEDS.values() for s in v))):
        for cfg, (grp, _, _) in CONFIGS.items():
            if seed not in GROUP_SEEDS[grp] and not seeds:
                continue
            if groups and grp not in groups:
                continue
            if configs and cfg not in configs:
                continue
            out.append((cfg, seed))
    return out


def status(name):
    d = run_dir(name)
    if os.path.exists(os.path.join(d, 'done.json')):
        return 'done'
    if name in ALIASES and os.path.exists(os.path.join(d, 'model_best.pth')):
        return 'done'  # pre-existing completed run (pre-dates done.json)
    if os.path.exists(os.path.join(d, 'meta.pth')):
        return 'partial'
    return 'todo'


def command(cfg, seed):
    name = run_name(cfg, seed)
    return [PY, os.path.join(ROOT, 'train.py'), '--name', name, '--seed', str(seed),
            '--resume', os.path.join(MODELS, name)] + COMMON + CONFIGS[cfg][1]


def _tail(path, nbytes=4000):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode('utf-8', 'replace')
    except OSError:
        return ''


def show_progress(runs):
    """One-screen overview: finished / in-progress / queued, with epoch and Dice info."""
    import re
    import pandas as pd
    n_done = 0
    total_epoch_s, n_epochs = 0.0, 0
    print(f'{"run":22s} {"status":8s} {"epochs":>6s} {"best val Dice":>13s} {"best ep":>7s} {"min/ep":>6s}  current')
    for cfg, seed in runs:
        name = run_name(cfg, seed)
        st = status(name)
        d = run_dir(name)
        ep = best = best_ep = mpe = ''
        log = os.path.join(d, 'log.csv')
        if os.path.exists(log):
            try:
                df = pd.read_csv(log)
                if len(df):
                    i = df['val_dice'].astype(float).idxmax()
                    ep, best, best_ep = str(len(df)), f'{float(df.val_dice[i]):.4f}', str(int(df.epoch[i]))
                    if 'epoch_seconds' in df and df['epoch_seconds'].notna().any():
                        s = df['epoch_seconds'].dropna().astype(float)
                        mpe = f'{s.mean() / 60:.1f}'
                        if name not in ALIASES:
                            total_epoch_s += s.sum(); n_epochs += len(s)
            except Exception:
                pass
        cur = ''
        if st != 'done':
            sp = os.path.join(d, 'train_stdout.log')
            running = os.path.exists(sp) and time.time() - os.path.getmtime(sp) < 180
            if running:
                st = 'RUNNING'
                t = _tail(sp, 20000).replace('\r', '\n')
                bars = re.findall(r'(\d+%\|.*?\|\s*\d+/\d+ \[[^\]]*\])', t)
                epochs = re.findall(r'Epoch \[(\d+)/(\d+)\]', t)
                if bars:
                    phase = 'val' if bars[-1].split('/')[1].startswith(('947 ', '947[')) else 'train'
                    cur = (f'epoch {epochs[-1][0]} {phase}: ' if epochs else '') + re.sub(r'\|.*?\|', '', bars[-1])
            elif st == 'todo':
                st = 'queued'
        n_done += st == 'done'
        print(f'{name:22s} {st:8s} {ep:>6s} {best:>13s} {best_ep:>7s} {mpe:>6s}  {cur}')
    print(f'\n{n_done}/{len(runs)} runs done.', end='')
    if n_epochs:
        left = len(runs) - n_done
        print(f' Avg {total_epoch_s / n_epochs / 60:.1f} min/epoch so far; '
              f'~{left * 38 * total_epoch_s / n_epochs / 3600:.0f} h left (assuming ~38 epochs/run).')
    else:
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['list', 'run', 'progress'])
    ap.add_argument('--group', nargs='*', choices=['ablation', 'vertex'])
    ap.add_argument('--seeds', nargs='*', type=int)
    ap.add_argument('--configs', nargs='*')
    ap.add_argument('--parallel', type=int, default=1)
    a = ap.parse_args()

    runs = all_runs(a.group, a.seeds, a.configs)
    if a.action == 'progress':
        show_progress(runs)
        return
    if a.action == 'list':
        for cfg, seed in runs:
            n = run_name(cfg, seed)
            print(f'{n:22s} {status(n):8s} {CONFIGS[cfg][2]}' + (f'  [reuses {ALIASES[n]}]' if n in ALIASES else ''))
        return

    queue = [(c, s) for c, s in runs if status(run_name(c, s)) != 'done']
    # ablation runs first (all seeds), then the vertex sweep
    queue.sort(key=lambda cs: (CONFIGS[cs[0]][0] != 'ablation', cs[1]))
    print(f'{len(queue)} runs to train, {a.parallel} at a time. '
          f'Watch progress in another terminal with:  python experiments.py progress', flush=True)
    active = []
    restarts = {}
    last_report = 0.0
    while queue or active:
        while queue and len(active) < a.parallel:
            cfg, seed = queue.pop(0)
            name = run_name(cfg, seed)
            os.makedirs(os.path.join(MODELS, name), exist_ok=True)
            log_path = os.path.join(MODELS, name, 'train_stdout.log')
            logf = open(log_path, 'a', encoding='utf-8')
            print(f'[{time.strftime("%m-%d %H:%M")}] start {name}' +
                  (f' (resume attempt {restarts[name]})' if restarts.get(name) else ''), flush=True)
            p = subprocess.Popen(command(cfg, seed), cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                 env={**os.environ, 'PYTHONUNBUFFERED': '1'})
            active.append((name, (cfg, seed), p, logf, log_path))
        time.sleep(30)
        for item in list(active):
            name, cs, p, logf, log_path = item
            stalled = p.poll() is None and time.time() - os.path.getmtime(log_path) > STALL_SECONDS
            if stalled:
                print(f'[{time.strftime("%m-%d %H:%M")}] {name}: no output for {STALL_SECONDS // 60} min -> '
                      'killing and resuming', flush=True)
                subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], capture_output=True)
                p.wait()
            if p.poll() is not None:
                logf.close()
                active.remove(item)
                if status(name) == 'done':
                    print(f'[{time.strftime("%m-%d %H:%M")}] finished {name}', flush=True)
                elif restarts.get(name, 0) < MAX_RESTARTS:
                    restarts[name] = restarts.get(name, 0) + 1
                    print(f'[{time.strftime("%m-%d %H:%M")}] {name} stopped (exit {p.returncode}); '
                          'will resume from its last saved epoch', flush=True)
                    queue.insert(0, cs)
                else:
                    print(f'[{time.strftime("%m-%d %H:%M")}] FAILED {name} after {MAX_RESTARTS} restarts; '
                          f'see {log_path}', flush=True)
        # short heartbeat every 10 min so the window is never silent
        if time.time() - last_report > 600 and active:
            last_report = time.time()
            for name, _, _, _, log_path in active:
                try:
                    import pandas as pd
                    lp = os.path.join(MODELS, name, 'log.csv')
                    n = len(pd.read_csv(lp)) if os.path.exists(lp) else 0
                    t = _tail(log_path, 3000).replace('\r', '\n').strip().splitlines()
                    print(f'[{time.strftime("%m-%d %H:%M")}] {name}: {n} epoch(s) done | {t[-1].strip() if t else ""}',
                          flush=True)
                except Exception:
                    pass


if __name__ == '__main__':
    main()
