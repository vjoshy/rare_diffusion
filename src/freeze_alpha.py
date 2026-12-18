"""E4 decision: choose ONE safeguard alpha from development cases only, then freeze it.

Decision rule (written before running this script; implements Section 6 "Decision rule" of
probability_based_allocation.tex):

  Candidates      alpha in {0, 0.25, 0.5, 0.75, 1}.  alpha = 1 IS the log-total-variance grid, so
                  "the rule does not help" is an allowed outcome, not a failure to decide.
  Cells           12 development cases x samplers {euler, ddim, dpm} x N in {4, 8, 16, 32}
                  (144 cells; 1 score evaluation per step, no pilot evaluations, so equal cost).
                  N = 2 and N >= 64 are excluded: at N = 2 every grid is degenerate, and at N >= 64
                  most cells sit at the Monte Carlo floor (see prob_alloc_dev.png).
  Primary         mean over cells of  |P_hat_alpha(0) - P(0)| - |P_hat_logvar(0) - P(0)|  (exact
                  closed-form P(0)); negative = better than logvar. 95% CI from a bootstrap of
                  terminal-point indices, resampled once per case and shared by all samplers,
                  schedules and N of that case (keeps the pairing); 2,000 replicates.
  Eligibility     C1  no sampler is made reliably worse: for each sampler separately, the lower
                      95% bound of its mean primary difference is <= 0.
                  C2  overall quality not traded away: mean sliced W2 to the anchor endpoints
                      over the same cells is at most 5% above logvar's.
  Selection       eligible alpha with the lowest primary mean. Ties within 1e-4 go to the larger
                  alpha (closer to the baseline, safer step-size bound).
  Secondary       |paired error vs RK4 anchor| (discretization only, no reference noise) is
                  reported for information; it does not enter the decision.

Writes results/frozen_settings.json (alpha, rule, protocol for the final cases, code hashes, git
HEAD). Never reads data/final.

Usage: python -m src.freeze_alpha          (after python -m src.prob_alloc_experiment)
"""
from pathlib import Path
import csv, datetime, hashlib, json, subprocess
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
CANDS = {0.: 'prob', .25: 'prob_a0.25', .5: 'prob_a0.5', .75: 'prob_a0.75', 1.: 'logvar'}
SAMPS = ['euler', 'ddim', 'dpm']
NS = [4, 8, 16, 32]
N_BOOT = 2000
W2_TOL = 1.05
TIE = 1e-4


def load():
    z = np.load(OUT / 'prob_alloc_hits.npz')
    cases = sorted({k.split('|')[0] for k in z.files})
    assert len(cases) == 12 and all(c.startswith('development_') for c in cases)
    return z, cases


def bootstrap(z, cases, rng):
    """Returns dict (alpha, sampler) -> (point estimate, replicate array) of the mean primary diff,
    plus the same for all samplers pooled, plus |paired error| means."""
    est = {}; reps = {}; paired = {}
    for c in cases:
        P0 = float(z[f'{c}|P0']); anchor = z[f'{c}|anchor'].astype(float)
        M = len(anchor)
        W = rng.multinomial(M, np.full(M, 1 / M), size=N_BOOT).astype(float) / M      # B x M weights
        cols, keys = [], []
        for samp in SAMPS:
            for a, sc in CANDS.items():
                for N in NS:
                    cols.append(z[f'{c}|{samp}|{sc}|{N}']); keys.append((samp, a, N))
        H = np.stack(cols, 1).astype(float)                                           # M x K
        ph, PB = H.mean(0), W @ H                                                     # K, B x K
        idx = {k: i for i, k in enumerate(keys)}
        for samp in SAMPS:
            for a in CANDS:
                for N in NS:
                    i, j = idx[(samp, a, N)], idx[(samp, 1., N)]
                    d = abs(ph[i] - P0) - abs(ph[j] - P0)
                    db = np.abs(PB[:, i] - P0) - np.abs(PB[:, j] - P0)
                    est.setdefault((a, samp), []).append(d)
                    reps.setdefault((a, samp), []).append(db)
                    paired.setdefault((a, samp), []).append(abs(ph[i] - anchor.mean()))
    out = {}
    for a in CANDS:
        for samp in SAMPS + ['all']:
            ss = SAMPS if samp == 'all' else [samp]
            e = np.mean(sum((est[(a, s)] for s in ss), []))
            r = np.mean(np.stack(sum((reps[(a, s)] for s in ss), [])), 0)
            p = np.mean(sum((paired[(a, s)] for s in ss), []))
            lo, hi = np.percentile(r, [2.5, 97.5])
            out[(a, samp)] = {'mean': float(e), 'lo': float(lo), 'hi': float(hi), 'abs_paired': float(p)}
    return out


def sliced_w2():
    rows = list(csv.DictReader(open(OUT / 'prob_alloc_runs.csv')))
    w = {}
    for a, sc in CANDS.items():
        sel = [float(r['sliced_w2_vs_anchor']) for r in rows if r['schedule'] == sc and r['sampler'] in SAMPS
               and int(r['steps']) in NS]
        assert len(sel) == 12 * len(SAMPS) * len(NS), (sc, len(sel))
        w[a] = float(np.mean(sel))
    return w


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import sys
    if (OUT / 'frozen_settings.json').exists() and '--force' not in sys.argv:
        sys.exit('results/frozen_settings.json exists (and may carry E5/E6 amendments); refusing to overwrite. '
                 'Pass --force only if you intend to redo the freeze.')
    z, cases = load()
    res = bootstrap(z, cases, np.random.default_rng(20261217))
    w2 = sliced_w2()
    print('Primary: mean over 144 cells of |Delta_alpha(0)| - |Delta_logvar(0)|  [95% bootstrap CI]; '
          'negative = better than logvar\n')
    print(f"{'alpha':>6} {'all samplers':>28} " + ''.join(f'{s:>28}' for s in SAMPS) +
          f"{'sliced W2':>11}{'C1':>4}{'C2':>4}{'|paired|':>10}")
    elig = {}
    for a in CANDS:
        c1 = all(res[(a, s)]['lo'] <= 0 for s in SAMPS)
        c2 = w2[a] <= W2_TOL * w2[1.]
        elig[a] = c1 and c2
        f = lambda d: f"{d['mean']:+.5f} [{d['lo']:+.5f},{d['hi']:+.5f}]"
        print(f'{a:6.2f} {f(res[(a, "all")]):>28} ' + ''.join(f'{f(res[(a, s)]):>28}' for s in SAMPS) +
              f'{w2[a]:11.4f}{"ok" if c1 else "NO":>4}{"ok" if c2 else "NO":>4}{res[(a, "all")]["abs_paired"]:10.5f}')
    best = min(res[(a, 'all')]['mean'] for a in CANDS if elig[a])
    chosen = max(a for a in CANDS if elig[a] and res[(a, 'all')]['mean'] <= best + TIE)
    print(f'\nFROZEN alpha = {chosen:g}  (schedule {CANDS[chosen]})')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    frozen = {
        'frozen_on': datetime.date.today().isoformat(),
        'alpha': chosen, 'schedule_name': CANDS[chosen],
        'decision_rule': __doc__.split('Decision rule')[1].split('Writes results')[0].strip(),
        'development_result': {f'alpha={a:g}': {s: res[(a, s)] for s in SAMPS + ['all']} | {'sliced_w2': w2[a],
                               'eligible': elig[a]} for a in CANDS},
        'final_protocol': {
            'cases': 'data/final: (r, s) = (0.04, 1.4) and (0.01, 2.8), seeds 940-942, all 6 files',
            'schedules': ['uniform', 'quadratic', 'logvar', CANDS[chosen]],
            'samplers': SAMPS, 'steps': NS, 'nfe': '1 score evaluation per step; grid costs 0 evaluations',
            'primary': '|P_hat(0) - P(0)| with closed-form P(0); paired difference vs logvar with the same '
                       'terminal-index bootstrap (2,000 reps); report per case, per seed and pooled',
            'secondary': ['signed Delta(0)', 'paired error vs RK4 anchor (log grid, 256 steps)',
                          'sliced W2 vs anchor endpoints', 'covariance error vs reference'],
            'note': 'E5 (distance to reference) and E6 (predicted failure condition) must be added to this '
                    'file BEFORE any script reads data/final.'},
        'code_sha256': {p: sha(ROOT / p) for p in ['src/prob_alloc.py', 'src/samplers.py', 'src/starter.py',
                                                   'src/prob_alloc_experiment.py', 'src/freeze_alpha.py']},
        'git_head_at_freeze': head,
    }
    (OUT / 'frozen_settings.json').write_text(json.dumps(frozen, indent=2))
    print(f"wrote {OUT / 'frozen_settings.json'}")


if __name__ == '__main__':
    main()
