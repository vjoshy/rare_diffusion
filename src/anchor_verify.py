"""Is the 1024-step quadratic anchor converged, and is it unbiased?

Development cases only; never reads data/final.

Check 1 (drift, same terminal points): compare the anchor with finer and independent
solves started from the SAME 5,000 terminal points, so terminal-draw noise cancels:
    quad2048, quad4096         finer Euler on the same quadratic grid
    heun256                    2nd-order Heun on the quadratic grid (512 score evals)
    uniform1024                the gap the paper claims, for scale
  Pass: per separation, flips(quad4096 vs anchor) <= 1/5 of flips(uniform1024 vs anchor),
  and heun256 lands about as close to quad4096 as the anchor does.

Check 2 (bias, independent samples): two-sample z of anchor frequency (n=5,000) vs
reference frequency (n=50,000) per case. Pass: |mean z| < 2/sqrt(12) and
sum z^2 < chi2_12 95th percentile. Containment in reference_wilson_95 is reported
for information only (it ignores the anchor's own sampling noise).

Outputs results/anchor_verify.csv (drift rows) and results/anchor_verify_z.csv.

Usage:
  python -m src.anchor_verify
"""
from pathlib import Path
import csv, json
import numpy as np
from scipy.stats import chi2
from src.starter import score, rare_region, wilson
from src.sweep import load_case, solve_hits, paired_stats, SCHEDULES

ROOT = Path(__file__).resolve().parent.parent
ANCHOR = ('quadratic', 1024)


def heun_sample(terminal, grid, means, weights, base_variance):
    """Explicit trapezoid (Heun) integration of dx/dv = -score/2 over a variance grid."""
    f = lambda x, v: -.5 * score(x, v, means, weights, base_variance)
    x = np.array(terminal, dtype=float, copy=True)
    for v, next_v in zip(grid[:-1], grid[1:]):
        h = next_v - v
        k1 = f(x, v)
        k2 = f(x + h * k1, next_v)
        x += h * .5 * (k1 + k2)
    return x


def heun_hits(d, sched, steps):
    u = np.linspace(1, 0, steps + 1)
    grid = float(d['terminal_variance']) * SCHEDULES[sched](u)
    gen = heun_sample(d['terminal'], grid, d['means'], d['weights'], float(d['base_variance']))
    return rare_region(gen, d['means'])


def write_csv(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    cases = [c for c in json.loads((ROOT / 'data/manifest.json').read_text())['cases']
             if c['split'] == 'development']
    drift, zrows = [], []
    for c in cases:
        print(f"running {c['name']} ...", flush=True)
        d = load_case(c)
        h = {name: solve_hits(d, s, n)[1] for name, (s, n) in
             {'quad1024': ANCHOR, 'quad2048': ('quadratic', 2048), 'quad4096': ('quadratic', 4096),
              'uniform1024': ('uniform', 1024)}.items()}
        h['heun256'] = heun_hits(d, 'quadratic', 256)

        meta = {'case': c['name'], 'rare_weight': c['rare_weight'],
                'separation': c['separation'], 'seed': c['seed']}
        for x, y in [('quad2048', 'quad1024'), ('quad4096', 'quad1024'), ('quad4096', 'quad2048'),
                     ('heun256', 'quad1024'), ('heun256', 'quad4096'), ('uniform1024', 'quad1024')]:
            drift.append({**meta, 'compare': f'{x} - {y}', **paired_stats(h[x], h[y])})

        # Anchor vs independent 50k reference.
        ref = rare_region(d['reference'], d['means'])
        n_a, n_r = len(h['quad1024']), len(ref)
        pa, pr = float(h['quad1024'].mean()), float(ref.mean())
        z = (pa - pr) / np.sqrt(pa * (1 - pa) / n_a + pr * (1 - pr) / n_r)
        lo, hi = wilson(int(ref.sum()), n_r)
        zrows.append({**meta, 'anchor_prob': pa, 'ref_prob': pr, 'diff': pa - pr, 'z': float(z),
                      'ref_wilson_lo': lo, 'ref_wilson_hi': hi, 'anchor_in_ref_wilson': lo <= pa <= hi})

    out = ROOT / 'results'
    write_csv(drift, out / 'anchor_verify.csv')
    write_csv(zrows, out / 'anchor_verify_z.csv')

    # ---- Check 1: drift ----
    print('\nCheck 1: same-point flips (into / out of rare), per case')
    comps = list(dict.fromkeys(r['compare'] for r in drift))
    print(f"  {'case':32s}" + ''.join(f'{c:>24s}' for c in comps))
    for c in cases:
        cell = {r['compare']: r for r in drift if r['case'] == c['name']}
        print(f"  {c['name']:32s}" + ''.join(
            f"{cell[k]['flips_into_rare']:>13d} / {cell[k]['flips_out_of_rare']:<8d}" for k in comps))

    tot = lambda s, comp: sum(r['flips_into_rare'] + r['flips_out_of_rare'] for r in drift
                              if r['separation'] == s and r['compare'] == comp)
    ok_all = True
    for s in sorted({c['separation'] for c in cases}):
        a2, a4, b24 = tot(s, 'quad2048 - quad1024'), tot(s, 'quad4096 - quad1024'), tot(s, 'quad4096 - quad2048')
        u, hq, ha = tot(s, 'uniform1024 - quad1024'), tot(s, 'heun256 - quad4096'), tot(s, 'heun256 - quad1024')
        drift_ok = a4 <= u / 5
        heun_ok = hq <= 2 * a4 + 2
        ok_all &= drift_ok and heun_ok
        print(f'\n  separation {s} (totals over 6 cases):')
        print(f'    anchor drift  quad4096 vs anchor = {a4} flips;  uniform1024 vs anchor = {u} flips'
              f'  -> ratio {a4 / u if u else float("nan"):.2f}  [{"PASS" if drift_ok else "FAIL"}: <= 0.20]')
        print(f'    halving       1024->2048: {a2},  2048->4096: {b24},  1024->4096: {a4}'
              f'  (first-order Euler predicts ~a, ~a/2, ~1.5a)')
        print(f'    Heun cross    heun256 vs quad4096 = {hq};  heun256 vs anchor = {ha}'
              f'  [{"PASS" if heun_ok else "FAIL"}: heun-vs-4096 <= 2x anchor drift + 2]')
        print(f'    Richardson    anchor error vs continuous limit ~ 4/3 x (1024->4096) '
              f'= {4 / 3 * a4 / 6 / 5000:+.5f} per case (as frequency)')

    # ---- Check 2: bias ----
    print('\nCheck 2: anchor vs 50k reference, two-sample z')
    for r in zrows:
        print(f"  {r['case']:32s} anchor {r['anchor_prob']:.4f}  ref {r['ref_prob']:.5f}  "
              f"z {r['z']:+5.2f}  in ref_wilson_95: {r['anchor_in_ref_wilson']}")
    for label, sel in [('all 12', zrows)] + [(f'sep {s}', [r for r in zrows if r['separation'] == s])
                                             for s in sorted({r['separation'] for r in zrows})]:
        zs = np.array([r['z'] for r in sel])
        k = len(zs)
        mz, ss = zs.mean(), float((zs ** 2).sum())
        crit = chi2.ppf(.95, k)
        bias_ok, disp_ok = abs(mz) < 2 / np.sqrt(k), ss < crit
        if label == 'all 12':
            ok_all &= bias_ok and disp_ok
        print(f'  {label:7s} mean z {mz:+.3f} [{"PASS" if bias_ok else "FAIL"}: |.| < {2 / np.sqrt(k):.2f}]   '
              f'mean z^2 {ss / k:.3f}, sum {ss:.2f}, p {chi2.sf(ss, k):.3f} '
              f'[{"PASS" if disp_ok else "FAIL"}: sum < {crit:.2f}]')
    n_in = sum(r['anchor_in_ref_wilson'] for r in zrows)
    print(f'  (informational) anchor inside reference_wilson_95: {n_in}/12')

    print(f"\nOverall: {'PASS' if ok_all else 'FAIL'}")
    print(f"wrote {out / 'anchor_verify.csv'} and {out / 'anchor_verify_z.csv'}")


if __name__ == '__main__':
    main()
