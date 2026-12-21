"""E6 -- Pre-registered predictions for the reserved final cases, computed from (r, s) ONLY.

The final parameters are taken from the README ((r, s) = (0.04, 1.4) and (0.01, 2.8)); no file in
data/final is opened. For each final (r, s), sampler, frozen-protocol schedule and N, write
  P0            exact rare-region probability (closed form)
  pred_width    P(v_eff) - P(0)        (E3, Euler mechanism; expected LOWER BOUND for Euler)
  pred_last     last-jump prediction   (E3, DDIM / DPM-Solver++ mechanism; MC with 200k draws)
Tolerances used by the pass/fail rules are calibrated on development simulations (mechanism_runs.csv)
at the bracketing separations, and printed here so they are frozen with the predictions.

Output  results/e6_predictions.csv
Usage   python -m src.e6_predictions
"""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
from src.mechanism import predict, predict_last, B, V
from src.prob_alloc import P
from src.prob_alloc_experiment import grid_for

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
FINAL = [(.04, 1.4), (.01, 2.8)]                       # from README, not from data/final
SAMPS = ['euler', 'ddim', 'dpm']
SCHEDS = ['uniform', 'quadratic', 'logvar', 'prob_a0.75']
NS = [4, 8, 16, 32]
BRACKET = {1.4: [1.2, 1.6], 2.8: [2.4, 3.0]}


def main():
    rows = []
    for r, s in FINAL:
        for samp in SAMPS:
            for sc in SCHEDS:
                for N in NS:
                    g = grid_for(sc, N, r, s, B, V)
                    ve, c, pw = predict(samp, g, r, s)
                    rows.append({'rare_weight': r, 'separation': s, 'sampler': samp, 'schedule': sc, 'steps': N,
                                 'P0_exact': float(P(0., r, s, B)), 'v_eff': ve, 'v_penultimate': float(g[-2]),
                                 'pred_width': pw, 'pred_last': predict_last(samp, g, r, s)})
    keys = list(rows[0])
    with open(OUT / 'e6_predictions.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {OUT / 'e6_predictions.csv'}")
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    for (r, s), g in df.groupby(['rare_weight', 'separation']):
        print(f'\nfinal r={r}, s={s}: exact P(0) = {g.P0_exact.iloc[0]:.5f}')
        print(g.pivot_table(index=['sampler', 'schedule'], columns='steps',
                            values=['pred_width', 'pred_last']).round(4).to_string())

    # tolerance calibration on development simulations at bracketing separations
    m = pd.read_csv(OUT / 'mechanism_runs.csv')
    m = m[(m.source == 'sim') & m.schedule.isin(['uniform', 'quadratic', 'logvar'])]
    print('\nDevelopment calibration (simulated mixtures, 10k points): residual quantiles')
    for s, br in BRACKET.items():
        for samp in SAMPS:
            x = m[(m.sampler == samp) & m.separation.isin(br)]
            rw, rl = x.paired_error - x.pred_error, x.paired_error - x.pred_last
            print(f'  s~{s} {samp:5s} width resid q01/q05/q95/q99 {np.round(np.quantile(rw, [.01, .05, .95, .99]), 4)}'
                  f'  P(resid>0)={np.mean(rw > 0):.2f} | last resid q01/q99 {np.round(np.quantile(rl, [.01, .99]), 4)}'
                  f'  max|.|={np.abs(rl).max():.4f}')


if __name__ == '__main__':
    main()
