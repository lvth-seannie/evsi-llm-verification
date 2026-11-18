"""
Feasibility Check for the Wait vs. Expedite decision (no LLM involved).

Question: With the data and the assumed numbers we have, is there a region where
  (1) waiting is the best action,
  (2) expediting is the best action, and
  (3) buying a verification report is worth its fee?
  
If one of the three almost never happens (below 10% of the grid), the design has no
interesting decision to study and the assumed ranges must be changed first.

This is the control side only: the controller reads the verification report perfectly
(structured input, no extraction error). LLM extraction errors are studied later.

Run:   python3 feasibility_check.py
Reads: evsi_baseline_dt.csv (same folder)
Writes: feasibility_grid.csv (one row per parameter combination, shares of the 4500 data rows)

Time convention (same as the parameter sheet): day 0 is the decision moment.
  T_S, T_L = days until the original shipment is usable in the short / long delay state
  b        = days until the stock runs out
  t_E      = days from placing a replacement order until the replacement is usable
  tau      = days from asking for a report until it arrives (stock keeps being used meanwhile)

Costs [USD]:
  Downtime of the original shipment in state k:  c * max(0, T_k - b)
  Wait in state k:                               c * max(0, T_k - b)
  Expedite at day 0 in state k:                  C_E + c * max(0, min(T_k, t_E) - b)
  Expedite after the report (day tau):           C_E + c * max(0, min(T_k, tau + t_E) - b)
  The replacement ends the downtime only if it arrives before the original shipment, so min(T_k, ...).
  C_E is paid in full whenever the replacement is ordered (assumption, to be confirmed).

Report: sensitivity s = P(report says long | long), specificity q = P(report says short | short).
  EVSI = cost of the best action now  -  expected cost of the best action after the report
  verify is worthwhile if EVSI > f (verification fee). Ties go to Wait.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MIN_SHARE = 0.10     # each of the three outcomes should happen in at least 10% of the grid

# ---------------------------------------------------------------------------
# Assumed numbers. None of these are data. Change them here and rerun.
# buf, long_extra and the freight / transit / delay columns come from the csv.
# ---------------------------------------------------------------------------
SWEEP = {
    # parameters that change the csv-based columns
    'buf':        [15, 25, 35],                 # days of stock, csv uses 25 (range 15 to 35)
    'long_extra': [7, 10, 14],                  # extra days in the long state, csv uses 10 (range 7 to 14)
    # parameters that are not in the csv (all synthetic placeholders, no source yet)
    'p':          [0.1, 0.3, 0.5, 0.7],         # initial probability of the long state
    'c':          [2000, 5000, 10000, 20000],   # downtime cost, usd per day
    't_e':        [3, 7, 14],                   # replacement lead time, days
    'tau':        [1, 3, 5],                    # verification duration, days
    'f':          [100, 500, 2000],             # verification fee, usd
    'report':     [(0.7, 0.7), (0.8, 0.8), (0.9, 0.9)],   # (sensitivity s, specificity q)
}


def load_data(path=HERE / 'evsi_baseline_dt.csv'):
    """read the baseline table and run a few sanity checks."""
    d = pd.read_csv(path, parse_dates=['date'])
    need = ['date', 'year', 'dest_iso3', 'remaining', 'late_extra', 'long_extra', 'buf',
            'short_state_dely', 'long_state_dely', 'exped_replc_cost']
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise SystemExit(f'missing columns in {path.name}: {missing}')
    if d[need].isna().any().any():
        raise SystemExit('missing values in the baseline table')
    if not (d['short_state_dely'] < d['long_state_dely']).all():
        raise SystemExit('short state is not shorter than long state in every row')
    print(f'data: {len(d):,} rows, {d["date"].nunique()} dates, {d["dest_iso3"].nunique()} destinations')
    return d


def best_cost(p_long, w_s, w_l, e_s, e_l):
    """lowest expected cost of Wait or Expedite under belief P(long) = p_long.
    Arrays in, arrays out. Returns (cost, expedite_is_best); ties go to Wait."""
    cost_wait = (1 - p_long) * w_s + p_long * w_l
    cost_exp = (1 - p_long) * e_s + p_long * e_l
    return np.minimum(cost_wait, cost_exp), cost_exp < cost_wait


def run_one(t_s, t_l, ce, buf, p, c, t_e, tau, f, s, q):
    """evaluate one parameter combination on all data rows (numpy arrays of the same length).
    returns shares: wait optimal, expedite optimal, verification worthwhile (all over the rows)."""
    # costs if we act now (day 0)
    w_s = c * np.maximum(0, t_s - buf)
    w_l = c * np.maximum(0, t_l - buf)
    e_s = ce + c * np.maximum(0, np.minimum(t_s, t_e) - buf)
    e_l = ce + c * np.maximum(0, np.minimum(t_l, t_e) - buf)
    # costs of expediting after the report (replacement starts at day tau)
    e_s_late = ce + c * np.maximum(0, np.minimum(t_s, tau + t_e) - buf)
    e_l_late = ce + c * np.maximum(0, np.minimum(t_l, tau + t_e) - buf)

    prior_cost, expedite_now = best_cost(p, w_s, w_l, e_s, e_l)

    # what the report says
    p_rep_long = s * p + (1 - q) * (1 - p)            # P(report says long)
    p_rep_short = 1 - p_rep_long
    post_long_if_long = s * p / p_rep_long            # P(long | report says long)
    post_long_if_short = (1 - s) * p / p_rep_short    # P(long | report says short)

    cost_rep_long, _ = best_cost(post_long_if_long, w_s, w_l, e_s_late, e_l_late)
    cost_rep_short, _ = best_cost(post_long_if_short, w_s, w_l, e_s_late, e_l_late)
    evsi = prior_cost - (p_rep_long * cost_rep_long + p_rep_short * cost_rep_short)
    evsi = np.maximum(evsi, 0.0)                      # remove float noise, EVSI is never negative

    return (~expedite_now).mean(), expedite_now.mean(), (evsi > f).mean()


def run_grid(d):
    """loop over all parameter combinations, one result row per combination."""
    rows = []
    year = d['year'].values
    ce = d['exped_replc_cost'].values.astype(float)
    t_s = d['short_state_dely'].values
    remaining = d['remaining'].values
    for buf, long_extra in product(SWEEP['buf'], SWEEP['long_extra']):
        t_l = remaining + long_extra       # long state recomputed so long_extra can be swept
        for p, c, t_e, tau, f, (s, q) in product(SWEEP['p'], SWEEP['c'], SWEEP['t_e'],
                                                  SWEEP['tau'], SWEEP['f'], SWEEP['report']):
            wait, exp, ver = run_one(t_s, t_l, ce, buf, p, c, t_e, tau, f, s, q)
            # same combination, only the 2023 rows and only the 2024 rows (freight is very different)
            by_year = {}
            for y in (2023, 2024):
                m = year == y
                by_year[y] = run_one(t_s[m], t_l[m], ce[m], buf, p, c, t_e, tau, f, s, q)
            rows.append(dict(buf=buf, long_extra=long_extra, p=p, c=c, t_e=t_e, tau=tau, f=f, s=s, q=q,
                             wait_optimal=wait, expedite_optimal=exp, verify_worthwhile=ver,
                             verify_2023=by_year[2023][2], verify_2024=by_year[2024][2],
                             expedite_2023=by_year[2023][1], expedite_2024=by_year[2024][1]))
    return pd.DataFrame(rows)


def main():
    d = load_data()
    grid = run_grid(d)
    grid.to_csv(HERE / 'feasibility_grid.csv', index=False)

    print(f'\nparameter combinations: {len(grid):,} (each evaluated on {len(d):,} data rows)')
    flags = {}
    for col, label in [('wait_optimal', 'wait is best'), ('expedite_optimal', 'expedite is best'),
                       ('verify_worthwhile', 'verification worth its fee')]:
        share = grid[col].mean()
        flags[col] = share < MIN_SHARE
        print(f'  {label:<28s} {share:6.1%}' + ('   <-- below 10%' if flags[col] else ''))
    print('all three at least 10%:', not any(flags.values()))

    print('\nshare where verification is worth its fee, by parameter value:')
    for col in ['buf', 'long_extra', 'p', 'c', 't_e', 'tau', 'f', 's']:
        part = grid.groupby(col)['verify_worthwhile'].mean()
        print(f'  {col:<11s}' + ', '.join(f'{k:g}: {v:.0%}' for k, v in part.items()))

    print('\nby freight year (cheap 2023 vs expensive 2024):')
    print(f'  expedite is best      2023: {grid["expedite_2023"].mean():.0%}   2024: {grid["expedite_2024"].mean():.0%}')
    print(f'  verification worth it 2023: {grid["verify_2023"].mean():.0%}   2024: {grid["verify_2024"].mean():.0%}')

    if any(flags.values()):
        print('\nSuggestions:')
        if flags['wait_optimal']:
            print('  - lower c or the expedite price, or make T_L closer to buf (smaller long_extra).')
        if flags['expedite_optimal']:
            print('  - raise c or long_extra, or lower the expedite multiplier (exped_mult in the notebook).')
        if flags['verify_worthwhile']:
            print('  - lower the fee range, add p values near the switching point, or raise s and q.')
    return grid, flags


if __name__ == '__main__':
    main()