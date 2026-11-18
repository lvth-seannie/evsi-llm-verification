"""
Case Generation and Case Selection.

Run from the project root:   python src/cases.py

Steps
  1. Candidates. Every row of the baseline table becomes one candidate case with clean facts:
     the announced delay, the replacement quote and its lead time (as they will be stated in the messages).
  2. Groups. Using the clean facts and the central setting, each candidate gets one decision group:
       verify_pays    EVSI > fee: buying the report is WORTH it
       state_matters  the best action depends on short and long delay state, but the report is NOT worth its fee
       obvious        the same action is best in both delay states
  3. Split by Date Block. Development cases come from a few months (date blocks), held-out cases from
     all other months, so no month is shared between the two sets.
  4. Selection. Per group: 8 development and 80 held-out cases, at most one case per date, spread over
     the date blocks. Selection uses clean facts only, before any extractor has run.
  5. Each selected case gets a hidden true delay state, a pre-drawn random number for the report
     (so every input condition sees the same report), a wording family and its two messages.
  6. Cases are shuffled and get neutral ids (D-01, H-001, ...). Only `messages` and `booking_id`
     may be shown to an extractor; every other field stays hidden from it.

Outputs (data/cases/)
  dev_cases.jsonl, heldout_cases.jsonl   one case per line
  selection_log.csv                      every candidate with its group and whether it was selected
  selection_summary.json                 counts, natural group shares (for reweighting), seed and setting
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# make the other files in src/ importable when this file is run as "python src/cases.py"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from feasibility_check import best_cost
from templates import VESSEL_NAMES, quote_message, status_message

# ---------------------------------------------------------------------------
# 1. Candidates with Clean Facts
# ---------------------------------------------------------------------------
def build_candidates(baseline, setting):
    """Make one candidate case per baseline row, with the facts its messages will state."""
    columns = ['date', 'year', 'blk', 'dest_iso3', 'remaining', 'late_extra', 'exped_replc_cost']
    cand = baseline[columns].copy()
    cand['row_id'] = range(len(cand))

    # the delay is stated in whole days
    cand['delay_days'] = cand['late_extra'].round().astype(int)

    # the quote is stated to the nearest 100 usd, e.g. 17656 -> 17700
    step = cfg.QUOTE_ROUNDING_USD
    cand['quote_usd'] = ((cand['exped_replc_cost'] / step).round() * step).astype(int)

    # the replacement lead time is the same for every case
    cand['lead_days'] = setting['t_e']

    # the scheduled arrival is known from the booking, so it is not extracted from a message
    cand['scheduled_days_to_arrival'] = cand['remaining'].round().astype(int)
    return cand


# ---------------------------------------------------------------------------
# 2. Decision Groups
# ---------------------------------------------------------------------------
def decision_quantities(scheduled_days, delay_days, quote_usd, lead_days, setting):
    """Compute EVSI and the best action in each delay state, for many cases at once (numpy arrays).

    Same cost model as feasibility_check.py. Day 0 is the decision moment, and ties go to Wait.
    """
    b = setting['buf']     # days of stock
    c = setting['c']       # downtime cost per day
    p = setting['p']       # prior probability of the long delay
    r = setting['r']       # report reliability
    tau = setting['tau']   # days until the report arrives

    # arrival day of the original shipment in each delay state
    arrival_short = scheduled_days + delay_days
    arrival_long = scheduled_days + setting['long_extra']

    # cost of waiting: downtime from the day the stock runs out until the shipment arrives
    wait_short = c * np.maximum(0, arrival_short - b)
    wait_long = c * np.maximum(0, arrival_long - b)

    # cost of expediting now: the quote plus downtime until the first goods arrive
    exp_short = quote_usd + c * np.maximum(0, np.minimum(arrival_short, lead_days) - b)
    exp_long = quote_usd + c * np.maximum(0, np.minimum(arrival_long, lead_days) - b)

    # cost of expediting after the report arrives (the order is placed tau days later)
    exp_short_late = quote_usd + c * np.maximum(0, np.minimum(arrival_short, tau + lead_days) - b)
    exp_long_late = quote_usd + c * np.maximum(0, np.minimum(arrival_long, tau + lead_days) - b)

    # best expected cost without the report
    cost_now, _ = best_cost(p, wait_short, wait_long, exp_short, exp_long)

    # probability that the report says "long", and what we believe after each answer (Bayes' rule)
    p_says_long = r * p + (1 - r) * (1 - p)
    belief_long_if_says_long = r * p / p_says_long
    belief_long_if_says_short = (1 - r) * p / (1 - p_says_long)

    # best expected cost after each possible report
    cost_if_says_long, _ = best_cost(belief_long_if_says_long,
                                     wait_short, wait_long, exp_short_late, exp_long_late)
    cost_if_says_short, _ = best_cost(belief_long_if_says_short,
                                      wait_short, wait_long, exp_short_late, exp_long_late)

    # EVSI = cost without the report minus expected cost with the report (never below 0)
    expected_cost_with_report = p_says_long * cost_if_says_long + (1 - p_says_long) * cost_if_says_short
    evsi = np.maximum(cost_now - expected_cost_with_report, 0.0)

    # best action if we knew the delay state for sure
    best_if_short = np.where(exp_short < wait_short, 'expedite', 'wait')
    best_if_long = np.where(exp_long < wait_long, 'expedite', 'wait')
    return evsi, best_if_short, best_if_long


def assign_groups(cand, setting):
    """Add EVSI, the best actions and the decision group to every candidate."""
    evsi, best_short, best_long = decision_quantities(
        cand['scheduled_days_to_arrival'].to_numpy(),
        cand['delay_days'].to_numpy(),
        cand['quote_usd'].to_numpy(dtype=float),
        cand['lead_days'].to_numpy(),
        setting)

    cand = cand.copy()
    cand['evsi_usd'] = evsi.round(2)
    cand['best_if_short'] = best_short
    cand['best_if_long'] = best_long

    # the first rule that applies decides the group
    groups = []
    for value, short, long in zip(evsi, best_short, best_long):
        if value > setting['f']:
            groups.append('verify_pays')
        elif short != long:
            groups.append('state_matters')
        else:
            groups.append('obvious')
    cand['group'] = groups
    return cand


# ---------------------------------------------------------------------------
# 3. Development and Held-out Date Blocks
# ---------------------------------------------------------------------------
def choose_dev_blocks(cand, rng):
    """Pick N_DEV_BLOCKS_PER_YEAR months per year that contain enough cases of every group."""
    dev_blocks = []
    for year in sorted(cand['year'].unique()):
        # a month is eligible if every group has enough different dates in it
        eligible = []
        for blk, month in cand[cand['year'] == year].groupby('blk'):
            dates_per_group = month.groupby('group')['date'].nunique()
            enough = all(dates_per_group.get(g, 0) >= cfg.N_DEV_PER_GROUP for g in cfg.GROUPS)
            if enough:
                eligible.append(blk)

        if len(eligible) < cfg.N_DEV_BLOCKS_PER_YEAR:
            raise RuntimeError(f'not enough eligible development blocks in {year}')

        picked = rng.choice(eligible, size=cfg.N_DEV_BLOCKS_PER_YEAR, replace=False)
        dev_blocks = dev_blocks + sorted(picked)
    return dev_blocks


# ---------------------------------------------------------------------------
# 4. Selection within a Set of Blocks
# ---------------------------------------------------------------------------
def select_spread(pool, n, rng):
    """Draw n cases from `pool`: at most one case per date, spread evenly over the months.

    Method: shuffle the pool, then go through the months in turn and take one new date from each,
    until n cases are chosen.
    """
    pool = pool.sample(frac=1, random_state=rng.integers(1 << 31))   # random order

    # for every month, the list of its candidate rows (in the shuffled order)
    rows_per_month = {}
    for idx, blk in zip(pool.index, pool['blk']):
        rows_per_month.setdefault(blk, []).append(idx)

    chosen = []
    used_dates = set()
    while len(chosen) < n:
        added_this_round = False
        for blk, rows in rows_per_month.items():
            # take the first row of this month whose date is not used yet
            for idx in rows:
                date = pool.at[idx, 'date']
                if date not in used_dates:
                    chosen.append(idx)
                    used_dates.add(date)
                    rows.remove(idx)
                    added_this_round = True
                    break
            if len(chosen) == n:
                break
        if not added_this_round:
            raise RuntimeError(f'only {len(chosen)} cases with distinct dates available, {n} needed')
    return pool.loc[chosen]


# ---------------------------------------------------------------------------
# 5. Turning a Selected Candidate into a Case
# ---------------------------------------------------------------------------
def make_case(row, split, family, setting):
    """Build the full case (facts, hidden state, messages) from one selected candidate row."""
    # one random generator per case, so a case does not change when other cases are added
    rng = np.random.default_rng([cfg.RANDOM_SEED, int(row['row_id'])])
    vessels = rng.choice(VESSEL_NAMES, size=2, replace=False)

    case = {
        'case_id': None,                  # filled in after shuffling, see generate()
        'split': split,
        'group': row['group'],
        'family': family,
        'family_seen_in_dev': family in cfg.SEEN_FAMILIES,
        'row_id': int(row['row_id']),
        'decision_date': row['date'].date(),
        'year': int(row['year']),
        'blk': row['blk'],
        'dest_iso3': row['dest_iso3'],
        'booking_id': f'BK-{20000 + int(row["row_id"])}',        # unique per row
        'other_booking_id': f'BK-{70000 + int(row["row_id"])}',  # a shipment that is not ours
        'vessel': str(vessels[0]),
        'other_vessel': str(vessels[1]),

        # known to the company, not extracted
        'scheduled_days_to_arrival': int(row['scheduled_days_to_arrival']),

        # clean facts: what a perfect extractor returns
        'facts': {
            'delay_days': int(row['delay_days']),
            'quote_usd': int(row['quote_usd']),
            'lead_days': int(row['lead_days']),
        },

        # hidden from all extractors
        'true_state': 'long' if rng.random() < setting['p'] else 'short',
        'report_uniform': float(rng.random()),   # the report is correct if report_uniform < r
        'evsi_usd_central': float(row['evsi_usd']),
        'best_if_short': row['best_if_short'],
        'best_if_long': row['best_if_long'],
    }

    status_text, status_traps = status_message(case, family, rng)
    quote_text, quote_traps = quote_message(case, family, rng)
    case['messages'] = {'status': status_text, 'quote': quote_text}
    case['traps'] = {**status_traps, **quote_traps}     # misleading numbers, for error analysis

    case['decision_date'] = case['decision_date'].isoformat()   # date -> text, so it can be saved as JSON
    return case


def assign_families(n, families):
    """Hand out families in turn, e.g. n=8 over [a, b, c] -> a b c a b c a b."""
    result = []
    for i in range(n):
        result.append(families[i % len(families)])
    return result


def shuffle_and_number(cases, prefix, digits, rng):
    """Put the cases in random order and number them, e.g. prefix 'H', digits 3 -> H-001, H-002, ..."""
    order = rng.permutation(len(cases))
    shuffled = [cases[i] for i in order]
    for k, case in enumerate(shuffled, start=1):
        case['case_id'] = f'{prefix}-{k:0{digits}d}'
    return shuffled


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def generate(setting=cfg.CENTRAL_SETTING):
    """Run steps 1 to 6. Returns the development cases, the held-out cases,
    the candidate table (for the selection log) and the development months."""
    rng = np.random.default_rng(cfg.RANDOM_SEED)

    # steps 1 and 2
    baseline = pd.read_csv(cfg.BASELINE_PATH, parse_dates=['date'])
    cand = build_candidates(baseline, setting)
    cand = assign_groups(cand, setting)

    # step 3
    dev_blocks = choose_dev_blocks(cand, rng)
    cand['split_pool'] = np.where(cand['blk'].isin(dev_blocks), 'dev', 'heldout')
    cand['selected_as'] = ''

    # steps 4 and 5, one group at a time
    dev_cases = []
    heldout_cases = []
    
    for group in cfg.GROUPS:
        # development cases: seen families only
        dev_pool = cand[(cand['split_pool'] == 'dev') & (cand['group'] == group)]
        dev_pick = select_spread(dev_pool, cfg.N_DEV_PER_GROUP, rng)
        dev_families = assign_families(len(dev_pick), cfg.SEEN_FAMILIES)
        for i in range(len(dev_pick)):
            row = dev_pick.iloc[i]
            dev_cases.append(make_case(row, 'dev', dev_families[i], setting))
        cand.loc[dev_pick.index, 'selected_as'] = 'dev'

        # held-out cases: first half with seen families, second half with unseen families
        held_pool = cand[(cand['split_pool'] == 'heldout') & (cand['group'] == group)]
        held_pick = select_spread(held_pool, cfg.N_HELDOUT_PER_GROUP, rng)
        half = cfg.N_HELDOUT_PER_GROUP // 2
        held_families = (assign_families(half, cfg.SEEN_FAMILIES)
                         + assign_families(cfg.N_HELDOUT_PER_GROUP - half, cfg.UNSEEN_FAMILIES))
        
        for i in range(len(held_pick)):
            row = held_pick.iloc[i]
            heldout_cases.append(make_case(row, 'heldout', held_families[i], setting))
        cand.loc[held_pick.index, 'selected_as'] = 'heldout'

    # step 6: shuffle and give neutral ids, so neither the order nor the id reveals the group
    dev_cases = shuffle_and_number(dev_cases, 'D', 2, rng)          # D-01 ... D-24
    heldout_cases = shuffle_and_number(heldout_cases, 'H', 3, rng)  # H-001 ... H-240

    # write the case id into the candidate table, for the selection log
    id_by_row = {}
    for case in dev_cases + heldout_cases:
        id_by_row[case['row_id']] = case['case_id']
    cand['case_id'] = cand['row_id'].map(id_by_row).fillna('')

    return dev_cases, heldout_cases, cand, dev_blocks


def write_jsonl(cases, path):
    """Save the cases as JSON Lines: one case per line."""
    with open(path, 'w', encoding='utf-8') as fh:
        for case in cases:
            fh.write(json.dumps(case, ensure_ascii=False) + '\n')


def main():
    cfg.DATA_CASES.mkdir(parents=True, exist_ok=True)
    dev_cases, heldout_cases, cand, dev_blocks = generate()

    write_jsonl(dev_cases, cfg.DEV_CASES_PATH)
    write_jsonl(heldout_cases, cfg.HELDOUT_CASES_PATH)
    cand.drop(columns=['exped_replc_cost']).to_csv(cfg.SELECTION_LOG_PATH, index=False)

    # group shares among all held-out candidates, used later to reweight results to a random draw
    heldout_pool = cand[cand['split_pool'] == 'heldout']
    summary = {
        'seed': cfg.RANDOM_SEED,
        'setting': cfg.CENTRAL_SETTING,
        'dev_blocks': dev_blocks,
        'n_candidates': len(cand),
        'n_dev': len(dev_cases),
        'n_heldout': len(heldout_cases),
        'natural_group_shares_heldout_pool': heldout_pool['group'].value_counts(normalize=True).round(4).to_dict(),
        'natural_group_shares_all': cand['group'].value_counts(normalize=True).round(4).to_dict(),
    }
    cfg.SELECTION_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(f'candidates: {len(cand)}  |  development blocks: {", ".join(dev_blocks)}')
    print(f'written: {len(dev_cases)} development cases, {len(heldout_cases)} held-out cases')
    print('natural group shares (held-out pool):', summary['natural_group_shares_heldout_pool'])


if __name__ == '__main__':
    main()