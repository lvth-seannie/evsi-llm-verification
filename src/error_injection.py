"""
Error-Injection Test: Which Error, and How Large, Changes the Decision?

Run from the project root:   python src/error_injection.py

Uses no extractor and no LLM. It starts from the true facts of the 240 held-out cases, changes one
field by a known amount, and runs the same controller again (central setting, EVSI policy).

This test was added AFTER the main run, so it is exploratory and must be labelled that way in the paper.

Part 1  One field changed by a fixed amount (delay +-1..5 days, quote +-10/25/50 %, lead time 14 days).
Part 2  The parser's own errors, one field at a time: the parser's believed value is used for one field,
        the true values for the other two. This shows which field really causes a decision change when
        several fields are wrong in the same case.

Outputs: results/tables/table9_error_injection.csv, results/tables/table10_parser_errors_by_field.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
import controller as ctl
import extract_rules
from validates import validate_and_fallback

INJECTIONS = (
    [('delay_days', f'{d:+d} days', lambda v, d=d: max(0, v + d)) for d in (-3, -2, -1, 1, 2, 3, 5)]
    + [('quote_usd', f'{q:+d} %', lambda v, q=q: v * (100 + q) / 100) for q in (-50, -25, -10, 10, 25, 50)]
    + [('lead_days', '14 days', lambda v: 14)]
)


def compare(case, facts):
    """Decision with `facts` next to the decision with the true facts of the same case."""
    true = ctl.run_case(case, case['facts'])
    test = ctl.run_case(case, facts)
    verify_changed = true['verify'] != test['verify']
    action_changed = true['action'] != test['action']
    return {
        'group': case['group'],
        'verify_changed': verify_changed,
        'action_changed': action_changed,
        'any_changed': verify_changed or action_changed,
        'extra_cost': test['total_cost_usd'] - true['total_cost_usd'],
    }


def summarise(rows):
    df = pd.DataFrame(rows)
    out = {'cases': len(df), 'changed': int(df['any_changed'].sum()),
           'any_change': df['any_changed'].mean(), 'verify_change': df['verify_changed'].mean(),
           'action_change': df['action_changed'].mean()}
    for group in cfg.GROUPS:
        part = df[df['group'] == group]
        out[group] = part['any_changed'].mean() if len(part) else float('nan')
    out['mean_extra_cost'] = df['extra_cost'].mean()
    return out


def main():
    cases = [json.loads(line) for line in open(cfg.HELDOUT_CASES_PATH, encoding='utf-8')]
    tables = cfg.RESULTS / 'tables'
    tables.mkdir(parents=True, exist_ok=True)

    # Part 1: fixed changes of one field
    rows = []
    for field, label, change in INJECTIONS:
        results = [compare(c, {**c['facts'], field: change(c['facts'][field])}) for c in cases]
        rows.append({'field': field, 'error': label, **summarise(results)})
    table9 = pd.DataFrame(rows).round(3)
    table9.to_csv(tables / 'table9_error_injection.csv', index=False)
    print(table9.to_string(index=False))

    # Part 2: the parser's own errors, one field at a time
    rows = []
    for field in cfg.EXTRACTION_FIELDS:
        wrong_raw, wrong_believed = 0, []
        for c in cases:
            raw = extract_rules.extract(c)
            believed, _ = validate_and_fallback(raw, c['year'])
            wrong_raw += raw[field] != c['facts'][field]
            if believed[field] != c['facts'][field]:
                kind = 'other shipment' if raw[field] == believed[field] else 'fallback'
                wrong_believed.append((kind, compare(c, {**c['facts'], field: believed[field]})))
        for kind in ('fallback', 'other shipment'):
            results = [r for k, r in wrong_believed if k == kind]
            if results:
                rows.append({'field': field, 'source of wrong value': kind,
                             'raw errors in field': wrong_raw, **summarise(results)})
        if not wrong_believed:
            rows.append({'field': field, 'source of wrong value': 'fallback equals the true value',
                         'raw errors in field': wrong_raw, 'cases': 0, 'changed': 0})
    table10 = pd.DataFrame(rows).round(3)
    table10.to_csv(tables / 'table10_parser_errors_by_field.csv', index=False)
    print()
    print(table10.to_string(index=False))


if __name__ == '__main__':
    main()
