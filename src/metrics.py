"""
Metrics for the Held-out Results.

Inputs: The 2 tables written by run_experiment.py
  extractions.csv  one row per case x condition x repeat: raw, believed and true value of every field
  decisions.csv    one row per case x condition x repeat x setting x policy: the controller's result

The 3 measurements of the RQ
  1. Decision Changes:  How often the verify decision or the final action differs from the clean-facts
                        decision of the same case, and the share of cases with an extraction error in
                        which the decision changes (decision-critical errors).
  2. Error Types:       Which kinds of extraction errors occur and which of them change decisions.
  3. Cost and Regret:   Per condition, with paired differences (LLM - clean, rules - clean, LLM - rules)
                        and stratified paired bootstrap intervals.

The held-out set has equal groups (verify_pays / state_matters / obvious). Results can be reweighted to the
natural group shares of the held-out pool (selection_summary.json), i.e. to what a random draw would give.
"""
import json
import numpy as np
import pandas as pd
import config as cfg

FIELDS = cfg.EXTRACTION_FIELDS
CONDITIONS = ['clean', 'llm', 'rules']
COMPARISONS = [('llm', 'clean'), ('rules', 'clean'), ('llm', 'rules')]

# ---------------------------------------------------------------------------
# Error Types
# ---------------------------------------------------------------------------
def classify_error(raw, truth, traps_for_field):
    """Type of one extracted value, compared with the truth and the case's trap values.

    'correct'         the extractor returned the true value
    'missing'         no value
    <trap kind>       the extractor took a trap: 'superseded', 'negated', 'other_shipment',
                      'in_hours' (168 instead of 7 days), 'in_thousands' (11.8 instead of 11,800)
    'wrong_number'    any other value
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return 'missing'
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw == truth:
        return 'correct'
    for kind, trap_value in (traps_for_field or {}).items():
        if raw == trap_value:
            return kind
    return 'wrong_number'


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_run(run_dir):
    """Read one run folder. Returns (extractions, decisions, run_info)."""
    extractions = pd.read_csv(run_dir / 'extractions.csv')
    decisions = pd.read_csv(run_dir / 'decisions.csv')
    run_info = json.loads((run_dir / 'run_info.json').read_text())
    return extractions, decisions, run_info

def group_weights(cases_per_group):
    """Weight per group that turns the equal-group sample into the natural group shares."""
    summary = json.loads(cfg.SELECTION_SUMMARY_PATH.read_text())
    natural = summary['natural_group_shares_heldout_pool']
    total = sum(cases_per_group.values())
    return {g: natural[g] / (cases_per_group[g] / total) for g in cases_per_group}


# ---------------------------------------------------------------------------
# 0. Extraction Accuracy
# ---------------------------------------------------------------------------
def extraction_summary(extractions, by=None):
    """Accuracy (raw value correct) and fallback rate per condition and field.

    `by` adds a grouping column, e.g. 'family_seen_in_dev' or 'family'.
    """
    rows = []
    keys = ['condition'] + ([by] if by else [])
    
    for key, part in extractions[extractions['condition'] != 'clean'].groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        for field in FIELDS:
            rows.append({**dict(zip(keys, key)), 'field': field, 'n': len(part),
                         'accuracy': (part[f'error_{field}'] == 'correct').mean(),
                         'fallback_rate': (part[f'status_{field}'] != 'ok').mean()})
            
        rows.append({**dict(zip(keys, key)), 'field': 'all three', 'n': len(part),
                     'accuracy': (part[[f'error_{f}' for f in FIELDS]] == 'correct').all(axis=1).mean(),
                     'fallback_rate': (part[[f'status_{f}' for f in FIELDS]] != 'ok').any(axis=1).mean()})
    return pd.DataFrame(rows)

def error_type_counts(extractions):
    """How often each error type occurs, per condition and field."""
    rows = []
    for condition, part in extractions[extractions['condition'] != 'clean'].groupby('condition'):
        for field in FIELDS:
            counts = part[f'error_{field}'].value_counts()
            for error_type, n in counts.items():
                rows.append({'condition': condition, 'field': field, 'error_type': error_type, 'n': n})   
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Decision Changes
# ---------------------------------------------------------------------------
def paired_with_clean(decisions, extractions, setting='central', policy='evsi', repeat=0):
    """One row per case and extracted condition, next to the clean-facts decision of the same case."""
    sel = decisions[(decisions['setting'] == setting) & (decisions['policy'] == policy)]
    clean = sel[sel['condition'] == 'clean'].set_index('case_id')
    rows = []
    for condition in ['llm', 'rules']:
        part = sel[(sel['condition'] == condition) & (sel['repeat'] == repeat)].set_index('case_id')
        if part.empty:
            continue
        ext = extractions[(extractions['condition'] == condition) & (extractions['repeat'] == repeat)]
        ext = ext.set_index('case_id')
        merged = part.join(clean[['verify', 'action', 'total_cost_usd', 'regret_usd']], rsuffix='_clean')
        merged['condition'] = condition
        merged['verify_flip'] = merged['verify'] != merged['verify_clean']
        merged['action_flip'] = merged['action'] != merged['action_clean']
        merged['any_flip'] = merged['verify_flip'] | merged['action_flip']
        merged['extraction_error'] = (ext[[f'error_{f}' for f in FIELDS]] != 'correct').any(axis=1)
        merged['error_reaches_controller'] = pd.concat(
            [ext[f'believed_{f}'] != ext[f'true_{f}'] for f in FIELDS], axis=1).any(axis=1)
        
        for f in FIELDS:
            merged[f'error_{f}'] = ext[f'error_{f}']
        rows.append(merged.reset_index())
    return pd.concat(rows, ignore_index=True)

def flip_summary(pairs, weights=None):
    """Measurement 1: flip rates and the share of decision-critical errors, per condition."""
    rows = []
    for condition, part in pairs.groupby('condition'):
        w = part['group'].map(weights) if weights else pd.Series(1.0, index=part.index)
        errors = part[part['extraction_error']]
        we = w[errors.index]
        rows.append({
            'condition': condition,
            'cases': len(part),
            'verify flip rate': np.average(part['verify_flip'], weights=w),
            'action flip rate': np.average(part['action_flip'], weights=w),
            'any flip rate': np.average(part['any_flip'], weights=w),
            'cases with extraction error': len(errors),
            'decision-critical share': np.average(errors['any_flip'], weights=we) if len(errors) else np.nan,
        })
    return pd.DataFrame(rows).set_index('condition')

def error_type_flips(pairs):
    """Measurement 2: for each error type, how often the case's decision changed.

    A case with errors in two fields counts under both error types.
    """
    rows = []
    for condition, part in pairs.groupby('condition'):
        for field in FIELDS:
            for error_type, sub in part.groupby(f'error_{field}'):
                if error_type == 'correct':
                    continue
                rows.append({'condition': condition, 'field': field, 'error_type': error_type,
                             'cases': len(sub), 'flip rate': sub['any_flip'].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Cost and Regret
# ---------------------------------------------------------------------------
def stratified_bootstrap_mean(values, groups, weights=None, n_boot=10_000, seed=cfg.RANDOM_SEED):
    """Mean and 95% interval, resampling cases within each group (the design is stratified by group)."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    w = np.ones_like(values) if weights is None else np.array([weights[g] for g in groups])
    rng = np.random.default_rng(seed)
    index_by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]

    estimate = np.average(values, weights=w)
    draws = np.empty(n_boot)
    
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in index_by_group])
        draws[b] = np.average(values[idx], weights=w[idx])
    low, high = np.percentile(draws, [2.5, 97.5])
    return estimate, low, high

def cost_table(decisions, setting='central', policy='evsi', repeat=0, weights=None):
    """Mean total cost and regret per condition (usd)."""
    sel = decisions[(decisions['setting'] == setting) & (decisions['policy'] == policy)
                    & ((decisions['condition'] == 'clean') | (decisions['repeat'] == repeat))]
    rows = []
    
    for condition, part in sel.groupby('condition'):
        w = part['group'].map(weights) if weights else None
        rows.append({'condition': condition,
                     'mean total cost': np.average(part['total_cost_usd'], weights=w),
                     'mean regret': np.average(part['regret_usd'], weights=w),
                     'verify share': np.average(part['verify'], weights=w)})
    return pd.DataFrame(rows).set_index('condition')

def paired_differences(decisions, setting='central', policy='evsi', repeat=0, weights=None,
                       metric='total_cost_usd', n_boot=10_000):
    """Paired differences between conditions on the same cases, with stratified bootstrap intervals."""
    sel = decisions[(decisions['setting'] == setting) & (decisions['policy'] == policy)
                    & ((decisions['condition'] == 'clean') | (decisions['repeat'] == repeat))]
    wide = sel.pivot(index='case_id', columns='condition', values=metric)
    groups = sel.drop_duplicates('case_id').set_index('case_id').loc[wide.index, 'group']
    rows = []
    
    for a, b in COMPARISONS:
        if a not in wide or b not in wide:
            continue
        diff = wide[a] - wide[b]
        estimate, low, high = stratified_bootstrap_mean(diff, groups, weights, n_boot)
        rows.append({'comparison': f'{a} - {b}', 'setting': setting, 'metric': metric,
                     'mean difference': estimate, 'ci low': low, 'ci high': high})
    return pd.DataFrame(rows)

def differences_by_setting(decisions, policy='evsi', repeat=0, weights=None,
                           metric='total_cost_usd', n_boot=2_000):
    """Paired differences for the central setting and every sensitivity setting."""
    tables = [paired_differences(decisions, s, policy, repeat, weights, metric, n_boot)
              for s in decisions['setting'].unique()]
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------------------
# Stability of the LLM over Repeats
# ---------------------------------------------------------------------------
def llm_stability(extractions):
    """Share of cases where every LLM repeat returned the same raw values."""
    llm = extractions[extractions['condition'] == 'llm']
    if llm['repeat'].nunique() < 2:
        return None
    raw_cols = [f'raw_{f}' for f in FIELDS]
    same = llm.groupby('case_id')[raw_cols].nunique(dropna=False).max(axis=1) == 1
    return {'repeats': int(llm['repeat'].nunique()), 'cases': int(len(same)),
            'identical across repeats': float(same.mean())}