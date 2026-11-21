"""
Experiment Runner.

Runs every held-out case in the three input conditions and saves everything the analysis needs.

  clean  the true facts go straight to the controller
  rules  rule-based parser -> validation and fallback -> controller
  llm    LLM extractor     -> validation and fallback -> controller   (repeated with seeds 2026, 2027, ...)

For each case, the facts are extracted once per condition (and per LLM repeat). The controller then
decides with those facts
  - under the central setting and every one-at-a-time sensitivity setting (config.SENSITIVITY_VALUES), and
  - with the three policies: 'evsi' (the controller we study), 'never' and 'always' (references).

Run from the project root:
  python src/run_experiment.py                  held-out cases, 3 LLM repeats (the main run)
  python src/run_experiment.py --split dev      development cases (for checking only)
  python src/run_experiment.py --no-llm         only clean and rules (no Ollama needed)

Outputs: results/runs/<date>_<time>_<split>/
  extractions.csv   one row per case x condition x repeat
  decisions.csv     one row per case x condition x repeat x setting x policy
  run_info.json     settings, versions, git commit, model id, counts and problems
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# make the other files in src/ importable when this file is run as "python src/run_experiment.py"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
import controller as ctl
import extract_llm
import extract_rules
from metrics import classify_error
from validates import validate_and_fallback

# the model id shown by "ollama list" at the freeze (README, Frozen Setup)
EXPECTED_MODEL_ID = '7f3251fa6878'


# ---------------------------------------------------------------------------
# 1. Command-line Options
# ---------------------------------------------------------------------------
def read_options():
    """Read the options typed after 'python src/run_experiment.py'."""
    parser = argparse.ArgumentParser(description='Run the experiment.')
    parser.add_argument('--split', choices=['heldout', 'dev'], default='heldout',
                        help='which cases to run (default: heldout)')
    parser.add_argument('--repeats', type=int, default=3,
                        help='number of LLM runs per case (default: 3)')
    parser.add_argument('--no-llm', action='store_true',
                        help='run only the clean and rules conditions')
    return parser.parse_args()

# ---------------------------------------------------------------------------
# 2. Settings to Run
# ---------------------------------------------------------------------------
def all_settings():
    """The central setting plus one setting per sensitivity value.

    Returns a list of (name, setting), e.g. ('central', {...}), ('c=4000', {...}), ...
    In each sensitivity setting only one parameter differs from the central setting.
    """
    settings = [('central', dict(cfg.CENTRAL_SETTING))]
    for parameter, values in cfg.SENSITIVITY_VALUES.items():
        for value in values:
            setting = dict(cfg.CENTRAL_SETTING)   # a copy, so the central setting stays unchanged
            setting[parameter] = value
            settings.append((f'{parameter}={value}', setting))
    return settings

# ---------------------------------------------------------------------------
# 3. Checks before the Run: Code Version and Model Version
# ---------------------------------------------------------------------------
def git_state():
    """The current git commit, and whether the frozen files have uncommitted changes."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, cwd=cfg.PROJECT_ROOT).stdout.strip()
        changes = subprocess.run(['git', 'status', '--porcelain', 'src', 'prompts', 'data/cases'],
                                 capture_output=True, text=True, cwd=cfg.PROJECT_ROOT).stdout.strip()
        return {'commit': commit, 'uncommitted_changes_in_frozen_files': changes != ''}
    except Exception as exc:
        return {'commit': None, 'error': str(exc)}

def model_id():
    """The model's digest as Ollama reports it, or None if Ollama is not available."""
    try:
        import ollama
        for model in ollama.list().models:
            if model.model == cfg.LLM_MODEL_TAG:
                return model.digest
    except Exception:
        return None
    return None

def warn_about_problems(git, digest, use_llm):
    if git.get('uncommitted_changes_in_frozen_files'):
        print('WARNING: src/, prompts/ or data/cases/ has uncommitted changes; '
              'results may not match freeze-v1.')
    if use_llm and (digest is None or not digest.startswith(EXPECTED_MODEL_ID)):
        print(f'WARNING: model id is {digest}, expected {EXPECTED_MODEL_ID}...; check "ollama list".')


# ---------------------------------------------------------------------------
# 4. Extraction: The Facts of One Case in Every Condition
# ---------------------------------------------------------------------------
def extract_all_conditions(case, use_llm, repeats):
    """Return a list of extraction runs for one case.

    Each run is (condition, repeat, raw values, LLM problems).
    'raw values' is what the extractor returned, before validation; None for the clean condition.
    """
    runs = []
    runs.append(('clean', 0, None, None))
    runs.append(('rules', 0, extract_rules.extract(case), None))
    if use_llm:
        for repeat in range(repeats):
            fields, problems = extract_llm.extract(case, repeat=repeat)
            runs.append(('llm', repeat, fields, problems))
    return runs

def believed_facts(case, condition, raw):
    """The facts the controller will use, and the validation status of each field."""
    if condition == 'clean':
        facts = dict(case['facts'])
        status = {}
        for field in cfg.EXTRACTION_FIELDS:
            status[field] = 'ok'
        return facts, status
    return validate_and_fallback(raw, case['year'])

def extraction_row(case, condition, repeat, raw, facts, status, problems):
    """One row of extractions.csv: raw, believed and true value of every field, and its error type."""
    row = {
        'case_id': case['case_id'],
        'condition': condition,
        'repeat': repeat,
        'group': case['group'],
        'family': case['family'],
        'family_seen_in_dev': case['family_seen_in_dev'],
        'year': case['year'],
        'llm_problems': json.dumps(problems or {}),
    }
    for field in cfg.EXTRACTION_FIELDS:
        true_value = case['facts'][field]
        if condition == 'clean':
            raw_value = true_value
        else:
            raw_value = raw.get(field)

        row[f'raw_{field}'] = raw_value
        row[f'believed_{field}'] = facts[field]
        row[f'true_{field}'] = true_value
        row[f'status_{field}'] = status[field]
        row[f'error_{field}'] = classify_error(raw_value, true_value, case['traps'].get(field))
    return row

# ---------------------------------------------------------------------------
# 5. Decisions: The Controller (with these facts, in every setting and policy)
# ---------------------------------------------------------------------------
def decision_rows(case, condition, repeat, facts, settings):
    """All rows of decisions.csv for one case, condition and repeat."""
    rows = []
    for setting_name, setting in settings:
        for policy in ctl.POLICIES:
            result = ctl.run_case(case, facts, policy, setting)
            row = {
                'case_id': case['case_id'],
                'condition': condition,
                'repeat': repeat,
                'setting': setting_name,
                'group': case['group'],
                'family': case['family'],
                'family_seen_in_dev': case['family_seen_in_dev'],
                'true_state': case['true_state'],
            }
            row.update(result)    # add the controller's result: policy, verify, action, costs, regret
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main():
    options = read_options()
    use_llm = not options.no_llm

    # which cases
    if options.split == 'heldout':
        cases_path = cfg.HELDOUT_CASES_PATH
    else:
        cases_path = cfg.DEV_CASES_PATH
    cases = [json.loads(line) for line in open(cases_path, encoding='utf-8')]

    # a new folder for this run (never overwrites an earlier run)
    run_id = f'{datetime.now():%Y-%m-%d_%H%M}_{options.split}'
    out_dir = cfg.RESULTS / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    # checks before starting
    git = git_state()
    digest = model_id() if use_llm else None
    warn_about_problems(git, digest, use_llm)

    settings = all_settings()
    all_extraction_rows = []
    all_decision_rows = []
    llm_problem_count = 0

    for number, case in enumerate(cases, start=1):
        for condition, repeat, raw, problems in extract_all_conditions(case, use_llm, options.repeats):
            if problems:
                llm_problem_count += 1

            facts, status = believed_facts(case, condition, raw)
            all_extraction_rows.append(extraction_row(case, condition, repeat, raw, facts, status, problems))
            all_decision_rows.extend(decision_rows(case, condition, repeat, facts, settings))

        if number % 20 == 0 or number == len(cases):
            print(f'{number}/{len(cases)} cases done')

    # save the two result tables
    pd.DataFrame(all_extraction_rows).to_csv(out_dir / 'extractions.csv', index=False)
    pd.DataFrame(all_decision_rows).to_csv(out_dir / 'decisions.csv', index=False)

    # save how this run was made
    conditions = ['clean', 'rules']
    if use_llm:
        conditions.append('llm')
    run_info = {
        'run_id': run_id,
        'split': options.split,
        'cases': len(cases),
        'conditions': conditions,
        'llm_repeats': options.repeats if use_llm else 0,
        'llm_cases_with_problems': llm_problem_count,
        'settings': dict(settings),
        'policies': ctl.POLICIES,
        'model_tag': cfg.LLM_MODEL_TAG if use_llm else None,
        'model_digest': digest,
        'llm_options': cfg.LLM_OPTIONS,
        'llm_thinking': cfg.LLM_THINKING,
        'prompts': [cfg.PROMPT_STATUS, cfg.PROMPT_QUOTE],
        'parser_version': cfg.PARSER_VERSION,
        'git': git,
        'finished': datetime.now().isoformat(timespec='seconds'),
    }
    (out_dir / 'run_info.json').write_text(json.dumps(run_info, indent=2))

    print(f'saved to {out_dir.relative_to(cfg.PROJECT_ROOT)}')
    if llm_problem_count:
        print(f'note: {llm_problem_count} LLM extractions had call or JSON problems '
              f'(see the llm_problems column)')


if __name__ == '__main__':
    main()