"""
Pipeline Smoke Test, Validation and Fallback, and Reproducibility.

Smoke Test: 5 development cases go through all three input conditions
  clean facts | rule-based parser -> validation | LLM -> validation  ->  controller
  
The LLM condition runs only with RUN_LLM_TESTS=1 and Ollama running.
"""

import json
import pytest
import cases
import config as cfg
import controller as ctl
import extract_llm
import extract_rules
from conftest import load_cases, needs_llm
from validates import validate_and_fallback

RESULT_KEYS = {'policy', 'evsi_usd', 'verify', 'report', 'belief_long', 'action', 'action_cost_usd',
               'fee_usd', 'total_cost_usd', 'hindsight_cost_usd', 'regret_usd'}

def run_condition(case, condition, setting):
    """One case in one input condition, as the experiment will run it."""
    if condition == 'clean':
        believed = case['facts']
    elif condition == 'rules':
        believed, _ = validate_and_fallback(extract_rules.extract(case), case['year'])
    elif condition == 'llm':
        fields, _ = extract_llm.extract(case)
        believed, _ = validate_and_fallback(fields, case['year'])
    return ctl.run_case(case, believed, 'evsi', setting)

@pytest.mark.parametrize('condition', ['clean', 'rules'])
def test_smoke_without_llm(condition, dev_cases, setting):
    for case in dev_cases[:5]:
        result = run_condition(case, condition, setting)
        assert set(result) == RESULT_KEYS
        assert result['total_cost_usd'] >= 0

@needs_llm
def test_smoke_with_llm(dev_cases, setting):
    for case in dev_cases[:5]:
        result = run_condition(case, 'llm', setting)
        assert set(result) == RESULT_KEYS


# ---------------------------------------------------------------------------
# Validation and Fallback
# ---------------------------------------------------------------------------
def test_valid_values_pass_unchanged():
    facts, status = validate_and_fallback({'delay_days': 6, 'quote_usd': 31200, 'lead_days': 7}, 2024)
    assert facts == {'delay_days': 6, 'quote_usd': 31200, 'lead_days': 7}
    assert set(status.values()) == {'ok'}

def test_invalid_values_fall_back():
    facts, status = validate_and_fallback({'delay_days': '6', 'quote_usd': None, 'lead_days': 168}, 2024)
    assert facts == {'delay_days': cfg.FALLBACK_DELAY_DAYS,
                     'quote_usd': cfg.FALLBACK_QUOTE_USD[2024],
                     'lead_days': cfg.FALLBACK_LEAD_DAYS}
    assert status == {'delay_days': 'not_a_number', 'quote_usd': 'missing', 'lead_days': 'out_of_range'}

def test_no_output_falls_back_completely():
    facts, status = validate_and_fallback(None, 2023)
    assert set(status.values()) == {'no_output'}
    assert facts['quote_usd'] == cfg.FALLBACK_QUOTE_USD[2023]

def test_true_and_false_are_not_numbers():
    _, status = validate_and_fallback({'delay_days': True, 'quote_usd': 1000, 'lead_days': 7}, 2023)
    assert status['delay_days'] == 'not_a_number'


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def test_case_files_match_the_code():
    """The case files on disk are exactly what cases.py produces from the data and config."""
    dev, heldout, _, _ = cases.generate()
    assert dev == load_cases(cfg.DEV_CASES_PATH)
    assert heldout == load_cases(cfg.HELDOUT_CASES_PATH)

def test_controller_is_deterministic(heldout_cases, setting):
    first = [ctl.run_case(c, c['facts'], 'evsi', setting) for c in heldout_cases]
    second = [ctl.run_case(c, c['facts'], 'evsi', setting) for c in heldout_cases]
    assert first == second

@needs_llm
def test_llm_is_stable_over_repeats(dev_cases):
    """Three runs with seeds 2026, 2027, 2028 give the same fields on every development case."""
    unstable = []
    for case in dev_cases:
        runs = [extract_llm.extract(case, repeat=k)[0] for k in range(3)]
        if not (runs[0] == runs[1] == runs[2]):
            unstable.append((case['case_id'], runs))
    assert unstable == [], json.dumps(unstable, indent=1)


# ---------------------------------------------------------------------------
# Error Types Used in the Analysis
# ---------------------------------------------------------------------------
from metrics import classify_error

def test_error_types():
    traps = {'superseded': 3, 'in_hours': 168}
    assert classify_error(5, 5, traps) == 'correct'
    assert classify_error(5.0, 5, traps) == 'correct'
    assert classify_error(None, 5, traps) == 'missing'
    assert classify_error(float('nan'), 5, traps) == 'missing'
    assert classify_error(3, 5, traps) == 'superseded'
    assert classify_error(168, 7, traps) == 'in_hours'
    assert classify_error(9, 5, traps) == 'wrong_number'