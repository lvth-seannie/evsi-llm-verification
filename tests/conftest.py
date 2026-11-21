"""
Shared Test Setup.

Run all fast tests:                  pytest
Also run the tests that call Ollama:  RUN_LLM_TESTS=1 pytest
(the Ollama app must be running and the model pulled)
"""
import json
import os
import sys
from pathlib import Path
import pytest

# make the files in src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import config as cfg

def llm_test_status():
    """Return (run the LLM tests?, reason shown when they are skipped)."""
    if os.environ.get('RUN_LLM_TESTS') != '1':
        return False, 'set RUN_LLM_TESTS=1 to run LLM tests'
    try:
        import ollama
    except ImportError:
        return False, f'the ollama package is not installed for this Python ({sys.executable})'
    try:
        ollama.list()
    except Exception as exc:
        return False, f'Ollama server not reachable: {type(exc).__name__}: {exc}'
    return True, ''

RUN_LLM, SKIP_REASON = llm_test_status()

# use as a decorator on tests that need the real model
needs_llm = pytest.mark.skipif(not RUN_LLM, reason=SKIP_REASON)

def load_cases(path):
    return [json.loads(line) for line in open(path, encoding='utf-8')]

@pytest.fixture(scope='session')
def dev_cases():
    return load_cases(cfg.DEV_CASES_PATH)

@pytest.fixture(scope='session')
def heldout_cases():
    return load_cases(cfg.HELDOUT_CASES_PATH)

@pytest.fixture
def setting():
    """A fresh copy of the central setting, so a test can change it without affecting others."""
    return dict(cfg.CENTRAL_SETTING)

@pytest.fixture
def temp_llm_cache(monkeypatch, tmp_path):
    """Send LLM cache and call log to a temporary folder, so tests never touch results/cache."""
    monkeypatch.setattr(cfg, 'LLM_CACHE', tmp_path / 'llm')
    monkeypatch.setattr(cfg, 'LLM_CALL_LOG', tmp_path / 'llm_calls.jsonl')
    return tmp_path