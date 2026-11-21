"""
Project-Wide Settings.

Every assumed number lives in this file, so that the notebooks, the case generator,
the controller and the tests all use the same values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (config.py sits in src/)
# ---------------------------------------------------------------------------

# project folders
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
DATA_RAW       = PROJECT_ROOT / 'data' / 'raw'
DATA_PROCESSED = PROJECT_ROOT / 'data' / 'processed'
DATA_CASES     = PROJECT_ROOT / 'data' / 'cases'
PROMPTS        = PROJECT_ROOT / 'prompts'
RESULTS        = PROJECT_ROOT / 'results'

# files
BASELINE_PATH          = DATA_PROCESSED / 'evsi_baseline_dt.csv'
DEV_CASES_PATH         = DATA_CASES / 'dev_cases.jsonl'
HELDOUT_CASES_PATH     = DATA_CASES / 'heldout_cases.jsonl'
SELECTION_LOG_PATH     = DATA_CASES / 'selection_log.csv'
SELECTION_SUMMARY_PATH = DATA_CASES / 'selection_summary.json'

# LLM cache and call log
LLM_CACHE    = RESULTS / 'cache' / 'llm'                # one file per LLM call (input, settings, answer)
LLM_CALL_LOG = RESULTS / 'cache' / 'llm_calls.jsonl'    # one line per call that reached the model

# ---------------------------------------------------------------------------
# Central Parameter Setting (justified in notebooks/02_feasibility.ipynb)
# ---------------------------------------------------------------------------
CENTRAL_SETTING = {
    'buf': 25,           # days of stock at day 0
    'long_extra': 10,    # extra days in the long delay state (UNCTAD 2024: ~31 vs ~41 days)
    'p': 0.30,           # prior probability of the long delay state
    'c': 6000,           # downtime cost, usd per day without stock
    't_e': 7,            # replacement lead time, days
    'tau': 1,            # time until the verification report arrives, days
    'f': 500,            # verification fee, usd
    'r': 0.85,           # report reliability (sensitivity = specificity)
}

# one-at-a-time sensitivity values (all other parameters stay at the central value)
SENSITIVITY_VALUES = {
    'c': [4000, 8000],
    'f': [2000],
    'r': [0.70, 0.95],
    'p': [0.45],
}

# ---------------------------------------------------------------------------
# Case Selection
# ---------------------------------------------------------------------------
RANDOM_SEED = 2026

GROUPS = ['verify_pays', 'state_matters', 'obvious']
N_DEV_PER_GROUP     = 8     # 3 groups x 8  = 24 development cases
N_HELDOUT_PER_GROUP = 80    # 3 groups x 80 = 240 held-out cases
N_DEV_BLOCKS_PER_YEAR = 2   # development cases come from 2 date blocks (months) per year

QUOTE_ROUNDING_USD = 100    # replacement quotes are stated to the nearest 100 usd

# ---------------------------------------------------------------------------
# Wording Families
# ---------------------------------------------------------------------------
SEEN_FAMILIES   = ['plain', 'negation', 'superseded']                    # development and held-out
UNSEEN_FAMILIES = ['relative_words', 'dates_and_units', 'distractor']    # held-out only

# ---------------------------------------------------------------------------
# Extraction Fields, Valid Ranges & Fallback Values
# ---------------------------------------------------------------------------
# the three facts an extractor must read from the two messages of a case
EXTRACTION_FIELDS = ['delay_days', 'quote_usd', 'lead_days']

# a value outside its range is treated as invalid
FIELD_RANGES = {
    'delay_days': (0, 60),          # days
    'quote_usd':  (100, 500_000),   # usd
    'lead_days':  (1, 60),          # days
}

# planning values a company would use when a message cannot be read
FALLBACK_DELAY_DAYS = 5                             # mean delay of late arrivals 2023-24 (5.15 days), rounded
FALLBACK_QUOTE_USD  = {2023: 11_100, 2024: 36_800}  # median replacement cost of that year, rounded to 100
FALLBACK_LEAD_DAYS  = 7                             # standard replacement lead time

# ---------------------------------------------------------------------------
# Rule-Based Parser
# ---------------------------------------------------------------------------
PARSER_VERSION = 'rules_v1'     # built on the 24 development cases only, then frozen

# ---------------------------------------------------------------------------
# LLM Extractor
# ---------------------------------------------------------------------------
LLM_MODEL_TAG = 'qwen3.5:4b'   # check the exact tag on ollama.com and write it down before the freeze
LLM_THINKING  = False
LLM_OPTIONS   = {'temperature': 0, 'seed': RANDOM_SEED, 'num_ctx': 4096}

# prompt files in prompts/ (frozen after tuning on the development cases; never edit, make v2 instead)
PROMPT_STATUS = 'extract_status_v1.txt'     # status message -> delay_days
PROMPT_QUOTE  = 'extract_quote_v1.txt'      # quote message  -> quote_usd, lead_days