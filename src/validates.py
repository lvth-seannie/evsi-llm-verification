"""
Validation and Fallback for Extracted Facts.

Both Extractors (LLM and rule-based parser) pass their output through this one function before the
controller sees it, so a failed extraction is handled in exactly the same way in both conditions.

Rule, per Field (delay_days, quote_usd, lead_days):
  - The value must be a number (int or float, not text, not True/False), finite,
    and inside its valid range from config.FIELD_RANGES;
  - Otherwise the field is replaced by its planning value (config.FALLBACK_*) and the reason is logged.

A replaced field counts as an extraction error in the analysis, and the fallback rate is reported,
so the fallback cannot make an extractor look better than it is.
"""
import math
import config as cfg

def fallback_value(field: str, year: int) -> float:
    """Planning value a company would use when the message cannot be read."""
    if field == 'delay_days':
        return cfg.FALLBACK_DELAY_DAYS
    if field == 'quote_usd':
        return cfg.FALLBACK_QUOTE_USD[year]
    if field == 'lead_days':
        return cfg.FALLBACK_LEAD_DAYS
    raise KeyError(field)

def check_field(field: str, value) -> str:
    """'ok', or the reason why the value cannot be used."""
    if value is None:
        return 'missing'
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 'not_a_number'
    if not math.isfinite(value):
        return 'not_a_number'
    low, high = cfg.FIELD_RANGES[field]
    if not low <= value <= high:
        return 'out_of_range'
    return 'ok'

def validate_and_fallback(extracted, year: int) -> tuple[dict, dict]:
    """Return (facts for the controller, status per field).

    `extracted` is the extractor's output: a dict such as {'delay_days': 6, 'quote_usd': 31200, 'lead_days': 7},
    or None if the extractor produced no usable output (e.g. invalid JSON).
    """
    if not isinstance(extracted, dict):
        extracted = {}
        no_output = True
    else:
        no_output = False

    facts, status = {}, {}
    for field in cfg.EXTRACTION_FIELDS:
        reason = 'no_output' if no_output else check_field(field, extracted.get(field))
        if reason == 'ok':
            facts[field] = extracted[field]
        else:
            facts[field] = fallback_value(field, year)
        status[field] = reason
    return facts, status