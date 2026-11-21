"""
Rule-Based Parser (Baseline Extractor).

Reads the same two messages as the LLM and returns the same three fields:
  status message -> delay_days
  quote message  -> quote_usd, lead_days

Built on the 24 development cases only (wording families plain, negation, superseded), with a
fixed effort limit, then frozen. It does not know the held-out wording families on purpose.

Method
  1. Split the message into sentences (at '.' and ';') and clauses (at ':', '(' and ',').
  2. Find every candidate number: "N days" / "N-day" for days, "USD N" for prices.
  3. Drop a candidate if
       - the word "not" stands directly before it ("not 8 days", "not USD 17,400"), or
       - its clause marks it as an old value ("earlier", "previous", "superseded", "disregard"),
         e.g. "(replaces the earlier quote of USD 9,800)" or "the 2-day delay is superseded", or
       - its sentence reports someone else's estimate that is rejected ("does not confirm").
  4. Take the LAST remaining candidate (corrections come after the value they correct).
  5. If nothing is left, return None for that field (the shared fallback then applies).

Usage (check on the development cases):   python src/extract_rules.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg

DAYS_PATTERN = re.compile(r'(\d+)(?:-day| days?\b)')
USD_PATTERN = re.compile(r'USD\s?(\d[\d,]*)')

# words that mark a value as old or rejected, when they appear in the same clause before the number
OLD_VALUE_MARKERS = ['earlier', 'previous', 'superseded', 'disregard']
# a sentence with this phrase reports an estimate that is rejected as a whole
REJECTED_SENTENCE_MARKERS = ['does not confirm']


def split_sentences(text):
    """Split at '.' or ';' followed by a space."""
    return [s for s in re.split(r'(?<=[.;])\s+', text) if s.strip()]


def candidates(text, pattern):
    """All numbers matched by `pattern` that are not marked as negated or old.

    Returns the numbers in the order they appear in the text.
    """
    kept = []
    for sentence in split_sentences(text):
        sentence_lower = sentence.lower()
        if any(marker in sentence_lower for marker in REJECTED_SENTENCE_MARKERS):
            continue

        for match in pattern.finditer(sentence):
            before = sentence_lower[:match.start()]
            # the clause the number belongs to: text after the last ':', '(' or ',' before the number
            clause = re.split(r'[:(,]', before)[-1]
            directly_negated = before.rstrip().endswith('not') or before.rstrip().endswith('not usd')
            old_value = any(marker in clause for marker in OLD_VALUE_MARKERS)
            # "yesterday's estimate of a 2-day delay is superseded": the marker comes AFTER the number
            after = sentence_lower[match.end():match.end() + 40]
            marked_after = 'is superseded' in after or 'reported earlier' in after

            if directly_negated or old_value or marked_after:
                continue
            kept.append(int(match.group(1).replace(',', '')))
    return kept


def last_or_none(values):
    return values[-1] if values else None


def extract(case):
    """Extract the three fields from a case's two messages. Uses only `case['messages']`."""
    status = case['messages']['status']
    quote = case['messages']['quote']
    return {
        'delay_days': last_or_none(candidates(status, DAYS_PATTERN)),
        'quote_usd': last_or_none(candidates(quote, USD_PATTERN)),
        'lead_days': last_or_none(candidates(quote, DAYS_PATTERN)),
    }


# ---------------------------------------------------------------------------
# Check on the Development Cases
# ---------------------------------------------------------------------------
def main():
    import json

    cases = [json.loads(line) for line in open(cfg.DEV_CASES_PATH, encoding='utf-8')]
    wrong = 0
    for case in cases:
        got = extract(case)
        for field in cfg.EXTRACTION_FIELDS:
            if got[field] != case['facts'][field]:
                wrong += 1
                print(f"{case['case_id']} {case['family']:<11} {field}: got {got[field]}, "
                      f"expected {case['facts'][field]}")
    total = len(cases) * len(cfg.EXTRACTION_FIELDS)
    print(f'{cfg.PARSER_VERSION}: {total - wrong} of {total} development values correct')


if __name__ == '__main__':
    main()