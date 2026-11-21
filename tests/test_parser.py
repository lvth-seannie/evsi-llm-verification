"""
Extractor Tests on Hand-written Messages (not produced by templates.py).

The messages cover the development wording: plain statements, negation and superseded values.
The rule-based parser is tested always; the LLM only with RUN_LLM_TESTS=1 and Ollama running.
Also tests the LLM code paths (cache, broken answers, failed calls) with fake models, without Ollama.
"""
import json
import pytest
import extract_llm
import extract_rules
from conftest import needs_llm

# (status message, quote message, expected facts)
HAND_WRITTEN = [
    ('Booking BK-11111: the vessel is expected 6 days behind its schedule.',
     'Replacement for booking BK-11111 costs USD 24,500 with a lead time of 7 days.',
     {'delay_days': 6, 'quote_usd': 24500, 'lead_days': 7}),
    ('Booking BK-22222: the delay is not 12 days, but 4 days.',
     'Booking BK-22222: the price is not USD 30,000; the final price is USD 26,200. Lead time 7 days.',
     {'delay_days': 4, 'quote_usd': 26200, 'lead_days': 7}),
    ('Booking BK-33333: the 2-day delay reported earlier is superseded. Vessel now 5 days late.',
     'Booking BK-33333: new quote USD 9,900 (replaces the earlier quote of USD 8,100). Lead time 7 days.',
     {'delay_days': 5, 'quote_usd': 9900, 'lead_days': 7}),
    ('Booking BK-44444: please disregard the 1-day delay we sent. Current delay: 6 days.',
     'Expedite option, booking BK-44444: USD 41,000, delivered 7 days after the order.',
     {'delay_days': 6, 'quote_usd': 41000, 'lead_days': 7}),
]

def as_case(status, quote, booking):
    return {'case_id': 'TEST', 'booking_id': booking, 'messages': {'status': status, 'quote': quote}}

def booking_of(text):
    return text.split(':')[0].split()[-1].rstrip(',')

@pytest.mark.parametrize('status, quote, expected', HAND_WRITTEN)
def test_parser_hand_written(status, quote, expected):
    case = as_case(status, quote, booking_of(status))
    assert extract_rules.extract(case) == expected

def test_parser_returns_none_when_nothing_matches():
    case = as_case('The ship is late.', 'Call us for a price.', 'BK-0')
    assert extract_rules.extract(case) == {'delay_days': None, 'quote_usd': None, 'lead_days': None}

@needs_llm
@pytest.mark.parametrize('status, quote, expected', HAND_WRITTEN)
def test_llm_hand_written(status, quote, expected, temp_llm_cache):
    case = as_case(status, quote, booking_of(status))
    fields, problems = extract_llm.extract(case)
    assert problems == {}
    assert fields == expected


# ---------------------------------------------------------------------------
# LLM Code Paths with Fake Models (no Ollama needed)
# ---------------------------------------------------------------------------
def fake_model_answering(answer_by_field):
    calls = []

    def fake(system_prompt, user_text, schema, options):
        calls.append(options['seed'])
        return json.dumps({field: answer_by_field[field] for field in schema['properties']})
    return fake, calls

def test_llm_cache_and_repeat(temp_llm_cache):
    case = as_case(*HAND_WRITTEN[0][:2], 'BK-11111')
    fake, calls = fake_model_answering(HAND_WRITTEN[0][2])

    fields, problems = extract_llm.extract(case, chat_fn=fake)
    assert fields == HAND_WRITTEN[0][2] and problems == {}
    assert len(calls) == 2                       # one call per role

    extract_llm.extract(case, chat_fn=fake)
    assert len(calls) == 2                       # second time: both answers from the cache

    extract_llm.extract(case, repeat=1, chat_fn=fake)
    assert len(calls) == 4 and calls[-1] == calls[0] + 1   # a repeat uses a new seed

def test_llm_broken_answer_and_failed_call(temp_llm_cache):
    case = as_case(*HAND_WRITTEN[1][:2], 'BK-22222')

    fields, problems = extract_llm.extract(case, chat_fn=lambda *args: 'The delay is four days.')
    assert problems == {'status': 'invalid_json', 'quote': 'invalid_json'}
    assert set(fields.values()) == {None}

    def server_down(*args):
        raise ConnectionError('Ollama is not running')

    other = as_case('Booking BK-55555: 3 days late.', 'USD 1,000, 7 days.', 'BK-55555')
    fields, problems = extract_llm.extract(other, chat_fn=server_down)
    assert problems == {'status': 'call_failed', 'quote': 'call_failed'}
    # failed calls are logged but not cached, so they are tried again next time
    assert not list((temp_llm_cache / 'llm').glob('*.json')) or all(
        json.loads(p.read_text())['error'] is None for p in (temp_llm_cache / 'llm').glob('*.json'))
    log = [json.loads(line) for line in open(temp_llm_cache / 'llm_calls.jsonl')]
    assert log[-1]['error'].startswith('ConnectionError')