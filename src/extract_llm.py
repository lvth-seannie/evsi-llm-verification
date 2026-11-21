"""
LLM Extractor (Ollama).

Two bounded roles, one model call each:
  status role: status message -> delay_days
  quote role:  quote message  -> quote_usd, lead_days

The model only sees the role's prompt, our booking id and one message. Its answer is forced into a
JSON schema by Ollama (`format=`), with thinking off, temperature 0 and a fixed seed (config.py).

Every successful call is cached in results/cache/llm/ (one JSON file per call, with the full input,
the settings and the raw answer). Rerunning the same call reads the cache instead of calling the model,
so reruns are free and exactly reproducible. Every call that reaches the model is also logged in
results/cache/llm_calls.jsonl (time, duration, error if any).

Usage (tuning the prompts on the development cases):   python src/extract_llm.py
Requires a running Ollama with the model pulled:       ollama pull qwen3.5:4b
"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg

STATUS_SCHEMA = {
    'type': 'object',
    'properties': {'delay_days': {'type': ['number', 'null']}},
    'required': ['delay_days'],
}
QUOTE_SCHEMA = {
    'type': 'object',
    'properties': {'quote_usd': {'type': ['number', 'null']},
                   'lead_days': {'type': ['number', 'null']}},
    'required': ['quote_usd', 'lead_days'],
}

ROLES = {
    # role: (prompt file, which message, schema, fields it returns)
    'status': (cfg.PROMPT_STATUS, 'status', STATUS_SCHEMA, ['delay_days']),
    'quote': (cfg.PROMPT_QUOTE, 'quote', QUOTE_SCHEMA, ['quote_usd', 'lead_days']),
}

# ---------------------------------------------------------------------------
# The Model Call
# ---------------------------------------------------------------------------
def call_ollama(system_prompt, user_text, schema, options):
    """Send one request to the local Ollama server and return the answer text."""
    import ollama   # imported here, so the rest of the project works without the package

    response = ollama.chat(
        model=cfg.LLM_MODEL_TAG,
        messages=[{'role': 'system', 'content': system_prompt},
                  {'role': 'user', 'content': user_text}],
        format=schema,
        options=options,
        think=cfg.LLM_THINKING,
    )
    return response.message.content

def user_text_for(case, message_kind):
    """What the model sees besides the prompt: our booking id and one message. Nothing else."""
    return f"Your booking: {case['booking_id']}\nMessage:\n{case['messages'][message_kind]}"

# ---------------------------------------------------------------------------
# Cache and Log
# ---------------------------------------------------------------------------
def cache_key(request):
    """Short fingerprint of everything that can change the answer."""
    text = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:24]

def append_log(entry):
    cfg.LLM_CALL_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.LLM_CALL_LOG, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + '\n')

def cached_call(role, case, repeat=0, chat_fn=call_ollama):
    """Run one role on one case, using the cache when possible.

    `repeat` (0, 1, 2, ...) changes the seed, for the stability check over repeated runs.
    Returns the call record (a dict with 'raw' answer text, or 'error').
    """
    prompt_file, message_kind, schema, _ = ROLES[role]
    system_prompt = (cfg.PROMPTS / prompt_file).read_text(encoding='utf-8')
    options = {**cfg.LLM_OPTIONS, 'seed': cfg.LLM_OPTIONS['seed'] + repeat}

    request = {
        'model': cfg.LLM_MODEL_TAG,
        'think': cfg.LLM_THINKING,
        'options': options,
        'prompt_file': prompt_file,
        'prompt': system_prompt,
        'schema': schema,
        'input': user_text_for(case, message_kind),
    }
    key = cache_key(request)
    cache_path = cfg.LLM_CACHE / f'{key}.json'

    if cache_path.exists():
        record = json.loads(cache_path.read_text(encoding='utf-8'))
        record['from_cache'] = True
        return record

    started = time.time()
    raw, error = None, None
    try:
        raw = chat_fn(system_prompt, request['input'], schema, options)
    except Exception as exc:          # server not running, model missing, timeout, ...
        error = f'{type(exc).__name__}: {exc}'

    record = {
        'key': key,
        'case_id': case['case_id'],
        'role': role,
        'repeat': repeat,
        **request,
        'raw': raw,
        'error': error,
        'seconds': round(time.time() - started, 3),
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    append_log({k: record[k] for k in ['timestamp', 'key', 'case_id', 'role', 'repeat',
                                       'model', 'prompt_file', 'seconds', 'error']})

    # only successful answers are cached; a failed call is tried again next time
    if error is None:
        cfg.LLM_CACHE.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf-8')
    record['from_cache'] = False
    return record

# ---------------------------------------------------------------------------
# Turning Answers into Fields
# ---------------------------------------------------------------------------
def parse_answer(raw, fields):
    """Read the model's JSON answer. Returns {field: value} or None if the answer is not usable JSON."""
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return {field: data.get(field) for field in fields}

def extract(case, repeat=0, chat_fn=call_ollama):
    """Extract the three fields of a case with two model calls.

    Returns (fields, problems):
      fields   {'delay_days': ..., 'quote_usd': ..., 'lead_days': ...}; None where a call failed
      problems {role: 'call_failed' | 'invalid_json'} for roles that did not give a usable answer
    The values are not checked here; that is done by validates.validate_and_fallback for both extractors.
    """
    fields, problems = {}, {}
    for role, (_, _, _, role_fields) in ROLES.items():
        record = cached_call(role, case, repeat, chat_fn)
        if record['error'] is not None:
            problems[role] = 'call_failed'
            answer = None
        else:
            answer = parse_answer(record['raw'], role_fields)
            if answer is None:
                problems[role] = 'invalid_json'
        for field in role_fields:
            fields[field] = answer[field] if answer else None
    return fields, problems

# ---------------------------------------------------------------------------
# Prompt Tuning on the Development Cases
# ---------------------------------------------------------------------------
def main():
    cases = [json.loads(line) for line in open(cfg.DEV_CASES_PATH, encoding='utf-8')]
    wrong = 0
    for case in cases:
        got, problems = extract(case)
        if problems:
            print(f"{case['case_id']}: {problems}")
        for field in cfg.EXTRACTION_FIELDS:
            if got[field] != case['facts'][field]:
                wrong += 1
                print(f"{case['case_id']} {case['family']:<11} {field}: got {got[field]}, "
                      f"expected {case['facts'][field]}")
    total = len(cases) * len(cfg.EXTRACTION_FIELDS)
    print(f'{cfg.LLM_MODEL_TAG} with {cfg.PROMPT_STATUS} / {cfg.PROMPT_QUOTE}: '
          f'{total - wrong} of {total} development values correct')


if __name__ == '__main__':
    main()