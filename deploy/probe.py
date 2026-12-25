"""Check InfiniLM model discovery and compare the two template modes on actual generations."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
from urllib.parse import urlsplit

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_gateway import HTTP, MODEL, PromptMeter


def discover(base, expected, deadline):
    u = urlsplit(base)
    if u.scheme not in ('http', 'https') or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError('Invalid base URL')
    request = urllib.request.Request(base.rstrip('/')+'/models')
    if os.environ.get('QY_API_KEY'):
        request.add_header('Authorization', 'Bearer '+os.environ['QY_API_KEY'])
    while True:
        try:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError('Model probe timed out')
            with urllib.request.urlopen(request, timeout=left) as r:
                payload = json.load(r)
            rows = payload.get('data') if isinstance(payload, dict) else None
            if not isinstance(rows, list) or any(not isinstance(v, dict) or not isinstance(v.get('id'), str)
                                                  or not v['id'].strip() for v in rows):
                raise ValueError('Malformed model list')
            models = [v['id'] for v in rows]
            if not models:
                raise OSError('Model service has not listed any model')
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(1, max(0, deadline-time.monotonic())))
    if not expected:
        if len(models) != 1:
            raise ValueError('Set QY_MODEL_ID explicitly when multiple models are available')
        expected = models[0]
    if expected not in models or not expected.strip() or any(c in expected for c in '\r\n\0'):
        raise ValueError('The requested model is not on this server')
    return expected


PROMPT = [dict(role='user', content='Reply with exactly the two capital letters OK. No punctuation.')]


def check_answer(gateway, deadline, limit):
    reply, stats = gateway.generate(PROMPT, limit, deadline)
    valid = reply.strip() == 'OK' and stats.get('stop') in ('stop', 'end_turn', 'eos', None)
    return dict(valid=valid, reply_chars=len(reply), **stats)


def probe(base, expected, timeout, chat=True):
    if timeout <= 0:
        raise ValueError('Model probe timeout must be positive')
    deadline = time.monotonic() + timeout
    model = discover(base, expected, deadline)
    if chat:
        result = check_answer(HTTP(base, model), deadline, 512)
        if not result['valid']:
            raise ValueError('Model probe did not return a complete OK answer')
    return model


def compare(base, expected, timeout):
    deadline = time.monotonic() + timeout
    model = discover(base, expected or MODEL, deadline)
    path = os.getenv('QY_TOKENIZER_PATH') or os.environ['QY_MODEL_PATH']
    meter = PromptMeter(path)
    record = dict(model=model, template_sha256=meter.template_hash, results={})
    for mode in ('default', 'off'):
        gateway = HTTP(base, model, mode, meter=meter)
        try:
            result = check_answer(gateway, deadline, min(1024, int(os.getenv('QY_NEW_TOKENS', '1536'))))
        except (OSError, ValueError) as error:
            result = dict(valid=False, error=type(error).__name__, status=getattr(error, 'code', None))
        record['results'][mode] = result
    rows = list(record['results'].values())
    record['template_effect_observed'] = all(x.get('tokenizer_match') for x in rows) and (
        rows[0].get('prompt_tokens') != rows[1].get('prompt_tokens'))
    record['ready'] = bool(record['results']['off']['valid'] and record['template_effect_observed'])
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--id-only', action='store_true')
    mode.add_argument('--compare-thinking', action='store_true')
    p.add_argument('--timeout', type=int, default=180)
    a = p.parse_args()
    url = os.getenv('QY_MODEL_BASE_URL', 'http://127.0.0.1:' + os.getenv('QY_PORT', '8000') + '/v1')
    if a.compare_thinking:
        status = compare(url, os.getenv('QY_MODEL_ID'), a.timeout)
        print(json.dumps(status, indent=2))
        raise SystemExit(0 if status['ready'] else 1)
    print(probe(url, os.getenv('QY_MODEL_ID'), a.timeout, not a.id_only))
