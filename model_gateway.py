"""A single, measured chat boundary for the InfiniLM service, CLI probes and agent."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

MODEL = 'Qwen3.8-27B'
TRUNCATED = {'length', 'max_tokens', 'max_new_tokens'}


def request_id(messages):
    return hashlib.sha256(json.dumps(messages).encode('utf8')).hexdigest()


def thinking_mode(model, explicit=None):
    setting = explicit if explicit is not None else os.getenv('QY_THINKING', 'auto')
    if setting == 'auto':
        return 'off' if model.rsplit('/', 1)[-1].lower() == MODEL.lower() else 'default'
    if setting not in ('on', 'off', 'default'):
        raise ValueError('QY_THINKING must be auto, default, on or off')
    return setting


def chat_body(model, messages, limit, mode=None):
    mode = thinking_mode(model, mode)
    if type(limit) is not int or limit <= 0:
        raise ValueError('A positive generation budget is required')
    body = dict(model=model, temperature=0, stream=False, max_tokens=limit, messages=messages)
    if mode != 'default':
        body['chat_template_kwargs'] = {'enable_thinking': mode == 'on'}
    return body


def answer_text(raw):
    # InfiniLM may prefill the opening tag. Never pass a reasoning prefix to the editor.
    content = raw.strip()
    if re.match(r'^<think>\s*', content):
        if '</think>' not in content:
            return '', True
        return content.partition('</think>')[2].strip(), True
    # Permit literal XML text inside an already started source edit.
    if '</think>' in content and not content.startswith(('@@', '~~~', chr(96)*3)):
        return content.partition('</think>')[2].strip(), True
    return content, False


def normalize(result, elapsed):
    if not isinstance(result, dict) or not isinstance(result.get('choices'), list) or not result['choices']:
        raise ValueError('Missing choices in completion')
    choice = result['choices'][0]
    if not isinstance(choice, dict) or not isinstance(choice.get('message'), dict):
        raise ValueError('Missing completion message')
    stop, message = choice.get('finish_reason'), choice['message']
    raw = message.get('content')
    if isinstance(raw, list):
        raw = '\n'.join(x['text'] for x in raw if isinstance(x, dict)
                        and x.get('type') in ('text', 'output_text') and isinstance(x.get('text'), str))
    raw, had_prefix = answer_text(raw if isinstance(raw, str) else '')
    if stop in TRUNCATED:
        raw = ''
    elif stop not in (None, 'stop', 'eos', 'end_turn'):
        raise ValueError('Unsupported termination of text completion')
    elif not raw:
        raise ValueError('No final answer text. Check chat template and output budget.')
    usage = result.get('usage') or {}
    counts = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        val = usage.get(key) if isinstance(usage, dict) else None
        if type(val) is int and val >= 0:
            counts[key] = val
    if len(counts) == 3 and counts['prompt_tokens'] + counts['completion_tokens'] != counts['total_tokens']:
        raise ValueError('Contradictory service token counts')
    return raw, dict(counts, stop=stop, seconds=round(elapsed, 3),
                     reasoning_seen=bool(had_prefix or message.get('reasoning_content') or message.get('reasoning')))


class PromptMeter:
    """Match BasicLLMProcessor: render the local template, then tokenize without BOS."""
    def __init__(self, directory):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                                       trust_remote_code=False)
        template = self.tokenizer.chat_template
        if not isinstance(template, str) or not template:
            raise ValueError('Missing local chat template')
        self.template_hash = hashlib.sha256(template.encode()).hexdigest()

    def measure(self, messages, mode, tools=None):
        kwargs = {} if mode == 'default' else {'enable_thinking': mode == 'on'}
        if tools:
            kwargs['tools'] = tools
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True, **kwargs)
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        return len(tokens), hashlib.sha256(prompt.encode()).hexdigest()

    def fit(self, messages, mode, context, limit, tools=None):
        length, rendered = self.measure(messages, mode, tools)
        original = length
        max_input = context - limit
        visible_end = None
        if max_input <= 0:
            raise ValueError('Output budget exhausts context')
        if length > max_input and len(messages) > 2:
            # For mini, keep full task and latest observations. Drop only complete old exchanges.
            while length > max_input and len(messages) > 4:
                nxt = next((i for i in range(3,len(messages)) if messages[i].get('role')=='assistant'),None)
                if nxt is None:
                    break
                messages = [*messages[:2], *messages[nxt:]]
                length, rendered = self.measure(messages, mode, tools)
        if length > max_input:
            # Shorten only the retrieved repository. Preserve the task, instructions and repair history.
            last = messages[-1]
            prefix, sep, source = last['content'].partition('\nRepository:\n')
            if not sep or last.get('role') != 'user':
                raise ValueError('Context exhausted before generation')
            cut = min([source.index(s) for s in ('\nImplementation checklist (verify against the user task):',
                                                  '\nPrevious attempt feedback:') if s in source] + [len(source)])
            rest = source[cut:]
            lines = re.findall(r'[^\n]*\n|[^\n]+$', source[:cut])
            lo, hi, best = 0, len(lines), None
            while lo <= hi:
                mid = (lo + hi) // 2
                shown = prefix + sep + ''.join(lines[:mid])
                reduced = shown + '\n[Later source omitted. Edit only visible lines.]\n' + rest
                candidate = [*messages[:-1], dict(last, content=reduced)]
                n, digest = self.measure(candidate, mode, tools)
                if n <= max_input:
                    best = (candidate, n, digest, len(shown))
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best is None or hi < 1:
                raise ValueError('Task and feedback exhaust model context')
            messages, length, rendered, visible_end = best
        stats = dict(input_tokens_local=length, input_tokens_before_fit=original,
                     rendered_sha256=rendered, template_sha256=self.template_hash)
        if visible_end is not None:
            stats['visible_user_prefix'] = visible_end
        return messages, stats


class HTTP:
    def __init__(self, base=None, model=None, mode=None, *, meter=None):
        self.base = (base or os.environ['QY_MODEL_BASE_URL']).rstrip('/')
        u = urlsplit(self.base)
        if u.scheme not in ('http', 'https') or not u.hostname or u.username or u.password or u.query or u.fragment:
            raise ValueError('Invalid model URL')
        self.model = (model or os.environ['QY_MODEL_ID']).strip()
        if not self.model or any(c in self.model for c in '\r\n\0'):
            raise ValueError('Invalid model ID')
        self.digest = os.getenv('QY_MODEL_REVISION') or os.getenv('QY_WEIGHT_REVISION') or 'see deployment record'
        self.timeout = float(os.getenv('QY_REQUEST_TIMEOUT', '120'))
        if not 0 < self.timeout <= 3600:
            raise ValueError('Invalid request timeout')
        self.mode = thinking_mode(self.model, mode)
        self.context = int(os.getenv('QY_CONTEXT') or '8192')
        self.strict = os.getenv('QY_REQUIRE_METER', '0') == '1'
        location = os.getenv('QY_TOKENIZER_PATH') or os.getenv('QY_MODEL_PATH')
        if not location:
            default = Path(__file__).parent / '.cloud' / 'tokenizer'
            if default.is_dir() and self.model.rsplit('/', 1)[-1].lower() == MODEL.lower():
                location = str(default)
        self.meter = meter if meter is not None else (PromptMeter(location) if location else None)
        if self.strict and self.meter is None:
            raise ValueError('Set QY_TOKENIZER_PATH to the serving tokenizer')

    def prepare(self, messages, limit, tools=None):
        stats = dict(requested_tokens=limit, context=self.context, thinking=self.mode)
        if self.meter is not None:
            messages, observed = self.meter.fit(messages, self.mode, self.context, limit, tools)
            stats.update(observed)
        stats.update(sent_sha256=request_id(messages))
        body = chat_body(self.model, messages, limit, self.mode)
        if tools:
            body.update(tools=tools, parallel_tool_calls=False)
        return body, stats

    def generate(self, messages, limit, deadline):
        raw, usage, _ = self.complete(messages, limit, deadline)
        return raw, usage

    def complete(self, messages, limit, deadline, tools=None):
        start = time.monotonic()
        if deadline <= start:
            raise TimeoutError('No time left for model call')
        body, stats = self.prepare(messages, limit, tools)
        hdr = {'Content-Type': 'application/json'}
        if os.getenv('QY_API_KEY'):
            hdr['Authorization'] = 'Bearer ' + os.environ['QY_API_KEY']
        req = urllib.request.Request(self.base+'/chat/completions', data=json.dumps(body).encode(), headers=hdr)
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('No time left after prompt construction')
        with urllib.request.urlopen(req, timeout=min(self.timeout, left)) as r:
            result = json.load(r)
        served = result.get('model') if isinstance(result, dict) else None
        if (served or self.strict) and served != self.model:
            raise ValueError('Model mismatch: requested '+self.model[:140]+', received '+str(served)[:140])
        calls = []
        tool_finish = None
        if tools and isinstance(result, dict) and result.get('choices'):
            choice = result['choices'][0]
            msg = choice.get('message') or {}
            if choice.get('finish_reason') in ('stop','tool_calls') and msg.get('tool_calls'):
                calls = msg['tool_calls']
                if not isinstance(calls, list):
                    raise ValueError('Invalid tool calls')
                tool_finish = choice['finish_reason']
                # Normalize the accounting through the same boundary as ordinary messages.
                result = {**result, 'choices':[dict(choice, finish_reason='stop',
                    message=dict(msg, content=msg.get('content') or 'tool invocation'))]}
        raw, usage = normalize(result, time.monotonic()-start)
        if tool_finish:
            usage['stop'] = tool_finish
            if not msg.get('content'):
                raw = ''
        if self.meter and 'prompt_tokens' in usage:
            stats['tokenizer_match'] = stats['input_tokens_local'] == usage['prompt_tokens']
        if self.strict and (not stats.get('tokenizer_match') or 'completion_tokens' not in usage
                            or usage['completion_tokens'] > limit or usage.get('stop') is None):
            raise ValueError('Server usage or finish reason does not match the declared inference budget')
        return raw, {**usage, **stats}, calls
