"""Low-cost observation of contracts, based only on a visible task, example and source."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import re

from focus_tests import MARK, smoke_code
from repository_map import module_name
from workflow import sha


ONE_PASS = re.compile(
    r'(?:一次性|单次|单遍|只能(?:消费|遍历|迭代|读取)一次|仅(?:消费|遍历|迭代|读取)一次)'
    r'|(?:one[- ]shot|single[- ](?:use|pass)|only once|non[- ]rewindable)', re.I)
ITERABLE = re.compile(r'迭代|可迭|生成器|\b(?:iterator|iterable|generator)s?\b', re.I)
STREAM = re.compile(r'分块|跨(?:越)?(?:块|缓冲)|缓冲区|多字节|chunk|multi[- ]byte|buffer', re.I)
RISK = re.compile(r'快照|记录的|独立|身份|原对象|回调|惰性|立即|时机|顺序|依次|编译一次|'
                  r'跨文件|同步修改|多入口|兼容旧|回滚|并发|重入|撤销|'
                  r'\b(?:lazy|snapshot|callback|identity|mutation|concurren\w*|thread|rollback)\b', re.I)
MISSING = re.compile(r"""(?:has no attribute |cannot import name |unexpected keyword argument )['"](\w+)['"]""")
ERROR = re.compile(r'(?m)^([a-zA-Z_][\w.]*?(?:Error|Exception))(?::[^\n]*)?$')


def one_pass(task):
    return bool(ONE_PASS.search(task) and ITERABLE.search(task))


def needs_design(task, hints):
    return bool(hints or one_pass(task) or STREAM.search(task) or RISK.search(task))


def category(task, ok, detail, meta):
    """Never count setup/fixture errors or absent assertions as a reproduced behavior."""
    if ok:
        return 'pass'
    if meta.get('timeout'):
        return 'timeout'
    if meta.get('exit') == 0:
        return 'not_exercised'
    errors = list(ERROR.finditer(detail))
    if not errors:
        return 'unknown'
    last = errors[-1]
    name = last[1].rsplit('.', 1)[-1]
    if name in ('ModuleNotFoundError', 'FileNotFoundError', 'PermissionError', 'TimeoutError'):
        return 'unavailable'
    if name == 'AssertionError':
        return 'assertion'
    target = MISSING.search(last[0])
    if (name in ('AttributeError', 'ImportError', 'TypeError') and target and
            re.search(r'(?<![A-Za-z_0-9])' + re.escape(target[1]) + r'(?![A-Za-z_0-9])', task)):
        return 'missing_api'
    if target and name in ('ImportError', 'AttributeError'):
        return 'unverified_api'
    return 'unverified_error'


def without_marks(script):
    return '\n'.join(line for line in script.splitlines() if line.lstrip() != MARK)


def grounded(task, script, meta):
    """Identify only executed literal equalities directly stated in the task, not inferred values."""
    mentioned = set()
    for stmt in ast.walk(ast.parse(script)):
        if not isinstance(stmt, ast.Assert) or stmt.lineno not in meta.get('assertion_lines', ()):
            continue
        expr = stmt.test
        if (not isinstance(expr, ast.Compare) or len(expr.ops) != 1 or not isinstance(expr.ops[0], ast.Eq)
                or not isinstance(expr.left, ast.Call) or not isinstance(expr.left.func, (ast.Name,ast.Attribute))):
            continue
        call = expr.left
        try:
            for v in [*call.args, *(kw.value for kw in call.keywords), expr.comparators[0]]:
                ast.literal_eval(v)
        except (TypeError, ValueError, RecursionError):
            continue
        if not all(kw.arg for kw in call.keywords):
            continue
        left, right = re.escape(ast.unparse(call)), re.escape(ast.unparse(expr.comparators[0]))
        if re.search(r'(?<![A-Za-z_0-9])' + left +
                     r'[\x60\s]*(?:==|->|=>|→|returns?|返回|得到)[\x60\s]*' + right +
                     r'(?=$|[\s\x60。，；,;]|[.](?:\s|$))', task):
            mentioned.add(stmt.lineno)
    return bool(mentioned)


def iterator_variant(task, prepared):
    """Only change a single direct, literal, public example with a one-shot input contract."""
    if not prepared or not one_pass(task) or re.search(
            r'不(?:支持|接受|允许)|拒绝|不适用|仅限列表|\b(?:reject|exclude|unsupported|not support)\w*', task, re.I):
        return ''
    try:
        tree = ast.parse(without_marks(prepared))
        if len(tree.body) != 2:
            return ''
        imp, check = tree.body
        if (not isinstance(imp, ast.ImportFrom) or len(imp.names) != 1 or imp.level
                or imp.names[0].asname or imp.names[0].name in ('iter', '*')
                or not isinstance(check, ast.Assert) or not isinstance(check.test, ast.Compare)
                or len(check.test.ops) != 1 or not isinstance(check.test.ops[0], ast.Eq)):
            return ''
        call = check.test.left
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != imp.names[0].name or not call.args):
            return ''
        expected = ast.literal_eval(check.test.comparators[0])
        args = [ast.literal_eval(v) for v in call.args]
        for kw in call.keywords:
            if not kw.arg:
                return ''
            ast.literal_eval(kw.value)
        if (not isinstance(args[0], (str, bytes, list, tuple)) or not 0 < len(args[0]) <= 256
                or any(isinstance(x, (str, bytes, list, tuple, dict, set)) for x in args[1:])
                or type(expected) in (str, bytes) and type(expected) is type(args[0])):
            return ''
        call.args[0] = ast.Call(func=ast.Name(id='iter', ctx=ast.Load()), args=[call.args[0]], keywords=[])
        return smoke_code(ast.unparse(ast.fix_missing_locations(tree)))
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return ''


def delegation_variant(task, raw, view):
    """Observe a mandated eager call at a module boundary, using just one literal example."""
    from focus_precheck import DIRECT
    if not DIRECT.search(task):
        return ''
    required = set()
    for clause in re.split(r'[。；，,\n;]', task[:24000]):
        if (re.search(r'立即|立刻|马上|immediat\w*|eagerly', clause, re.I)
                and re.search(r'(?<![不每])一次|(?<!\d)1\s*次|\bonce\b', clause, re.I)
                and not re.search(r'至多|最多|不必|不要|不应|可选|at most|optional|never|not ', clause, re.I)):
            required.update(x.rstrip('.').split('.')[-1] for x in DIRECT.findall(clause))
    if len(required) != 1:
        return ''
    helper = next(iter(required))
    if helper.startswith('_') or not helper.isidentifier():
        return ''
    try:
        modules = set()
        for path, source in view.sources.items():
            mod = module_name(path)
            if not path.endswith('.py') or not mod or not all(x.isidentifier() for x in mod.split('.')):
                continue
            if any(isinstance(fn, ast.FunctionDef) and fn.name == helper and fn.lineno in view.visible[path]
                   for fn in ast.parse(source).body):
                modules.add(mod)
        if len(modules) != 1:
            return ''
        mod = next(iter(modules))
        aliases, names, literal = set(), {}, {}
        for stmt in ast.parse(raw).body:
            if isinstance(stmt, ast.Import):
                aliases.update(a.asname or a.name for a in stmt.names if a.name == mod)
            if isinstance(stmt, ast.ImportFrom) and stmt.module == mod and not stmt.level:
                names.update({a.asname or a.name:a.name for a in stmt.names})
            if not isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Assert)):
                continue
            if isinstance(stmt, ast.Assign):
                for name in stmt.targets:
                    if isinstance(name, ast.Name):
                        literal.pop(name.id, None)
                        try:
                            ast.literal_eval(stmt.value)
                        except (TypeError, ValueError, RecursionError):
                            continue
                        literal[name.id] = stmt.value
            for call in ast.walk(stmt):
                if not isinstance(call, ast.Call):
                    continue
                fn = call.func
                api = names.get(fn.id) if isinstance(fn, ast.Name) else (
                    fn.attr if isinstance(fn, ast.Attribute) and ast.unparse(fn.value) in aliases else '')
                if not api or api == helper or api.startswith('_') or not re.search(
                        r'(?<![A-Za-z0-9_])'+re.escape(api)+r'(?![A-Za-z0-9_])',task):
                    continue
                if any(not arg.arg for arg in call.keywords):
                    continue
                call.args = [literal.get(x.id, x) if isinstance(x, ast.Name) else x for x in call.args]
                for kw in call.keywords:
                    if isinstance(kw.value, ast.Name):
                        kw.value = literal.get(kw.value.id, kw.value)
                try:
                    for arg in [*call.args, *(kw.value for kw in call.keywords)]:
                        ast.literal_eval(arg)
                except (TypeError, ValueError, RecursionError):
                    continue
                call.func = ast.Attribute(value=ast.Name(id='api_module', ctx=ast.Load()), attr=api, ctx=ast.Load())
                return smoke_code(f"""import {mod} as api_module
from unittest.mock import patch
with patch.object(api_module, {helper!r}, wraps=api_module.{helper}) as observed:
    value = {ast.unparse(call)}
    assert observed.call_count == 1, ({helper!r}, observed.call_count)
""")
    except (SyntaxError, ValueError, RecursionError, TypeError):
        pass
    return ''


SEPARATOR = frozenset(('sep', 'delim', 'delimiter', 'separator'))
WIDTH = frozenset(('buf_size', 'bufsize', 'buffer_size', 'block_size', 'chunk_size', 'read_size'))
CALLBACK = frozenset(('callback', 'cb', 'on_record', 'on_item', 'on_chunk', 'on_data'))


def byte_stream(task):
    return (STREAM.search(task) and re.search(r'分隔|分界|separator|delimiter', task, re.I)
            and re.search(r'字节|bytes?', task, re.I) and re.search(r'回调|callback', task, re.I)
            and re.search(r'原始|原样|不变|unchanged|unmodified|verbatim', task, re.I))


def visible_stream_variant(task, view, *, preservation=False):
    """Fallback after an absent/truncated design. Require an unambiguous visible reader/writer."""
    if not byte_stream(task):
        return ''
    results = []
    for path, source in view.sources.items():
        mod = module_name(path)
        if not path.endswith('.py') or not mod or not all(x.isidentifier() for x in mod.split('.')):
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        for fn in tree.body:
            if (not isinstance(fn, ast.FunctionDef) or fn.name.startswith('_') or fn.args.posonlyargs
                    or len(fn.args.args) < 2 or not re.search(r'\b'+re.escape(fn.name)+r'\b', task, re.ASCII)
                    or fn.lineno not in view.visible[path]
                    or not set(range(fn.lineno, fn.body[0].lineno)) <= view.visible[path]):
                continue
            params = [p.arg for p in fn.args.args]
            defaults = dict(zip(reversed(params), reversed(fn.args.defaults)))
            defaults.update({k.arg:v for k,v in zip(fn.args.kwonlyargs,fn.args.kw_defaults) if v is not None})
            rest = set(params[2:]) | {a.arg for a in fn.args.kwonlyargs}
            if (any(len(names & rest) != 1 for names in (SEPARATOR, WIDTH, CALLBACK))
                    or rest - SEPARATOR - WIDTH - CALLBACK - defaults.keys()):
                continue
            accesses = {(x.value.id,x.attr) for x in ast.walk(fn) if isinstance(x,ast.Attribute)
                        and isinstance(x.value,ast.Name) and x.lineno in view.visible[path]}
            if (params[0],'read') not in accesses or (params[1],'write') not in accesses:
                continue
            sep, width, hook = (next(iter(group & rest)) for group in (SEPARATOR, WIDTH, CALLBACK))
            if not (isinstance(defaults.get(sep), ast.Constant) and isinstance(defaults[sep].value,bytes)):
                continue
            # Compare the same stream split differently. No expected output from the repository.
            call = ast.parse(f'f(src, dst, {sep}=b"<>", {width}=1, {hook}=collect)', mode='eval').body
            results.append((mod,fn,call))
    if len(results) != 1:
        return ''
    try:
        return _split_call(*results[0], {'src':b'left<>right<>rest', 'dst':None}, task,
                           preservation=preservation)
    except (ValueError, TypeError, RecursionError, SyntaxError):
        return ''


def stream_variant(task, raw, view):
    """Change read granularity of a visible call. Compare whole and fragmented observations.

    Require an explicit byte-preserving, delimited stream contract and a literal example.
    Derive the data and argument bindings from that example, never import its fixture code.
    """
    if not byte_stream(task):
        return ''
    try:
        tree = ast.parse(raw)
        origins, streams = {}, {}
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module and not stmt.level:
                for a in stmt.names:
                    if not a.name.startswith('_'):
                        origins[a.asname or a.name] = (stmt.module, a.name)
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Call)
                    and ast.unparse(stmt.value.func) in ('io.BytesIO', 'BytesIO') and len(stmt.value.args) <= 1):
                streams[stmt.targets[0].id] = ast.literal_eval(stmt.value.args[0]) if stmt.value.args else None
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id in origins):
                continue
            call = stmt.value
            mod, name = origins[call.func.id]
            if not all(p.isidentifier() for p in mod.split('.')) or not name.isidentifier():
                continue
            for path, source in view.sources.items():
                if module_name(path) != mod or not path.endswith('.py'):
                    continue
                for fn in ast.parse(source).body:
                    if (isinstance(fn, ast.FunctionDef) and fn.name == name and
                            fn.lineno in view.visible[path] and not fn.args.posonlyargs and
                            set(range(fn.lineno,fn.body[0].lineno)) <= view.visible[path]):
                        result = _split_call(mod, fn, call, streams, task)
                        if result:
                            return result
    except (SyntaxError, ValueError, TypeError, RecursionError):
        pass
    return ''


def record_contract(task, switch):
    """Only infer callback contents when the requirement specifies both modes and the tail.

    A byte-preserving output by itself says nothing about whether callbacks keep
    delimiters, aggregate counts or report fragments. Abstain in those cases.
    """
    if not switch or not byte_stream(task):
        return False
    if re.search(r'转义|引号|跳过|忽略|聚合|批量|去空格|只回调|截断|解码|不(?:再|要|应|得)?(?:回调|调用|传|发送)|'
                 r"\b(?:escap\w*|quot\w*|skip\w*|aggregat\w*|batch\w*|ignore\w*|trim\w*|decode\w*|"
                 r"never|not|don['’]t|doesn['’]t|except)\b",
                 task, re.I):
        return False
    requirements = (
        r'每(?:遇到|遇|个|一处|次遇到).{0,12}分隔.{0,16}一次|'
        r'once (?:for|per) (?:each |every )?(?:delimiter|separator)',
        r'不(?:含|包括|包含|带).{0,6}分隔|(?:without|excluding|exclude)\s+(?:the\s+)?(?:delimiter|separator)',
        r'非空.{0,10}(?:尾|末|剩余).{0,12}(?:回调|调用)|'
        r'(?:non[- ]?empty (?:final |trailing )?(?:tail|record|remainder)|(?:tail|remainder) if non[- ]?empty)',
        r'\b' + re.escape(switch) + r'\s*=\s*True\b\s*(?:时|时应|则|时则)?\s*'
        r'(?:传入?|发送|传递|回调|返回|sends?|passes?|emits?|reports?|returns?)\s*1(?!\w|\.\d)',
    )
    return all(re.search(pattern, task, re.I | re.ASCII) for pattern in requirements)


def _split_call(module, fn, call, streams, task, *, preservation=False):
    params = [p.arg for p in fn.args.args]
    if len(call.args) < 2 or len(call.args) > len(params) or any(
            not isinstance(x, ast.Name) or x.id not in streams for x in call.args[:2]):
        return ''
    data, empty = (streams[x.id] for x in call.args[:2])
    if not isinstance(data, bytes) or not 2 <= len(data) <= 512 or empty is not None:
        return ''
    supplied = dict(zip(params[2:], call.args[2:]))
    for kw in call.keywords:
        if not kw.arg or kw.arg in supplied or kw.arg not in params[2:]+[p.arg for p in fn.args.kwonlyargs]:
            return ''
        supplied[kw.arg] = kw.value
    def find(names):
        names = set(names).intersection(supplied)
        return next(iter(names)) if len(names) == 1 else None
    sep = find(SEPARATOR)
    size = find(WIDTH)
    callback = find(CALLBACK)
    if not (sep and size and callback):
        return ''
    delim = ast.literal_eval(supplied[sep])
    if not isinstance(delim, bytes) or not delim or delim not in data or len(delim) > 32:
        return ''
    if len(delim) == 1:
        extra = next((bytes([v]) for v in range(256) if v not in data), None)
        if extra is None:
            return ''
        data = data.replace(delim, delim + extra)
        delim += extra
    if (re.search(r'允许空记录|包含空记录|(?:include|allow|preserve) empty records', task, re.I)
            and delim + delim not in data):
        data = data.replace(delim, delim + delim, 1)
    kw = [f'{sep}={delim!r}', f'{size}=width', f'{callback}=events.append']
    # A correct count can hide corrupt values. Check both settings only if the
    # task explicitly contrasts the two meanings of one boolean callback flag.
    defaults = dict(zip(reversed(params), reversed(fn.args.defaults)))
    defaults.update({k.arg:v for k,v in zip(fn.args.kwonlyargs,fn.args.kw_defaults)})
    switches = []
    for key, default in defaults.items():
        if (isinstance(default,ast.Constant) and type(default.value) is bool
                and (key.startswith(callback+'_') or re.search(r'count|length|record',key,re.I))
                and re.search(r'\b'+re.escape(key)+r'\s*=\s*(?:True|False)',task,re.I|re.ASCII)
                and (re.search(r'否则|反之|otherwise|else',task,re.I)
                     or len(set(re.findall(r'\b'+re.escape(key)+r'\s*=\s*(True|False)',task,re.ASCII)))==2)):
            switches.append(key)
    switch = switches[0] if len(switches)==1 else None
    if switch:
        if switch in supplied and type(ast.literal_eval(supplied[switch])) is not bool:
            return ''
        kw.append(f'{switch}=mode')
    for key, node in supplied.items():
        if key not in (sep, size, callback, switch):
            flag = ast.literal_eval(node)
            if not isinstance(flag, bool):
                return ''
            kw.append(f'{key}={flag!r}')
    explicit = record_contract(task, switch)
    if preservation:
        if not explicit:
            return ''
        # A separate, aligned input: one complete record followed by an unterminated
        # tail. It is a veto only if it actually passed on the unmodified checkout.
        other = next(bytes([v]) for v in range(65, 128) if v not in delim)
        parts = [other * 2, other * (len(delim) + 2)]
        return smoke_code(f"""from {module} import {fn.name} as stream_api
from io import BytesIO
payload = {delim.join(parts)!r}
width = len(payload) + 1
for mode in (False, True):
    sink, events = BytesIO(), []
    stream_api(BytesIO(payload), sink, {', '.join(kw)})
    expected = [1, 1] if mode else {parts!r}
    assert sink.getvalue() == payload, ('aligned output', payload, sink.getvalue())
    assert events == expected, ('aligned events', mode, events, 'expected', expected)
""")
    incremental = (re.search(r'及时|立即|边读边|promptly|immediate|before (?:the )?next read', task, re.I)
                   and re.search(r'记录|完整|record|deliver|emit', task, re.I)
                   and re.search(r'每(?:遇|个|条)|逐条|per (?:record|delimiter)|each', task, re.I))
    observer = ''
    if incremental:
        # A buffered-all-at-EOF solution can match both final observations. Check
        # progress immediately before another read, including a short final read.
        premature = """
            if self.tell() < len(payload):
                assert len(events) <= cuts, ('premature callback', 'read(%s)' % width, prefix, events, 'complete', cuts)""" if explicit else ''
        observer = f"""
    class Observed(BytesIO):
        def read(self, n=-1):
            prefix = self.getvalue()[:self.tell()]
            cuts = prefix.count({delim!r}){premature}
            if cuts:
                complete = prefix[:len(prefix) - len(prefix.split({delim!r})[-1])]
                assert sink.getvalue().startswith(complete), ('undelivered bytes', prefix, sink.getvalue())
                assert len(events) >= cuts, ('missing events', prefix, events, cuts)
            return super().read(n)"""
    source = 'Observed' if incremental else 'BytesIO'
    return smoke_code(f"""from {module} import {fn.name} as stream_api
from io import BytesIO
payload = {data!r}
def observe(width):
    sink, events = BytesIO(), []{observer}
    stream_api({source}(payload), sink, {', '.join(kw)})
    return sink.getvalue(), events
for mode in {(False, True) if switch else (None,)}:
    whole, events = observe(len(payload) + 1)
    assert whole == payload and events, (mode, whole, events)
    split = observe(1)
    assert split == (whole, events), ('mode', mode, 'read(1)', split, 'whole', (whole, events))
""")


def failure_message(kind, script, detail):
    """Keep the witness and actual difference ahead of auxiliary instrumentation."""
    lines = without_marks(script).splitlines()
    if kind in ('chunking', 'preservation'):
        important = ('from ', 'payload = ', 'stream_api(', 'for mode in ', 'whole, events = ', 'split = ',
                     'width = ', 'expected = ')
        lines = [line.strip() for line in lines if line.strip().startswith(important)]
    errors = list(ERROR.finditer(detail))
    error = errors[-1].group() if errors else ''
    if not error:
        error = detail[-480:]
    elif len(error) > 480:
        error = error[:300] + ' ... ' + error[-170:]
    where = next((s for s in reversed(detail.splitlines()) if s.startswith('Failing example line:')), '')
    return '\n'.join(s for s in (error, where[:178], '\n'.join(lines)[:660]) if s)


@dataclass(frozen=True)
class Probe:
    source: str
    script: str
    before: str

    @property
    def digest(self):
        return sha(self.script.encode())


class Evidence:
    """Freeze the same evidence set across all candidates, with provenance for every test."""
    def __init__(self, task, checks, log):
        self.task, self.checks, self.log = task, checks, log
        self.probes = {}
        self.tried = set()
        self.obligatory = False

    def register(self, kind, script):
        if not script or script in self.tried:
            return None
        self.tried.add(script)
        suffix = '' if kind == 'model' else '-' + kind
        passed, text, meta = self.checks.check('feature-before' + suffix, self.checks.repo, script)
        before = category(self.task, passed, text, meta)
        probe = Probe(kind, script, before)
        active = before in ('pass', 'assertion', 'missing_api', 'unverified_api')
        if kind == 'task':
            # A directly supplied example remains binding even when it already passed.
            active = before not in ('timeout', 'unavailable', 'not_exercised')
            self.obligatory = self.obligatory or active
        elif kind == 'preservation':
            active = before == 'pass'
        self.log('probe', source=kind, before=before, active=active, digest=probe.digest)
        if active:
            self.probes[script] = probe
        else:
            self.log('weak_check', source=kind, reason=before)
        return before, text

    def propose(self, raw, view):
        try:
            script = smoke_code(raw)
            report = self.register('model', script)
            if not any(p.source == 'chunking' for p in self.probes.values()):
                self.register('chunking', stream_variant(self.task, raw, view))
            if not any(p.source == 'delegation' for p in self.probes.values()):
                self.register('delegation', delegation_variant(self.task, raw, view))
            return report
        except (ValueError, SyntaxError, RecursionError) as exc:
            self.log('weak_check', source='model', reason=str(exc)[:200])
            return None

    def evaluate(self, work):
        result = Findings()
        unique = set()
        failed = []
        observed = set()
        for script, probe in self.probes.items():
            kind = probe.source
            suffix = '' if kind == 'model' else '-' + kind
            passed, text, meta = self.checks.check('feature-after' + suffix, work, script)
            after = category(self.task, passed, text, meta)
            before = probe.before
            relation = kind in ('iteration', 'chunking', 'delegation')
            meaningful = before == 'assertion'
            anchored = passed and grounded(self.task, script, meta)
            if kind == 'preservation' and not passed:
                # Only a known-good, independently derived control may veto an edit.
                # Infrastructure problems give uncertainty, not a false regression.
                if after in ('assertion', 'missing_api', 'unverified_api', 'unverified_error'):
                    result.lost_controls += 1
                    result.control_info = failure_message(kind, script, text)
                    result.failures += 1
                else:
                    result.uncertain += 1
                self.log('observation', source=kind, digest=probe.digest, before=before,
                         after=after, meaning='preservation')
                continue
            if kind == 'task':
                if not passed and result.task_ok:
                    result.task_info = text
                result.task_ok = result.task_ok and passed
                if not passed and before == 'pass':
                    result.task_regressions += 1
                if not passed and before == 'assertion':
                    result.task_unresolved += 1
            elif before == 'unverified_api':
                self.log('observation', source=kind, digest=probe.digest, before=before, after=after,
                         meaning='unverified_api')
                continue
            if passed:
                if before != 'pass':
                    result.proved += 1
                    result.behavior += int(meaningful)
                    result.contract_repairs += int(meaningful and (kind == 'task' or relation))
                    result.api += int(before == 'missing_api')
                    result.anchored += int(anchored)
                    unique.update(meta.get('assertion_ids', []))
                if relation:
                    result.relations += 1
                if kind != 'task' and (relation or meaningful or anchored or before == 'pass'):
                    observed.add(probe.digest)
            elif kind != 'task':
                if after in ('assertion', 'missing_api'):
                    result.failures += 1
                    result.missing += int(after == 'missing_api')
                    result.relation_failures += int(relation)
                    if kind=='model' and meaningful and after=='assertion':
                        # The same runnable example failed on the starter and on this candidate.
                        # It deserves a second attempt, not an unconditional veto.
                        result.persistent_example = True
                    if relation:
                        result.risk = kind
                    # Reproducing the starter failure or breaking an invariant deserves
                    # priority over chasing an unverified expectation behind a new API.
                    priority = 3 if relation else 2 if meaningful else 1
                    failed.append((priority, failure_message(kind, script, text)))
                else:
                    result.uncertain += 1
                    self.log('weak_check', source=kind, reason=after, digest=probe.digest)
            self.log('observation', source=kind, digest=probe.digest, before=before, after=after, anchored=anchored,
                     distinct=len(set(meta.get('assertion_ids', ()))),
                     meaning=('preservation' if before == 'pass' else
                              'interface' if before == 'missing_api' else 'behavior' if meaningful else 'unknown'))
        result.distinct = len(unique)
        result.passed = frozenset(observed)
        if failed:
            result.failing = max(failed, key=lambda x:x[0])[1]
        return result


@dataclass
class Findings:
    task_ok: bool = True
    task_info: str = ''
    task_regressions: int = 0
    task_unresolved: int = 0
    proved: int = 0
    api: int = 0
    anchored: int = 0
    missing: int = 0
    behavior: int = 0
    contract_repairs: int = 0
    relations: int = 0
    failures: int = 0
    relation_failures: int = 0
    risk: str = ''
    uncertain: int = 0
    lost_controls: int = 0
    control_info: str = ''
    distinct: int = 0
    failing: str = ''
    persistent_example: bool = False
    passed: frozenset = frozenset()

    @property
    def clean(self):
        return self.task_ok and not (self.failures or self.uncertain)

    def rank(self, state, notes):
        # A model can "fix" a guessed exception or return value by breaking the
        # real contract. Missing API -> guessed assertion alone cannot break a tie.
        return (int(self.task_ok), int(state in ('pass', 'preserved')), -self.relation_failures,
                self.relations, -len(notes), self.behavior, self.anchored, -self.missing)
