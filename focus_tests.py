"""Execute repository tests in a fresh working copy inside a disposable task runtime."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import ast
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import uuid

import workflow as w
from public_checks import PublicChecks, PYTEST
from test_selection import choose_suite
from unittest_checks import UnittestChecks, UNITTEST


def ignore(folder, names):
    skip = set()
    for name in names:
        if name in w.IGNORE or name in ('venv', '.mypy_cache', '.ruff_cache', '.hypothesis', '.nox'):
            skip.add(name)
            continue
        s = (Path(folder) / name).lstat()
        if (getattr(s, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
                or not (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode))):
            skip.add(name)
    return skip


@contextmanager
def copy(repo, scratch):
    with tempfile.TemporaryDirectory(prefix='qy-', dir=scratch) as space:
        child = shutil.copytree(repo, Path(space) / 'repo', ignore=ignore)
        yield child


def read_tail(stream, cap):
    stream.seek(max(0, stream.tell() - cap))
    return stream.read().decode('utf8', 'replace')


class TaskTests(w.NativeTests):
    """The outer task container supplies trust isolation. This class handles cleanup and time limits."""
    def run(self, repo, args, data=''):
        env = {k: os.environ[k] for k in ('PATH', 'LANG', 'LC_ALL', 'SYSTEMROOT') if k in os.environ}
        env.update(PYTHONPATH=os.pathsep.join([str(repo / 'src'), str(repo)]),
                   PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTHONNOUSERSITE='1',
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD=os.getenv('QY_PYTEST_DISABLE_AUTOLOAD', '1'),
                   HOME=str(repo.parent), TMPDIR=str(repo.parent), TEMP=str(repo.parent), TMP=str(repo.parent))
        if os.getenv('QY_PYTEST_PLUGINS'):
            env['PYTEST_PLUGINS'] = os.environ['QY_PYTEST_PLUGINS']
        command = [self.python, '-B', *args]
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            posix = os.name == 'posix'
            with subprocess.Popen(command, cwd=repo, env=env, stdout=out, stderr=err,
                                  stdin=subprocess.PIPE, start_new_session=posix) as p:
                try:
                    p.communicate(data.encode('utf8'), timeout=self.timeout)
                finally:
                    if posix:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    elif p.poll() is None:
                        p.kill()
                    p.wait()
            return subprocess.CompletedProcess(command, p.returncode, read_tail(out, 4 * 1024**2),
                                               read_tail(err, 8192))


MARK = "print('_QY_ASSERT_OK_')"


def instrument(script, marker):
    # prepare_checks has unparsed the AST to single statements. Write evidence
    # only to the original stream, never into the CLI's redirected StringIO.
    lines = script.split('\n')
    for stmt in ast.walk(ast.parse(script)):
        if not isinstance(stmt, ast.Assert):
            continue
        i = stmt.end_lineno
        if i >= len(lines) or lines[i].lstrip() != MARK:
            raise ValueError('Uninstrumented assertion')
        # A loop or the same check with a different message is still one expression.
        # Include source location separately for diagnostics, never for scoring.
        digest = w.sha(ast.dump(stmt.test).encode())[:24]
        if not any(isinstance(t, (ast.Name, ast.Call)) for t in ast.walk(stmt.test)):
            digest = 'constant'
        label = f'{marker}:{digest}:{stmt.lineno};'
        lines[i] = lines[i][:-len(MARK)] + f"print({label!r}, file=__import__('sys').__stdout__)"
    return '\n'.join(lines)


def evidence(stdout, marker):
    pattern = re.compile(re.escape(marker) + r':([a-f0-9]{24}|constant):([1-9]\d*);')
    probes = pattern.findall(stdout)
    observed = {(key, int(line)) for key, line in probes if key != 'constant'}
    return (pattern.sub('', stdout), dict(assertions=len(probes),
            assertion_ids=sorted({key for key, _ in observed}),
            assertion_lines=sorted({line for _, line in observed})))


def smoke_code(raw):
    """Only run a short Python example. This validation complements the outer job isolation."""
    if not raw.strip() or len(raw) > 4200:
        raise ValueError('Missing or oversized example')
    tree = ast.parse(raw)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            keys = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or '']
            if any(k.split('.')[0] in {'socket', 'ctypes', 'http', 'requests', 'shutil', 'multiprocessing',
                                        'importlib', 'urllib', 'pickle', 'pip', 'subprocess'} for k in keys):
                raise ValueError('Use an in-memory public API example only')
        if isinstance(n, ast.Call):
            fn = n.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, 'attr', '')
            if name in {'eval', 'exec', 'compileall', 'system', 'popen', 'spawn', 'open', 'unlink', 'remove',
                        'rmdir', 'chdir', 'write_text', 'write_bytes', 'exit', 'quit', '__import__'}:
                raise ValueError('Unsupported operation in example')
        if isinstance(n, (ast.While, ast.AsyncFor)) or isinstance(n, ast.Constant) and '_QY_ASSERT_OK_' in str(n.value):
            raise ValueError('Use finite inputs and plain assertions')
    prepared = w.prepare_checks(raw)
    if not any(isinstance(n, ast.Assert) and not isinstance(n.test, ast.Constant) for n in ast.walk(tree)):
        raise ValueError('Constant assertions are not evidence')
    return prepared


class Checks:
    def __init__(self, index, scratch, log, deadline, runner=None, prelude=''):
        self.repo, self.scratch, self.log = index.repo, scratch, log
        self.prelude, self.deadline = prelude, deadline
        self.runner = runner or TaskTests()
        self.framework = choose_suite(self.repo)
        self.pytest = self.framework == 'pytest'
        self.baseline = PublicChecks() if self.pytest else UnittestChecks()
        self.selected = list(index.selected) if self.pytest else []
        self.public_modules = [p for p in index.tests if p.endswith('.py') and
                               all(s.isidentifier() for s in p[:-3].split('/'))][:100]
        self.clean = False
        self.log('test_suite', framework=self.framework, runner=type(self.runner).__name__,
                 paths=self.selected, scope='selected' if self.selected else 'discovery')

    def suite(self):
        if not self.pytest:
            return ('_qy_public_modules=' + repr(self.public_modules) + '\n' if self.public_modules else '') + UNITTEST
        if not self.selected:
            return PYTEST
        args = ['-o', 'addopts=', *['./'+p for p in self.selected]]
        return '_qy_test_args=' + repr(args) + '\n' + PYTEST

    def observe(self, repo, requests, stage):
        """Collect bounded observations, never letting an unavailable worker certify a contract."""
        if not requests:
            return []
        unknown = [['unknown', '未能执行接口检查'] for _ in requests]
        marker = '_QY_CONTRACT_' + uuid.uuid4().hex
        worker = Path(__file__).with_name('focus_observe.py').read_text('utf8')
        script = self.prelude + '\n_qy_requests=' + repr(requests) + '\n_qy_marker=' + repr(marker) + '\n' + worker
        started = time.monotonic()
        result = unknown
        try:
            with copy(repo,self.scratch) as space:
                remaining = self.deadline-time.monotonic()-3
                if remaining < 1 or len(script.encode())>30000:
                    raise TimeoutError()
                self.runner.timeout = min(6, remaining)
                run = self.runner.run(space, ['-c',script])
            if run.returncode == 0 and run.stdout.count(marker)==1:
                values = json.loads(run.stdout.rpartition(marker)[2].splitlines()[0])
                if (isinstance(values,list) and len(values)==len(requests) and
                        all(isinstance(x,list) and len(x)==2 and x[0] in ('unknown','pass','broken','missing')
                            and isinstance(x[1],str) and len(x[1])<=310 for x in values)):
                    result=values
        except (OSError, ValueError, TimeoutError, IndexError, RecursionError, subprocess.TimeoutExpired):
            pass
        self.log('contract_observation', stage=stage, elapsed=round(time.monotonic()-started,3),
                 checks=[dict(path=r['path'],target=r['name'],kind=r['kind'],state=x[0],detail=x[1])
                        for r,x in zip(requests,result)])
        return result

    def check(self, name, repo, script=None):
        public = name.startswith('public')
        if public:
            self.baseline.preserved = False
            script = self.suite()
        start = time.monotonic()
        extra = {}
        ok = False
        try:
            with copy(repo, self.scratch) as space:
                remaining = self.deadline - time.monotonic() - 2
                if remaining < 1:
                    raise TimeoutError('No time left for verification')
                self.runner.timeout = min(24 if public else 9, remaining)
                marker = '_QY_OK_' + uuid.uuid4().hex
                prepared = script if public else instrument(script, marker)
                result = self.runner.run(space, ['-c', self.prelude + '\n' + prepared])
                if public:
                    ok, detail, extra = self.baseline.result(name, result.returncode, result.stdout, result.stderr)
                else:
                    output, extra = evidence(result.stdout, marker)
                    count = extra['assertions']
                    text = (output + '\n' + result.stderr).strip()
                    extra.update(exit=result.returncode, script_sha256=w.sha(script.encode()))
                    ok = result.returncode == 0 and bool(extra['assertion_ids'])
                    detail = ('assertions passed: ' + str(count) + '\n' + text[-920:]).strip()
                    if not ok:
                        where = re.findall(r'File "<string>", line (\d+)', text)
                        if where:
                            n = int(where[-1]) - self.prelude.count('\n') - 2
                            if 0 <= n < len(script.splitlines()):
                                detail += '\nFailing example line: ' + script.splitlines()[n].strip()[:220]
        except (subprocess.TimeoutExpired, TimeoutError):
            detail, extra = 'test timeout', {'available': False, 'timeout': True}
        self.log('test', name=name, passed=ok, output=detail, elapsed=round(time.monotonic()-start, 3), **extra)
        return ok, detail, extra

    def before(self):
        self.clean, detail, stats = self.check('public-before', self.repo)
        if not stats.get('available') and len(self.selected) > 1:
            self.selected = self.selected[:1]
            self.log('test_retry', reason='first set unavailable', paths=self.selected)
            self.clean, detail, stats = self.check('public-before', self.repo)
        self.log('baseline', state='clean' if self.clean else
                 'partial' if self.baseline.original is not None else 'unavailable', paths=self.selected)

    def compatibility(self, repo):
        ok, text, stats = self.check('public-after', repo)
        if self.baseline.original is None:
            return 'unknown', text
        if not self.baseline.preserved:
            return ('regression' if stats.get('regressions') else 'incomplete'), text
        return ('pass' if ok and self.clean else 'preserved'), text
