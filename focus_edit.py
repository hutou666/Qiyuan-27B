"""Checked multi-file transactions for a numbered view, with an optional executable example."""
from __future__ import annotations

import ast
from collections import defaultdict
from collections import Counter
from dataclasses import dataclass
import difflib
import os
import re
import tempfile

import workflow as w

HEADER = re.compile(r'^@@(LINES|AFTER|BEFORE|FILE|DELETE)\s+([\w./-]+\.pyi?)(?:[ \t]+(\d{1,7})(?::(\d{1,7}))?)?[ \t]*$')
FENCE = re.compile(r'(\x60{3}|~~~)(?:python|py|text|patch|diff)?[ \t]*$', re.I)


@dataclass
class Proposal:
    source: dict
    plan: str
    check: str
    accepted: bool = False


def plan_prefix(text):
    """Fold only a leading plan. Never consume code frames or trailing debris."""
    lines = text.strip().split('\n')
    if not lines or not (lines[0].rstrip() == '@@PLAN' or lines[0].startswith('@@PLAN ')):
        return text
    i = 1
    while i < len(lines) and not lines[i].lstrip().startswith(('@@', chr(96)*3, '~~~')):
        i += 1
    notes = ' '.join([lines[0][6:].strip(), *(x.strip() for x in lines[1:i])]).strip()
    if not notes:
        return text
    return '\n'.join(['@@PLAN '+notes[:950],*lines[i:]])


def blocks(reply):
    """Parse closed, complete blocks only. Reject unknown material between blocks."""
    lines = plan_prefix(reply.replace('\r\n', '\n')).strip().split('\n')
    fence, pending, body = None, None, []
    plan, checks, edits = '', None, []
    accepted = False
    for line in lines:
        if pending is not None:
            if line.rstrip() == '@@END':
                content = ''.join(x + '\n' for x in body)
                if pending == 'CHECK':
                    if checks is not None:
                        raise ValueError('Use one @@CHECK block only')
                    checks = content
                else:
                    edits.append((*pending, content))
                body, pending = [], None
            elif line.startswith('@@') or (fence and line.strip() == fence):
                raise ValueError('Missing @@END before the next block')
            else:
                body.append(line)
            continue
        if not line.strip():
            continue
        if fence and line.rstrip() == fence:
            fence = None
        elif accepted:
            raise ValueError('Unexpected material after approval')
        elif not fence and (match := FENCE.fullmatch(line)):
            fence = match[1]
        elif line.startswith('@@PLAN ') and not edits and not plan:
            plan = line[7:].strip()[:620]
        elif line.rstrip() == '@@ACCEPT' and not accepted:
            accepted = True
        elif line.rstrip() == '@@CHECK':
            pending = 'CHECK'
        elif (match := HEADER.fullmatch(line)):
            pending = match.groups()
        else:
            raise ValueError('Unexpected text. Start with @@LINES path.py 12:13 or @@AFTER path.py 12, finish each with @@END')
    if fence or pending is not None:
        raise ValueError('Unfinished reply. Close every block with @@END and omit markdown')
    if accepted and (edits or checks is not None) or (not accepted and not 1 <= len(edits) <= 32):
        raise ValueError('Return a complete batch of edits')
    return plan, checks or '', edits, accepted


def shape(tree):
    """Record publicly observable definition addresses without importing anything."""
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            result[node.name] = node
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        result[node.name + '.' + sub.name] = sub
    return result


def duplicate_definitions(source):
    """Count concrete definitions. Type overloads and property accessors can share one name."""
    counts = Counter()
    def visit(scope, prefix):
        for n in scope:
            if isinstance(n, ast.ClassDef):
                counts[prefix+n.name] += 1
                visit(n.body, prefix+n.name+'.')
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ignore = False
                for d in n.decorator_list:
                    if isinstance(d, ast.Name) and d.id == 'overload':
                        ignore = True
                    if isinstance(d, ast.Attribute) and (d.attr == 'overload' or
                            (d.attr in ('setter','deleter','getter','register') and
                             isinstance(d.value, ast.Name) and d.value.id == n.name)):
                        ignore = True
                if not ignore:
                    counts[prefix+n.name] += 1
    if source:
        visit(ast.parse(source).body, '')
    return counts


def interface_notes(prior, updated):
    if not prior or not updated:
        return []
    before = shape(ast.parse(prior))
    after = shape(ast.parse(updated))
    notes = []
    for key, node in before.items():
        if key not in after:
            notes.append('Missing original definition ' + key)
            continue
        other = after[key]
        if type(node) is not type(other):
            notes.append('Definition kind changed for ' + key)
        elif not isinstance(node, ast.ClassDef):
            old = [x.arg for x in node.args.posonlyargs + node.args.args]
            new = [x.arg for x in other.args.posonlyargs + other.args.args]
            if old != new[:len(old)]:
                notes.append('Original positional parameters changed for ' + key)
    return notes


class UnseenRange(ValueError):
    """A bounded edit in an existing file requires a fresh read before it can be considered."""
    def __init__(self, path, start, end):
        self.path, self.start, self.end = path, start, end
        super().__init__(f'{path} range {start}:{end} is not fully visible. Use only numbered lines shown')


def parse(repo, reply, task, view, review=False):
    # Some critics sign a completed repair with ACCEPT. A change always has to
    # pass the full parser and the same tests. It never counts as an approval.
    if review and re.search(r'(?m)^@@(?:LINES|BEFORE|AFTER|FILE|DELETE) ', reply):
        reply = re.sub(r'\n@@END[ \t]*\r?\n\s*@@ACCEPT\s*\Z', '\n@@END', reply)
    plan, checks, patches, accepted = blocks(reply)
    if accepted:
        if not review:
            raise ValueError('No working solution yet. Return actual source edits')
        return Proposal({}, plan, checks, True)
    groups = defaultdict(list)
    for mode, path, a, b, body in patches:
        if re.search(r'(?m)^\s*\d+\|', body):
            raise ValueError('Omit the numeric display prefixes')
        groups[path].append((mode, a, b, body))
    updates = {}
    for path, operations in groups.items():
        p = w.safe_path(repo, path)
        raw = p.read_bytes() if p.is_file() else None
        old = raw.decode('utf-8').replace('\r\n', '\n') if raw is not None else ''
        if raw is not None and path in view.sources and old != view.sources[path]:
            raise ValueError('Read the current source before editing ' + path)
        lines = old.splitlines(keepends=True)
        edits = []
        for mode, a, b, body in operations:
            if mode in ('FILE', 'DELETE'):
                if a or b or len(operations) != 1:
                    raise ValueError('Use one whole-file operation per path')
                if mode == 'FILE':
                    if raw is not None:
                        raise ValueError('Existing files require a range: ' + path)
                    edits.append((0, 0, body))
                else:
                    if raw is None or path not in w.deletions(task) or body.strip():
                        raise ValueError('Deletion must be requested by exact path')
                    if not view.visible.get(path):
                        raise ValueError('Read the current source before editing ' + path)
                    updates[path] = None
                continue
            if raw is None or not a:
                raise ValueError('Expected an existing file and a visible line number in ' + path)
            first, last = int(a), int(b or a)
            if not 1 <= first <= last <= len(lines) or last - first > 240:
                raise ValueError(f'{path} range {first}:{last} is not fully visible. Use only numbered lines shown')
            if path not in view.sources or not set(range(first,last+1)) <= view.visible.get(path,set()):
                raise UnseenRange(path, first, last)
            if mode != 'LINES' and (b and last != first or not body.strip()):
                raise ValueError('Use exactly one anchor line per insertion')
            start = first if mode == 'AFTER' else first - 1
            end = last if mode == 'LINES' else start
            if start == len(lines) and lines and not lines[-1].endswith('\n'):
                body = '\n' + body
            edits.append((start, end, body))
        if not edits:
            continue
        boundary = len(lines) + 1
        for start, end, body in sorted(edits, reverse=True):
            if end > boundary or start == boundary:
                raise ValueError('Overlapping or ambiguous hunks in ' + path)
            lines[start:end] = [body]
            boundary = start
        data = ''.join(lines)
        if not data.strip():
            raise ValueError('Empty module. Use an explicit deletion only when requested')
        if raw and b'\r\n' in raw and b'\n' not in raw.replace(b'\r\n', b''):
            data = data.replace('\n', '\r\n')
        content = data.encode('utf8')
        try:
            compile(content, path, 'exec')
        except SyntaxError as exc:
            rows = data.splitlines()
            i = exc.lineno or 1
            detail = '\n'.join(rows[max(0,i-3):i+2])[:400]
            raise ValueError(f'{path} near resulting line {i}: {exc.msg}\n{detail}') from exc
        if content != raw:
            before = duplicate_definitions(raw)
            for name, count in duplicate_definitions(content).items():
                if count > max(1, before[name]):
                    raise ValueError('Duplicate definition of ' + name + ' in ' + path +
                                     '. Replace the existing definition instead of inserting a second copy.')
            updates[path] = content
    if not updates:
        raise ValueError('Source is unchanged')
    if all(data is not None and (repo / key).is_file() and
           ast.dump(ast.parse((repo/key).read_bytes())) == ast.dump(ast.parse(data))
           for key, data in updates.items()):
        raise ValueError('No executable source change')
    return Proposal(updates, plan, checks)


def _install(repo, key, data):
    path = w.safe_path(repo, key)
    write_file(path, data)


def write_file(path, data):
    """Replace a previously validated regular file without an intermediate partial write."""
    if data is None:
        if path.is_file():
            path.unlink()
        return
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
        os.chmod(name, mode)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def apply(repo, patch, original, *, read=None, install=None):
    """Reject stale writes and undo an incomplete transaction if an I/O error occurs."""
    read = read or w.get
    install = install or _install
    for key in patch:
        if read(repo, key) != original[key]:
            raise ValueError('Source changed outside the agent: ' + key)
    written = []
    try:
        for key, data in patch.items():
            install(repo, key, data)
            written.append(key)
    except BaseException:
        for key in reversed(written):
            install(repo, key, original[key])
        raise


def diff(original, final):
    for key, content in sorted(final.items()):
        old = (original[key] or b'').decode('utf8').splitlines(True)
        new = (content or b'').decode('utf8').splitlines(True)
        paths = ('a/'+key if original[key] is not None else '/dev/null',
                 'b/'+key if content is not None else '/dev/null')
        for line in difflib.unified_diff(old, new, *paths):
            yield line
            if not line.endswith('\n'):
                yield '\n\\ No newline at end of file\n'



def copied_block(reply):
    """Only consider a single unchanged multi-line replacement; keep the signature visible."""
    _, _, patches, _ = blocks(reply)
    if len(patches) == 1:
        mode, path, first, last, body = patches[0]
        if (mode == 'LINES' and first and last and 4 <= int(last) - int(first) <= 100
            and not re.search(r'(?m)^\s*(?:async\s+)?(?:class|def)\s+', body)):
            return path, int(first), int(last)
    return None


def repeated_region(reply, view):
    """Locate a repeated replacement on the *current* view, ignoring stale last-line numbers."""
    try:
        if not copied_block(reply):
            return None
        _, path, first, _, body = blocks(reply)[2][0]
        a = int(first)
        lines = body.splitlines()
        b = a + len(lines) - 1
        source = view.sources.get(path, '').splitlines()
        if (5 <= len(lines) <= 101 and 1 <= a <= b <= len(source)
                and set(range(a, b + 1)) <= view.visible.get(path, set())
                and lines == source[a-1:b]):
            return path, a, b
    except ValueError:
        pass
    return None


def _local_update(stmt):
    if isinstance(stmt, ast.AugAssign):
        target = stmt.target
    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
    else:
        return None
    return target.id if isinstance(target, ast.Name) else None


def _exits(fn):
    """Index unambiguous guarded exits and the statements preceding their enclosing blocks."""
    result = defaultdict(list)

    def visit(body, preceding):
        for i, stmt in enumerate(body):
            earlier = preceding + body[:i]
            if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) >= 2:
                end = stmt.body[-1]
                if isinstance(end, ast.Break) or (isinstance(end, ast.Return) and end.value is None):
                    result[ast.dump(stmt.test), type(end)].append((stmt, earlier))
            if isinstance(stmt, (ast.If, ast.For, ast.While)):
                visit(stmt.body, earlier)

    visit(fn.body, [])
    return result


def _repeat_effects(removed, prior, fn, branch, old_lines, new_lines):
    """A moved update does not authorize removing a new obligation such as resource cleanup."""
    def calls(tree, visible, exclude=None):
        return {ast.dump(n) for n in ast.walk(tree) if isinstance(n, ast.Call)
                and (not exclude or n.end_lineno < exclude.lineno or n.lineno > exclude.end_lineno)
                and n.end_lineno - n.lineno <= 12
                and all(i in visible for i in range(n.lineno, n.end_lineno+1))}

    retained = calls(prior, old_lines) & calls(fn, new_lines, branch)
    for n in removed:
        if isinstance(n, ast.Expr):
            if not isinstance(n.value, ast.Call) or not isinstance(n.value.func, ast.Name) or not n.value.args:
                return False
        if isinstance(n, ast.For) and (not isinstance(n.target, ast.Name) or n.orelse):
            return False
        if isinstance(n, ast.Call):
            if (isinstance(n.func, ast.Name) and n.func.id == 'len' and not n.keywords
                    and len(n.args) == 1 and isinstance(n.args[0], ast.Name)):
                continue
            if ast.dump(n) not in retained:
                return False
    return True


def moved_update_repair(repo, task, initial, view, span):
    """Propose a single smaller branch when an original local update has moved before its guard.

    This is a hypothesis, not a semantic equivalence. Only a previously edited, fully
    visible range can shrink. The caller must re-run the entire frozen evidence set.
    """
    path, start, end = span
    if (path not in initial.sources or path not in view.sources or
            not set(range(start, end+1)) <= view.visible.get(path, set())):
        return None
    before = initial.sources[path]
    after = view.sources[path]
    if before == after or len(after) > 600_000:
        return None
    old = shape(ast.parse(before))
    new = shape(ast.parse(after))
    candidates = []
    for name, fn in new.items():
        prior = old.get(name)
        if (not isinstance(fn, ast.FunctionDef) or not isinstance(prior, ast.FunctionDef)
                or not fn.lineno <= start <= end <= fn.end_lineno or fn.end_lineno - fn.lineno > 480
                or prior.end_lineno - prior.lineno > 480
                or fn.lineno not in view.visible[path] or prior.lineno not in initial.visible[path]
                or ast.dump(fn.args) != ast.dump(prior.args)):
            continue
        if any(isinstance(n, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.ClassDef))
               or (isinstance(n, ast.FunctionDef) and n is not fn) for n in ast.walk(fn)):
            continue
        original = _exits(prior)
        for key, hits in _exits(fn).items():
            if len(hits) != 1 or len(original.get(key, ())) != 1:
                continue
            branch, preceding = hits[0]
            previous, earlier = original[key][0]
            if (not start <= branch.lineno < branch.end_lineno <= end or branch.end_lineno-branch.lineno > 48
                    or len(previous.body) != 2 or branch.test.end_lineno != branch.lineno
                    or branch.body[0].lineno == branch.lineno or branch.body[-2].end_lineno >= branch.end_lineno
                    or not set(range(previous.lineno, previous.end_lineno+1)) <= initial.visible[path]):
                continue
            op = previous.body[0]
            var = _local_update(op)
            if not var or any(isinstance(n, (ast.Call, ast.NamedExpr, ast.Await, ast.Yield)) for n in ast.walk(op)):
                continue
            stamp = ast.dump(op)
            moved = [s for s in preceding if _local_update(s) == var and ast.dump(s) == stamp]
            if (len(moved) != 1 or not start <= moved[0].lineno <= moved[0].end_lineno < branch.lineno
                    or any(_local_update(s) == var and ast.dump(s) == stamp for s in earlier)):
                continue
            removed = [n for s in branch.body[:-1] for n in ast.walk(s)]
            if not any(_local_update(n) == var for n in removed):
                continue
            if any(isinstance(n, ast.stmt) and not isinstance(n, (ast.If, ast.For, ast.Expr, ast.Assign, ast.AugAssign))
                   or isinstance(n, (ast.Assign, ast.AugAssign)) and not _local_update(n)
                   or isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr, ast.Lambda))
                   for n in removed):
                continue
            if not _repeat_effects(removed, prior, fn, branch, initial.visible[path], view.visible[path]):
                continue
            candidates.append((branch.lineno+1, branch.end_lineno-1, moved[0].lineno))
    if len(candidates) != 1:
        return None
    first, last, moved_line = candidates[0]
    # Pass through the usual line scope, source identity, syntax and duplicate checks.
    proposal = parse(repo, f'@@LINES {path} {first}:{last}\n@@END', task, view)
    return proposal, dict(path=path, start=first, end=last, moved_line=moved_line)
