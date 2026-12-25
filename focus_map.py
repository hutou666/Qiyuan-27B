"""Extract a bounded, editable source view and a task-specific public test selection.

No project code is imported during indexing. All addresses refer to the original
source for this particular attempt, even when several hunks affect one file.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import PurePosixPath
import hashlib
import re

from repository_map import FN, bindings, functions, module_name, target, terms
from workflow import code_files, protected

GENERIC = set("path cli name args kwargs data file files result value values output options main "
              "type source method code test key keys end mode error string str bytes True False "
              "int bool list dict max min class function command add default new get set from "
              "iter iterator read write call len many map remove has make as object self".split())
DOTTED = re.compile(r'\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b', re.ASCII)
DEF = re.compile(r'(?m)^[ \t]*(?:async\s+)?(?:class|def)\s+([a-zA-Z_]\w*)')
TOKEN = re.compile(r'\b[A-Za-z_]\w*\b', re.ASCII)


def parts(value):
    return {k.lower() for k in re.split(r'[^a-zA-Z0-9]|(?<=[a-z])(?=[A-Z])', value)
            if len(k) >= 3 and k.lower() not in GENERIC}


def intervals(ids):
    result = []
    for i in sorted(ids):
        if result and result[-1][1] == i - 1:
            result[-1][1] = i
        else:
            result.append([i, i])
    return result


def begin(node):
    return min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])


def cli_paths(task, files):
    result = []
    for dotted in re.findall(r'\bpython(?:3(?:\.\d+)?)?\s+-m\s+([\w.]+)', task, re.ASCII):
        stub = dotted.rstrip('.').replace('.', '/')
        for base in ('', 'src/'):
            path = base + stub
            if path + '/__init__.py' in files:
                result.append(path + '/__main__.py')
            elif path + '.py' in files:
                result.append(path + '.py')
    return list(dict.fromkeys(result))


class Index:
    def __init__(self, repo, task):
        self.repo = repo
        self.files = code_files(repo)
        self.task = task
        self.refs = set(DOTTED.findall(task))
        self.roots = {r.split('.')[0] for r in self.refs if r[0].islower()}
        self.names = {x for x in terms(task) if len(x) > 1}
        self.api = set(re.findall(r'\b([A-Za-z_]\w*)\s*\(', task, re.ASCII))
        self.stems = parts(' '.join(self.names))
        self.commands = cli_paths(task, self.files)
        self.cli_sources = set()
        cli_task = re.search(r'命令行|\bcli\b|command[- ]line|(?<!\w)--[a-z][\w-]+', task, re.I | re.ASCII)
        flags = set(re.findall(r'(?<!\w)--[a-z][\w-]+', task, re.I | re.ASCII))
        self.catalog = {}
        self.tests = []
        for path, file in self.files.items():
            if file.suffix not in ('.py', '.pyi'):
                continue
            if protected(path):
                if file.name.startswith(('test_', 'tests_')) or file.name.endswith('_test.py') or file.name in ('tests.py', 'test.py'):
                    self.tests.append(path)
                continue
            src = file.read_text('utf8', errors='replace')
            mod = module_name(path)
            names = set(DEF.findall(src))
            words = set(TOKEN.findall(src))
            strong = (path in task or path in self.commands)
            depth = mod.count('.') + 1 if mod and any(r == mod or r.startswith(mod + '.') for r in self.refs) else 0
            hit = names & self.names
            stem = file.stem.lstrip('_')
            # Avoid a single common parameter pulling in dozens of near-unrelated modules.
            rank = (800 * strong + (130 + 65 * depth if depth else 0)
                    + 52 * (stem in self.names) + 16 * len(hit) + 42 * len(hit - GENERIC)
                    + 35 * len(self.api & names) + 12 * len(parts(stem) & self.stems)
                    + 2 * min(20, len(words & self.names)) + min(12, len(words & self.api))
                    - 20 * (file.suffix == '.pyi' and not strong)
                    - 110 * bool({'doc', 'docs', 'examples', 'benchmarks', 'vendor', 'venv', 'site-packages'} &
                                 set(PurePosixPath(path).parts) and not strong))
            if file.name == '__init__.py' and mod in self.names:
                rank += 42
            if cli_task and re.search(r'\.(?:add_argument|add_option|option|argument)\s*\(', src):
                # Locate parsers by how they register flags rather than by file name.
                rank += 155 + 75 * min(3, sum(f in src for f in flags))
                self.cli_sources.add(path)
            self.catalog[path] = (rank, -len(src))
        self.order = sorted(self.catalog, key=lambda k: (-self.catalog[k][0], -self.catalog[k][1], k))
        self.selected = self._select_tests()

    def _select_tests(self):
        """Keep the same paths for baseline and every candidate. Never use external tests."""
        sizes = {p: self.files[p].stat().st_size for p in self.tests}
        if len(sizes) <= 5 and sum(sizes.values()) < 110000:
            return []
        modules = [module_name(p) for p in self.order[:3]]
        leading = {m.rpartition('.')[2].strip('_').lower() for m in modules[:2]}
        choices = []
        for path in self.tests:
            file = self.files[path]
            if file.stat().st_size > 400000 or any(c in path for c in (':', '\n', '\r')):
                continue
            src = file.read_text('utf8', errors='replace')
            words = set(TOKEN.findall(src))
            stem = file.stem.removeprefix('test_').removeprefix('tests_').removesuffix('_test').lower()
            score = (65 * (stem in leading - self.roots) + 30 * (stem in ((self.names | self.stems) - self.roots))
                     + 15 * len(parts(stem) & self.stems)
                     + sum((125 if not i else 10) for i, m in enumerate(modules) if m and '.' in m and m in src)
                     + 6 * len((words & self.names) - GENERIC) + 12 * len(words & self.api))
            choices.append((score, -sizes[path], path))
        ranking = sorted(choices, key=lambda t: (-t[0], -t[1], t[2]))
        if not ranking:
            return []
        return [path for value, _, path in ranking[:3] if value >= max(1, ranking[0][0] * .58)] or [ranking[0][2]]


class View:
    def __init__(self, index, extra=(), changed=(), limit=11800, *, original=None):
        self.sources, self.visible = {}, defaultdict(set)
        self.commands = index.commands
        self.edges = []
        self.spans = []
        self.index = index
        anchors = defaultdict(list)
        for item in extra:
            path, _, span = item.partition(':')
            number, _, end = span.partition(':')
            if path in index.catalog:
                first = max(1,int(number)) if number.isdigit() else 1
                last = max(first,int(end)) if end.isdigit() else None
                anchors[path].append((first,last))
        self.requests = dict(anchors)
        self.order = list(dict.fromkeys([*anchors, *sorted(changed), *index.order]))
        names, refs, stems = index.names, index.refs, index.stems
        candidates, links = [], defaultdict(set)
        ranks = {}
        definitions = defaultdict(list)
        lines = {}
        def offer(score, key, first, last):
            if first <= last:
                candidates.append((score, key, first, last))
        for rank, path in enumerate(self.order[:16]):
            f = index.repo / path
            if not f.is_file() or f.is_symlink():
                continue
            src = f.read_text('utf8', errors='replace')
            self.sources[path] = src
            rows = lines[path] = src.splitlines()
            mod = module_name(path)
            priority = max(0, 47 - 12 * rank)
            if path in changed and original is not None:
                old = (original.get(path) or b'').decode('utf8', 'replace').splitlines()
                for tag, _, _, a, b in SequenceMatcher(None, old, rows).get_opcodes():
                    if tag != 'equal':
                        offer(550, path, max(1, a-3), min(len(rows), b+5))
            if not rows:
                continue
            for start, end in anchors.get(path, ()):
                i = min(len(rows), start)
                if end is not None and start <= len(rows):
                    offer(1000, path, start, min(end,len(rows)))
                # Even a request too large for one window should show its anchor.
                offer(760, path, max(1,i-2), min(len(rows),i+2))
                offer(1010, path, i, i)
                offer(710, path, max(1,i-18), min(len(rows), i+32))
            try:
                tree = ast.parse(src)
            except (ValueError, SyntaxError, RecursionError):
                offer(priority, path, 1, min(len(rows), 46))
                continue
            bindings_here = bindings(path, tree)
            named = [t.name for t in tree.body if isinstance(t, ast.ClassDef) and t.name in names - index.roots]
            requested = path in index.task or path in self.commands or path in index.cli_sources
            if path in index.cli_sources and len(src)+5*len(rows) <= 9300:
                offer(350,path,1,len(rows))
            specific = requested or any(mod and (ref == mod or ref.startswith(mod + '.')) for ref in refs)
            # A full matching implementation beats fragments in adjacent modules.
            if len(src) + 5 * len(rows) <= (8400 if rank == 0 else 5100):
                offer((185 if requested else 163 if specific or named else 85) + priority if rank == 0 or specific or named else priority,
                      path, 1, len(rows))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    weight = priority + 100 * (node.name in named)
                    offer(weight + 5, path, begin(node), node.body[0].lineno - 1)
                    if node.name in named:
                        offer(weight - 10, path, begin(node), node.end_lineno)
                    for member in node.body:
                        if isinstance(member, (ast.Assign, ast.AnnAssign)):
                            offer(weight - 18, path, member.lineno, member.end_lineno)
                if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.If, ast.Expr)):
                    chunk = '\n'.join(rows[node.lineno - 1:node.end_lineno])
                    hits = set(TOKEN.findall(chunk)) & names
                    weight = (priority + 8 * min(len(hits), 5) + 42 * ('__all__' in chunk)
                              + 58 * (requested and isinstance(node, (ast.Import, ast.ImportFrom)))
                              + 55 * (specific and isinstance(node, ast.ImportFrom) and bool(hits))
                              + 80 * (path in self.commands and '__name__' in chunk)
                              - 32 * (isinstance(node, ast.Expr) and not hits))
                    if node.end_lineno - node.lineno <= 30 or '__all__' in chunk or weight >= 100:
                        offer(weight, path, node.lineno, node.end_lineno)
            for qualified, node in functions(tree):
                full = mod + '.' + qualified
                owner = qualified.rpartition('.')[0]
                if path in index.cli_sources and (node.name in ('main','cli') or
                        any(isinstance(c,ast.Attribute) and c.attr in ('add_argument','add_option','parse_args')
                            for c in ast.walk(node))):
                    offer(330,path,begin(node),node.end_lineno)
                for start, end in anchors.get(path, ()):
                    first, last = begin(node),node.end_lineno
                    if first <= start <= last:
                        offer(810,path,first,last)
                    elif end is not None and start <= first <= end:
                        # For oversized intervals, prefer high-signal complete definitions.
                        offer(675 + 30*(node.name in names),path,first,last)
                direct = node.name in names and not (node.name in index.roots and node.name not in index.api)
                member = owner in named
                weight = (priority + 105 * direct + 80 * (node.name in index.api)
                          + 105 * (full in refs or qualified in refs)
                          + 32 * len(parts(node.name) & stems)
                          + 48 * member + 34 * (member and node.name == '__init__')
                          + 50 * (path in self.commands and node.name == 'main'))
                if not direct and not member and (rank >= 3 or not (parts(node.name) & stems)):
                    weight -= 42
                if rank >= 3 and full not in refs and qualified not in refs and not member:
                    weight -= 52
                definitions[full].append((path, node))
                ranks[full] = max(ranks.get(full, 0), weight)
                for call in ast.walk(node):
                    if isinstance(call, ast.Call):
                        dest = target(call, bindings_here)
                        if (owner and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                            and call.func.value.id in ('self', 'cls')):
                            dest = mod + '.' + owner + '.' + call.func.attr
                        if dest and dest != full:
                            links[full].add(dest)
        for origin in sorted(ranks, key=lambda k: -ranks[k]):
            for dest in sorted(links[origin]):
                if dest in ranks and max(ranks[origin], ranks[dest]) >= 110:
                    self.edges.append(origin + ' -> ' + dest)
                    ranks[dest] = max(ranks[dest], min(92, ranks[origin] - 45))
                    ranks[origin] = max(ranks[origin], min(60, ranks[dest] - 68))
        for name, nodes in definitions.items():
            for path, node in nodes:
                first, last = begin(node), node.end_lineno
                score = ranks[name]
                if score >= 105 or last-first < 58:
                    offer(score, path, first, last)
                elif score >= 52:
                    offer(score, path, first, min(last, first+5))
                    for i in range(first,last+1):
                        if set(TOKEN.findall(lines[path][i-1])) & (names-GENERIC-index.roots):
                            offer(score+10, path, max(first, i-3), min(last, i+4))
                if score >= 115 and last-first >= 2:
                    self.spans.append((score, path, name, first, last))
                if score >= 70:
                    offer(score - 1, path, first, min(last, max(first + 2, node.body[0].lineno)))
                    offer(score - 5, path, max(first, last - 4), last)
                    for i in range(first, last + 1):
                        if (set(TOKEN.findall(lines[path][i-1])) & (names - GENERIC)):
                            offer(score - 2, path, max(first, i - 4), min(last, i + 6))
        # Explicit requests from several files must survive the same transport as one.
        # Reserve headings, then allocate requested spans before opportunistic context.
        budget = limit - (max(100,sum(len(p)+32 for p in anchors)) if anchors else 500)
        required = defaultdict(set)
        for score, path, first, last in sorted(candidates, key=lambda q: -q[0]):
            if (score < 34 or (last - first >= 500 and score < 700) or last-first > limit//3
                    or budget < 4 or (score < 90 and budget <= limit * .37)):
                continue
            new = set(range(first, last+1)) - self.visible[path]
            amount = sum(len(lines[path][i-1]) + (len(str(i))+2 if anchors else 6) for i in new)
            if amount > budget or (score < 45 and amount > 2600 and self.visible[path]):
                continue
            self.visible[path].update(new)
            if score>=750 and path in anchors:
                required[path].update(new)
            budget -= amount
        header = ['Source paths by relevance: ' + ', '.join(self.order[:10])[:410]]
        if index.commands:
            header.append('CLI: ' + ', '.join(index.commands))
        if self.edges:
            header.append('Calls: ' + '; '.join(self.edges[:5])[:360])
        ends = [f'{name} {a}:{b}' for _, p, name, a, b in sorted(self.spans, reverse=True)
                if a in self.visible[p] and b in self.visible[p]]
        if ends:
            header.append('Method ranges (inclusive): ' + '; '.join(ends[:6])[:340])
        def section(path,ids):
            chunk=[]
            if path not in lines or not ids:
                return chunk
            chunk.append(f'--- {path} ({len(lines[path])} lines)')
            prev = 0
            for i in sorted(ids):
                if i > prev+1:
                    chunk.append('...')
                chunk.append(f'{i}|{lines[path][i-1]}')
                prev = i
            if prev != len(lines[path]):
                chunk.append('...')
            return chunk
        if required:
            # Include an anchor's nearest complete function when chosen. A long licence
            # or an unrelated caller must not push a second requested path out at fitting.
            ordered=[]
            for path in anchors:
                if len(anchors)>1 and required[path] and all(b for _,b in anchors[path]):
                    self.visible[path]=required[path]
                ordered.extend(section(path,self.visible[path]))
            header=ordered+header
        for path in self.order:
            if not required or path not in anchors:
                header.extend(section(path,self.visible[path]))
        self.text = '\n'.join(header)
        if len(self.text)>limit and (anchors or index.cli_sources):
            # File labels and omission markers also consume space. Keep authority in sync.
            shown = visible_prefix(self, self.text, limit)
            self.text, self.visible = shown.text, shown.visible
        self.digest = hashlib.sha256(self.text.encode()).hexdigest()

    def report(self):
        result = dict(files=[p for p in self.order if self.visible[p]], calls=self.edges[:12],
                    ranges={p: intervals(self.visible[p]) for p in self.order if self.visible[p]},
                    cli=self.commands, chars=len(self.text), sha256=self.digest)
        if self.requests:
            result['requests'] = self.requests
        return result



def visible_prefix(view, source, keep):
    """Intersect the edit authority with what survived tokenizer fitting."""
    from copy import copy
    if keep >= len(source):
        return view
    result = copy(view)
    result.text = source[:max(0, keep)].rpartition('\n')[0]
    result.digest = hashlib.sha256(result.text.encode()).hexdigest()
    result.visible = defaultdict(set)
    path = None
    for line in result.text.split('\n'):
        if line.startswith('--- '):
            path = line[4:].rsplit(' (', 1)[0]
            continue
        number, sep, body = line.partition('|')
        if not sep or path not in view.visible:
            continue
        if number.isdigit() and int(number) in view.visible[path]:
            result.visible[path].add(int(number))
        elif number.count(':') == 1 and body.strip() == '<REIMPLEMENT HERE>':
            first, last = number.split(':')
            if first.isdigit() and last.isdigit():
                result.visible[path].update(i for i in view.visible[path] if int(first) <= i <= int(last))
    return result


def mask_unchanged(view, span):
    """After an exact copy, try synthesis from the contract and surrounding code.

    Only a range that was already shown in full can be elided. A new submission
    must commit that entire range, never a guessed subrange of omitted lines.
    """
    path, start, end = span
    if not set(range(start, end+1)) <= view.visible.get(path, set()):
        return view.text, False
    active, result = False, []
    for line in view.text.split('\n'):
        if line.startswith('--- '):
            active = line.startswith('--- ' + path + ' (')
        number, sep, _ = line.partition('|')
        if active and sep and number.isdigit() and start <= int(number) <= end:
            if int(number) == start:
                boundary = view.sources[path].splitlines()[start-1]
                pad = boundary[:len(boundary) - len(boundary.lstrip())]
                result.append(f'{start}:{end}|{pad}<REIMPLEMENT HERE>')
            continue
        result.append(line)
    return '\n'.join(result), True
