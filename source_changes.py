"""Copy only submitted text source changes from a disposable general-language worktree."""
from __future__ import annotations
from pathlib import Path, PurePosixPath
import os
import re
import shlex

from focus_edit import apply, diff, write_file
from workflow import IGNORE, protected, sha


EXTENSIONS = set((
    '.py .pyi .js .mjs .cjs .jsx .ts .tsx .java .go .rs .cpp .c .cc .cxx .h .hpp .hh .hxx .swift '
    '.kt .rb .php .sh .cs .vue .scala .dart .lua .f .f90 .cmake .css .scss .html .xml .sql .cu .cuh '
    '.json .toml .cfg .yaml .yml .proto .svelte .m .mm .gradle .rs .mod .sum .csproj').split())
NAMES = {'CMakeLists.txt','Makefile','Dockerfile','Cargo.lock','Gemfile','Rakefile','go.mod','go.sum'}
SKIP = IGNORE | {'coverage','bin-release','target','.build','.gradle','__tests__','out','coverage-reports'}


def allowed(name):
    parts = name.split('/')
    leaf = parts[-1]
    return bool(len(name) <= 300 and not set(parts) & SKIP and not protected(name)
                and all(p and not p.startswith('.') and not re.search(r'[\\:\0-\x1f]',p) for p in parts)
                and not re.search(r'(?i)(?:^test[_-]|(?:^|[._-])(?:test|spec)s?[._-])',leaf)
                and (PurePosixPath(name).suffix.lower() in EXTENSIONS or leaf in NAMES))


def safe_file(repo, key):
    path = repo/key
    if (not allowed(key) or path.resolve()!=path or not path.is_relative_to(repo) or path.is_symlink()
        or (path.exists() and (not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>2**21))):
        raise ValueError('Unusable source: '+key)
    return path


def content(repo, key):
    p = safe_file(repo,key)
    if not p.is_file():
        return None
    b = p.read_bytes()
    if b'\0' in b:
        raise ValueError('Binary output: '+key)
    b.decode('utf8')
    return b


def commit(repo, work, old, new, output, log):
    patch, before = {}, {}
    for name in sorted(set(old) | set(new)):
        if old.get(name)==new.get(name):
            continue
        if not allowed(name):
            log('ignored',file=name,reason='not editable source')
            continue
        base = content(repo,name)
        revised = content(work,name)
        if (sha(base) if base is not None else None)!=old.get(name):
            raise ValueError('Repository changed outside this job: '+name)
        if (sha(revised) if revised is not None else None)!=new.get(name):
            raise ValueError('Unstable new content: '+name)
        patch[name], before[name] = revised, base
    if len(patch)>80:
        raise ValueError('Too many changes to apply in one transaction')
    def install(root,key,data):
        write_file(safe_file(root,key),data)
    apply(repo,patch,before,read=content,install=install)
    (output/'changes.diff').write_text(''.join(diff(before,patch)),encoding='utf8',newline='\n')
    return {p:sha(v) if v is not None else None for p,v in patch.items()}


def command_line(command):
    # Reuse the test launcher's child isolation when available. The command is
    # one argv item, not interpolated into a separate shell command.
    python = os.environ.get('QY_TASK_PYTHON')
    if not python or os.name!='posix':
        return command
    entry = "import os,sys;os.execv('/bin/bash',['bash','-c',sys.argv[1]])"
    return 'exec ' + shlex.join([python,'-I','-B','-c',entry,command])


def overview(repo, task, files, cap=5400):
    """Supply short relevant source files before spending model calls on shell exploration."""
    words = set(re.findall('[A-Za-z0-9_]{3,}',task.lower()))
    scored = []
    for k in files:
        if not allowed(k) or not (repo/k).is_file():
            continue
        p = Path(k)
        score = 120*(p.name in task) + 18*(p.stem.lower() in words) + 12*(p.name in NAMES)
        score += 2*len(set(re.findall('[a-z0-9]+', k.lower())) & words)
        scored.append((-score,len(k),k))
    best = [v[-1] for v in sorted(scored)]
    lines = ['Repository paths: '+', '.join(best[:36])[:960]]
    for n in best[:12]:
        if (repo/n).stat().st_size>min(cap,3100):
            continue
        try:
            text = content(repo,n).decode('utf8')
        except (ValueError,OSError):
            continue
        lines.append(f'--- {n}\n{text}')
        cap -= len(text)+len(n)+6
    return '\n'.join(lines)
