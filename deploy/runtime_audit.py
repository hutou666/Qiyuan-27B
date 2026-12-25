"""Verify active dependencies and the installed InfiniLM binaries in the actual serving interpreter."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent
WHEEL_SHA = '8d226ae3cd9bc730955e9cb3d7e310009ec1210b41b35fa27f694bd3836b8d10'


def check(lock, lookup=metadata.distribution):
    pending = deque()
    for line in lock.read_text('utf8').splitlines():
        if line.strip() and not line.startswith('#'):
            pending.append(('lock', Requirement(line)))
    pending.append(('deployment', Requirement('InfiniLM[server]==0.1.0')))
    seen, active, tests = set(), {}, []
    errors = []
    while pending:
        source, req = pending.popleft()
        key = canonicalize_name(req.name)
        try:
            package = lookup(key)
        except metadata.PackageNotFoundError:
            errors.append(f'{source} requires {req}, not installed')
            continue
        version = package.version
        if req.url or not req.specifier.contains(version, prereleases=True):
            errors.append(f'{source} requires {req}, installed {version}')
        active[key] = version
        tests.append((source, str(req), version))
        for extra in sorted(req.extras | {''}):
            if (key, extra) in seen:
                continue
            seen.add((key, extra))
            for entry in package.requires or []:
                child = Requirement(entry)
                if not child.marker or child.marker.evaluate({'extra': extra}):
                    # A base dependency can also match the server extra. Count that edge only once.
                    pending.append((key, child))
    if errors:
        raise RuntimeError('Active dependency check failed:\n' + '\n'.join(sorted(set(errors))))
    return dict(versions=dict(sorted(active.items())), checked=len(set(tests)),
                edges=sorted(set(tests)))


def verify_wheel(archive, installed):
    with archive.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != WHEEL_SHA:
            raise ValueError('Unexpected InfiniLM snapshot')
    files = {}
    extension = '_infinilm.cpython-312-x86_64-linux-gnu.so'
    with ZipFile(archive) as wheel:
        for name in wheel.namelist():
            if (not name.startswith('infinilm/') and name != extension) or name.endswith('/'):
                continue
            path = installed.parent / name
            if not path.resolve().is_relative_to(installed.parent if name == extension else installed) or path.is_symlink():
                raise ValueError('Invalid installed file ' + name)
            with path.open('rb') as f:
                got = hashlib.file_digest(f, 'sha256').hexdigest()
            with wheel.open(name) as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != got:
                    raise ValueError('Unexpected installed content: ' + name)
            files[name] = got
    for name in ('infinirt', 'infiniops', 'infiniccl', 'infinilm_runtime'):
        if 'infinilm/_lib/lib' + name + '.so' not in files:
            raise ValueError('Incomplete runtime library snapshot')
    actual = {p.relative_to(installed.parent).as_posix() for p in installed.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts}
    if actual | {extension} != set(files) or not (installed.parent / extension).is_file():
        raise ValueError('Extra or missing InfiniLM package files')
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check(ROOT/'linux-py312.lock')
    for module, dist in [('numpy', 'numpy'), ('dill', 'dill'), ('transformers', 'transformers'),
                         ('tokenizers', 'tokenizers'), ('pytest', 'pytest')]:
        if importlib.import_module(module).__version__ != result['versions'][dist]:
            raise RuntimeError('Actual import is shadowed: ' + dist)
    import torch
    import infinilm
    package = Path(infinilm.__file__).resolve().parent
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError('InfiniLM was not loaded from the project environment')
    result['base'] = dict(python=sys.version.split()[0], torch=torch.__version__,
                          abi=int(torch._C._GLIBCXX_USE_CXX11_ABI), cuda=torch.version.cuda)
    if args.snapshot:
        if result['base']['cuda'] != '12.8' or result['base']['abi'] != 1:
            raise ValueError('Use a matching ABI 1, CUDA 12.8 base, or rebuild with --build-core')
        files = verify_wheel(args.snapshot, package)
        result.update(snapshot=WHEEL_SHA, package_files=files)
        print('Installed wheel verified:', len(files), 'files')
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n', encoding='utf8')
    print('Runtime checks passed:', len(result['versions']), 'packages,', result['checked'],
          'requirements;', result['base'])


if __name__ == '__main__':
    main()
