"""Pinned NVIDIA source inputs. Works both online and with a pre-staged snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'deploy/engine.lock.json').read_text('utf8'))
ASSETS = {
    'cutlass.tar.gz': ('https://github.com/NVIDIA/cutlass/archive/087c84df83d254b5fb295a7a408f1a1d554085cf.tar.gz',
                       '99340f7a8c87f5295b91aecf8295df6693ad954807672c3869a7fb3d0084f709'),
    'json.tar.xz': ('https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz',
                    '42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa'),
    'xmake-src.tar.gz': (LOCK['xmake']['url'], LOCK['xmake']['sha256']),
    'fa.tar.gz': ('https://codeload.github.com/Dao-AILab/flash-attention/tar.gz/060c9188beec3a8b62b33a3bfa6d5d2d44975fab',
                  '64391cfec73fc5a25932b2c0c2fb3b4d9f97af001164e5220af21049fc17e04e'),
    'fa-cutlass.tar.gz': ('https://codeload.github.com/NVIDIA/cutlass/tar.gz/dc4817921edda44a549197ff3a9dcf5df0636e7b',
                          'f2a3a9df5e6f010c8b02716aa2644a6f071827fafa606fac5f5241cab6a1ab56'),
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validate(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError('Missing or invalid source asset: '+path.name)


def fetch(cache, offline):
    cache.mkdir(exist_ok=True, parents=True)
    for name, (url, sha) in ASSETS.items():
        path = cache / name
        if not path.exists() and not offline:
            stage = path.with_suffix('.part')
            with urllib.request.urlopen(url, timeout=180) as conn, stage.open('wb') as f:
                shutil.copyfileobj(conn, f)
            validate(stage, sha)
            stage.replace(path)
        validate(path, sha)


def unpack(path, target, marker, *, select=None):
    """Validate each path. Never unpack archive links, devices or ownership fields."""
    checksum = digest(path)
    if target.exists():
        if not marker.is_file() or marker.read_text('ascii').strip() != checksum:
            raise ValueError('Use a clean extraction directory for '+target.name)
        return
    # Windows indexers may keep a directory handle. Only the receipt marks a complete extraction.
    tmp = target if os.name == 'nt' else target.with_name(target.name+'.staging')
    tmp.mkdir(parents=True, exist_ok=False)
    with tarfile.open(path) as archive:
        seen = set()
        for m in archive:
            if not m.isfile():
                continue
            if '\\' in m.name or ':' in m.name or m.name.startswith('/') or '..' in Path(m.name).parts:
                raise ValueError('Invalid source member')
            items = Path(m.name).parts
            if select is not None:
                items = items[1:]
                if select and items[:1] != (select,):
                    continue
            if not items:
                continue
            out = tmp.joinpath(*items)
            if out in seen or not out.resolve().is_relative_to(tmp.resolve()):
                raise ValueError('Invalid or duplicate source path')
            seen.add(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(m) as f, out.open('xb') as w:
                shutil.copyfileobj(f, w)
            out.chmod(0o755 if m.mode & 0o111 else 0o644)
    if not seen:
        raise ValueError('No source extracted from '+path.name)
    if tmp != target:
        tmp.rename(target)
    marker.write_text(checksum+'\n', encoding='ascii')


def cuda_profile(directory, output):
    """Keep the upstream LM API set and select native CUDA attention providers."""
    profile = json.loads((directory / 'infiniops_ops_nvidia_infinilm.json').read_text('utf8'))
    dense = json.loads((directory / 'infiniops_ops_nvidia_dense_sampling_torch_free_no_marlin.json').read_text('utf8'))
    for k in ('flash_attn_with_kvcache', 'flash_attn_varlen_func'):
        if profile[k] != {'public_api_only': True} or dense[k] != {'implementations':[0]}:
            raise ValueError('Review changed NVIDIA attention provider')
        profile[k] = dense[k]
    output.write_text(json.dumps(profile, indent=2, sort_keys=True), encoding='ascii', newline='\n')


def prepare(cache, dest, rev, offline=False):
    if rev != LOCK['trees']['.']:
        raise ValueError('Inconsistent engine pin')
    dest.mkdir(exist_ok=True, parents=True)
    fetch(cache, offline)
    # The 3.1.3 binary bundle requires a newer glibc than the Ubuntu 24.04 image.
    unpack(cache / 'xmake-src.tar.gz', dest / 'xmake-src', dest / 'xmake-src.receipt', select='')
    src = dest / 'InfiniLM'
    asset = cache / 'infini-src.tar.gz'
    if asset.is_file():
        validate(asset, LOCK['snapshot']['sha256'])
        unpack(asset, src, dest / 'InfiniLM.receipt')
    else:
        if offline:
            raise ValueError('An offline build needs infini-src.tar.gz')

        def git(*args):
            return subprocess.check_output(['git', '-C', str(src), *args], text=True).strip()
        if not src.exists():
            src.mkdir()
            git('init', '-q')
            git('fetch', '--depth', '1', 'https://github.com/InfiniTensor/InfiniLM.git', rev)
            git('switch', '--detach', 'FETCH_HEAD')
        if git('rev-parse', 'HEAD') != rev:
            raise ValueError('Wrong InfiniLM checkout')
        git('submodule', 'update', '--init', '--depth', '1')
        git('-C', 'third_party/InfiniCore', 'submodule', 'update', '--init', '--depth', '1')
        for name, ref in LOCK['trees'].items():
            if git('-C', name, 'rev-parse', 'HEAD') != ref:
                raise ValueError('Submodule revision mismatch for '+name)
            if git('-C', name, 'status', '--porcelain', '--untracked-files=no'):
                raise ValueError('Uncommitted upstream changes in '+name)
    for archive, folder, select in [('cutlass.tar.gz', 'cutlass', 'include'), ('json.tar.xz', 'json', ''),
                                    ('fa.tar.gz', 'fa', ''), ('fa-cutlass.tar.gz', 'fa-cutlass', '')]:
        unpack(cache / archive, dest / folder, dest / (folder+'.receipt'), select=select)
    cuda_profile(src/'third_party/InfiniCore/submodules/InfiniOps/scripts/configs',dest/'ops.json')
    for required in ['cutlass/include/cutlass/cutlass.h', 'json/CMakeLists.txt', 'xmake-src/configure',
                     'fa/csrc/flash_attn/src/flash.h','fa-cutlass/include/cutlass/cutlass.h',
                     'InfiniLM/third_party/json/single_include/nlohmann/json.hpp',
                     'InfiniLM/third_party/spdlog/include/spdlog/spdlog.h',
                     'InfiniLM/python/infinilm/server/inference_server.py',
                     *['InfiniLM/third_party/InfiniCore/submodules/'+n+'/CMakeLists.txt'
                       for n in ('InfiniRT', 'InfiniOps', 'InfiniCCL')]]:
        if not (dest / required).is_file():
            raise ValueError('Required file missing after extraction: '+required)
    (dest / 'engine-submodules.json').write_text(json.dumps(LOCK['trees'], sort_keys=True, indent=2)+'\n', encoding='ascii')
    print('NVIDIA sources and build tools verified for '+rev)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--dest', type=Path, default=ROOT/'.cloud')
    p.add_argument('--rev', required=True)
    p.add_argument('--offline', action='store_true')
    a = p.parse_args()
    try:
        prepare(a.cache.resolve(), a.dest.resolve(), a.rev, a.offline)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print('Engine setup failed: '+str(exc), file=sys.stderr)
        raise SystemExit(2)
