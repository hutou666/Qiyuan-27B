"""Materialize the pinned, unmodified HF checkpoint from a shared mount or a public mirror."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

LOCK = Path(__file__).with_name('qwen35.lock.json')
INFO = json.loads(LOCK.read_text('utf8'))
MS_REVISION = '9d78f631aa062786c0b6d7891ee5985cd7f4f0c4'
BASE = {
    'huggingface': INFO['source']+'/resolve/'+INFO['revision']+'/',
    'modelscope': 'https://modelscope.cn/models/Qwen/Qwen3.5-27B/resolve/'+MS_REVISION+'/',
}


def check(path, row):
    if not path.is_file() or path.stat().st_size != row['size']:
        return False
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() == row['sha256']


def stream(url, part, size, timeout):
    start = part.stat().st_size if part.exists() else 0
    if start == size:
        return
    if start > size:
        raise ValueError('Oversize partial file, move it aside before resuming')
    headers = {'Accept-Encoding':'identity'}
    if start:
        headers['Range'] = f'bytes={start}-'
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        if res.status == 206:
            content_range = res.headers.get('Content-Range','')
            if not (content_range.startswith(f'bytes {start}-') and content_range.endswith(f'/{size}')):
                raise ValueError('Content-Range mismatch')
        elif res.status == 200:
            start = 0
        else:
            raise ValueError('Unsupported HTTP status')
        with part.open('ab' if start else 'wb') as out:
            remaining = size - start
            while remaining:
                block = res.read(min(4*1024*1024, remaining))
                if not block:
                    raise OSError('Incomplete transfer')
                out.write(block)
                remaining -= len(block)
            if res.read(1):
                raise ValueError('Unexpected bytes following a weight file')


def load_one(root, name, row, source, mount, timeout):
    if Path(name).name != name or name in ('.','..') or ':' in name or '\\' in name:
        raise ValueError('Unexpected checkpoint name')
    path = root/name
    if path.exists() or path.is_symlink():
        if not check(path,row):
            raise ValueError('Existing file does not match pinned snapshot: '+name)
        state = 'existing'
    elif mount is not None:
        original = mount/name
        if not check(original,row):
            raise ValueError('Invalid or missing mounted file: '+name)
        path.symlink_to(original.resolve())
        state = 'mounted'
    elif source == 'local':
        raise ValueError('Missing file: '+name)
    else:
        part = root/'.cache'/(name+'.part')
        if part.is_symlink():
            raise ValueError('Symlink in download cache')
        for attempt in range(5):
            try:
                stream(BASE[source]+name, part, row['size'], timeout)
                break
            except OSError as exc:
                # Do not log redirected signed URLs.
                if attempt == 4:
                    raise RuntimeError('Download failed: '+name+' '+type(exc).__name__+
                                       ' '+str(getattr(exc,'code',''))) from None
                time.sleep(min(16, 2**attempt))
        if not check(part,row):
            raise ValueError('Digest mismatch, do not load '+name)
        if path.exists():
            raise ValueError('Destination changed while downloading')
        part.rename(path)
        state = 'downloaded'
    print(f'{state} {name} {row["size"]} SHA256 OK',flush=True)
    return row['size']


def stage_metadata(root, directory):
    """The managed mount may embed a different prompt template. Never rewrite it."""
    for name in ('chat_template.jinja', 'tokenizer_config.json'):
        if not check(directory/name, INFO['files'][name]):
            raise ValueError('Wrong pinned metadata: '+name)
    for name in ('chat_template.jinja', 'tokenizer_config.json'):
        p = root/name
        if p.exists() or p.is_symlink():
            if not check(p,INFO['files'][name]):
                raise ValueError('Use an unmodified checkpoint view: '+name)
            continue
        with (directory/name).open('rb') as src, p.open('xb') as dst:
            shutil.copyfileobj(src,dst)
        if not check(p,INFO['files'][name]):
            raise ValueError('Failed to copy pinned metadata')


def run(root, source, mount=None, jobs=3, tokenizer_only=False, timeout=90, metadata=None):
    root = root.resolve()
    if mount is not None:
        mount = mount.resolve(strict=True)
        if mount == root or root.is_relative_to(mount):
            raise ValueError('Use a separate checkpoint view or --source local')
    if metadata is not None and mount is None:
        raise ValueError('--metadata-dir requires --mount')
    if source == 'local' and mount is None:
        if not root.is_dir():
            raise ValueError('No checkpoint directory')
    else:
        root.mkdir(exist_ok=True, parents=True)
    if not 1 <= jobs <= 8:
        raise ValueError('Use between 1 and 8 workers')
    files = {name:m for name,m in INFO['files'].items() if not tokenizer_only or not name.endswith('.safetensors')}
    unknown = [p.name for p in root.iterdir() if p.name not in INFO['files'] and p.name != '.cache']
    if unknown:
        raise ValueError('Unexpected files in checkpoint view: '+', '.join(unknown[:5]))
    if metadata is not None:
        stage_metadata(root,metadata.resolve(strict=True))
    if source != 'local' and mount is None:
        cache = root/'.cache'
        if cache.is_symlink():
            raise ValueError('A project-owned download cache is required')
        cache.mkdir(exist_ok=True)
        remaining = sum(max(0,row['size']-((cache/(name+'.part')).stat().st_size if (cache/(name+'.part')).is_file() else 0))
                        for name,row in files.items() if not (root/name).exists())
        if shutil.disk_usage(root).free < remaining+1024**3:
            raise ValueError('Not enough disk space for the checkpoint and 1 GiB reserve')
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        tasks = [pool.submit(load_one,root,name,row,source,mount,timeout)
                 for name,row in sorted(files.items(),key=lambda x:x[1]['size'])]
        try:
            total = sum(t.result() for t in concurrent.futures.as_completed(tasks))
        except BaseException:
            for t in tasks:
                t.cancel()
            raise
    report = dict(revision=INFO['revision'], source='shared' if mount else source,
                  pinned_metadata=sorted(k for k in files if mount and not (root/k).is_symlink()),
                  verified_files=len(files), verified_bytes=total, tokenizer_only=tokenizer_only,
                  manifest=hashlib.sha256(LOCK.read_bytes()).hexdigest())
    print(json.dumps(report,sort_keys=True))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--source', choices=['local',*BASE], default='local')
    group.add_argument('--mount', type=Path)
    parser.add_argument('--metadata-dir', type=Path, help='Pinned chat template and tokenizer config to use with the read-only mount')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--tokenizer-only', action='store_true')
    options = parser.parse_args()
    try:
        run(options.path, options.source, options.mount, options.jobs, options.tokenizer_only,
            metadata=options.metadata_dir)
    except (ValueError, OSError, RuntimeError) as exc:
        print('Checkpoint failed: '+str(exc),file=sys.stderr)
        raise SystemExit(2)
