"""Competition entry point with an isolated Python workflow and a general mini-SWE-agent fallback."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def inventory(repo, excluded):
    """Hash tracked and non-ignored files. Also support repositories without Git metadata."""
    if (repo / ".git").exists():
        files = subprocess.check_output(
            ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        )
        names = [os.fsdecode(name) for name in files.split(b"\0") if name]
    else:
        names = []
        for folder, dirs, files in os.walk(repo):
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".venv", "node_modules"}
                       and (Path(folder) / d) not in excluded]
            names.extend((Path(folder) / f).relative_to(repo).as_posix() for f in files)
    snapshot = {}
    for name in sorted(set(names)):
        path = repo / name
        if any(path == ignore or ignore in path.parents for ignore in excluded):
            continue
        # Git paths can be deleted or point into a changed, symlinked directory.
        if not path.parent.resolve().is_relative_to(repo):
            continue
        if path.is_symlink():
            snapshot[name] = "link:" + os.readlink(path)
        elif path.is_file():
            with path.open("rb") as stream:
                snapshot[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return snapshot


def run(args, log):
    from general import run as run_general
    return run_general(args, log, inventory)


def auto_strategy(repo,task):
    """Route by repository sources and explicit path requests without per-task code changes."""
    import re
    from workflow import protected, IGNORE
    foreign={'.js','.mjs','.cjs','.jsx','.ts','.tsx','.java','.go','.rs','.cpp','.c','.cc','.cxx','.h','.hpp','.swift','.kt','.rb','.php','.sh','.cs','.vue','.scala','.dart','.lua'}
    python=False;other=False
    for folder,dirs,files in os.walk(repo):
        dirs[:]=[n for n in dirs if n not in IGNORE and n not in {'vendor','venv','site-packages'} and not n.startswith('.') and not (Path(folder)/n).is_symlink()]
        for name in files:
            ext=Path(name).suffix.lower()
            if ext not in foreign|{'.py','.pyi'}:continue
            path=Path(folder)/name
            if path.is_symlink() or protected(path.relative_to(repo).as_posix()):continue
            if ext in foreign:other=True
            elif name!='setup.py':python=True
    explicit=set(re.findall(r'\b[\w-]+(\.[a-zA-Z]+)\b',task,re.ASCII))
    if other and (not python or explicit&foreign):return 'mini'
    if python or re.search(r'python|\.pyi?\b',task,re.I):return 'focused'
    return 'mini'


def main(argv=None, *, backend=None, runner=None, prelude=''):
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-path", type=Path, required=True)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    started = time.monotonic()
    with (args.output_dir / "agent.log").open("a", encoding="utf-8", buffering=1) as stream:
        def log(event, **fields):
            record = dict(time=datetime.now(timezone.utc).isoformat(), run_id=run_id, event=event, **fields)
            line = json.dumps(record, ensure_ascii=False, default=str)
            secret = os.environ.get("QY_API_KEY")
            if secret:
                line = line.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[redacted]")
            stream.write(line + "\n")
        try:
            strategy = os.getenv("QY_STRATEGY", "auto")
            args.deadline = started + int(os.getenv("QY_MAX_SECONDS", "300"))
            if backend is None and (not os.getenv("QY_MODEL_ID") or os.getenv("QY_VERIFY_MODEL","1") == "1"):
                from deploy.probe import probe
                base = os.environ.setdefault("QY_MODEL_BASE_URL", "http://127.0.0.1:" + os.getenv("QY_PORT","8000") + "/v1")
                budget = min(int(os.getenv("QY_READY_SECONDS","90")), int(args.deadline-time.monotonic()))
                if budget <= 0:
                    raise TimeoutError("No time remaining for model discovery")
                log("probe_start", timeout=budget)
                model_id = probe(base, os.getenv("QY_MODEL_ID"), budget, chat=False)
                os.environ["QY_MODEL_ID"] = model_id
                log("probe_ok", model=model_id)
            if strategy == "auto":
                if backend is None and os.getenv("QY_ISOLATED")!="1":
                    raise RuntimeError("Use an isolated disposable task runtime; see deploy/HOWTO.md")
                strategy=auto_strategy(args.repo_path.resolve(strict=True),args.task_file.read_text("utf-8-sig"))
                log("strategy",selected=strategy)
            if strategy == "mini":
                code = run(args, log)
            elif strategy == "focused":
                from focused import run as focused_run
                code = focused_run(args, log, backend, runner, prelude)
            elif strategy in ("direct", "guard", "review", "spec", "verified", "adaptive", "linked", "guided"):
                from workflow import entry
                code = entry(args, log, backend, runner, prelude, strategy)
            else:
                raise ValueError("Unknown QY_STRATEGY")
        except Exception as exc:
            log("error", type=type(exc).__name__, detail=str(exc))
            print(f"{type(exc).__name__}: see agent.log", file=sys.stderr)
            code = 2
        log("finished", exit_code=code, elapsed_seconds=round(time.monotonic() - started, 3))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
