"""Portable source, release and checkpoint checks. Requires only Python 3.11+."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MODULE = "infinilm.server.inference_server"
SCRIPTS = ("install.sh", "start_model.sh", "run_agent.sh")
REQUIRED = (*SCRIPTS, "agent.py", "workflow.py", "requirements.txt", "deploy/probe.py",
            "deploy/preflight.py", "deploy/HOWTO.md", "deploy/Dockerfile")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_key(value):
    p = PurePosixPath(value)
    require(p.parts and not p.is_absolute() and ".." not in p.parts
            and str(p) == value and "\\" not in value and ":" not in value,
            "Invalid relative file name")
    return p


def package(root, require_manifest=False):
    root = root.resolve(strict=True)
    checksums = root / "SHA256SUMS"
    names = set(REQUIRED)
    if checksums.is_file():
        listed = set()
        for row in checksums.read_text("utf8").splitlines():
            token, sep, name = row.partition("  ")
            require(sep and re.fullmatch("[a-f0-9]{64}", token) and name not in listed,
                    "Malformed or duplicate checksum entry")
            path = root / relative_key(name)
            require(path.resolve() == path and path.is_file() and digest(path) == token,
                    f"Release checksum mismatch: {name}")
            listed.add(name)
        require(names <= listed, "Incomplete package manifest")
        names = listed
    else:
        require(not require_manifest, "Extract the release package with SHA256SUMS first")
        names.update(p.name for p in root.glob("*.py"))
    for name in names:
        p = root / name
        require(p.is_file(), "Missing release file: "+name)
        if p.suffix == ".py":
            compile(p.read_bytes(), name, "exec")
        if name in SCRIPTS:
            require(p.read_bytes().startswith(b"#!/usr/bin/env bash\n") and b"\r" not in p.read_bytes(),
                    name + " must use LF and a Bash interpreter")
            if os.name == "posix" and require_manifest:
                require(os.access(p, os.X_OK), "Missing execute bit: " + name)
    agent = (root / "agent.py").read_text("utf8")
    for flag in ("--repo-path", "--task-file", "--output-dir"):
        require(flag in agent, "Missing agent option: " + flag)
    rev = re.search(r"^rev=([a-f0-9]{40})$", (root / "install.sh").read_text("utf8"), re.M)
    require(rev, "Missing pinned InfiniLM revision")
    return {"engine_revision": rev.group(1), "files_checked": len(names),
            "release_sha256": digest(checksums) if checksums.exists() else None}


def options(env):
    def number(key, default):
        value = int(env.get(key) or default)
        require(value > 0, key + " must be positive")
        return value
    port = number("QY_PORT", 8000)
    require(port <= 65535, "QY_PORT outside 1-65535")
    context = number("QY_CONTEXT", 8192)
    new = number("QY_NEW_TOKENS", 1536)
    require(new < context, "QY_NEW_TOKENS must leave space for the input")
    dtype = env.get("QY_DTYPE") or "bfloat16"
    require(dtype in {"bfloat16", "float16", "float32"}, "Unknown QY_DTYPE for this revision")
    opts = {"--device": env.get("QY_DEVICE") or "nvidia", "--dtype": dtype,
            "--host": env.get("QY_HOST") or "127.0.0.1", "--port": str(port),
            "--tp": str(number("QY_TP", 1)), "--backend": "cpp",
            "--max-cache-len": str(context), "--max-new-tokens": str(new),
            "--max-batch-size": "1"}
    if env.get("QY_TOOL_CALL_PARSER"):
        opts["--tool-call-parser"] = env["QY_TOOL_CALL_PARSER"]
    if env.get("QY_PAGED") == "1":
        # The upstream hybrid cache keeps max(2, num_blocks // 4) recurrent slots per layer.
        size = number("QY_BLOCK_SIZE", 256)
        chunk = number("QY_PREFILL", 512)
        require(chunk % size == 0 and chunk <= context, "Choose a prefill chunk aligned to the block size")
        opts.update({"--enable-paged-attn": None, "--attn": "paged-attn", "--block-size": str(size),
                     "--num-blocks": str((context+size-1)//size+2), "--chunked-prefill-size": str(chunk)})
        if env.get("QY_PREFIX_CACHE", "0") == "0":
            opts["--disable-prefix-caching"] = None
    if env.get("QY_WEIGHT_LOAD") in ("sync","async"):
        opts["--weight-load-mode"] = env["QY_WEIGHT_LOAD"]
    return opts


def engine(source, opts):
    """Check the actual local checkout statically, without importing native modules."""
    base = source / "python" / "infinilm"
    cfg = base / "base_config.py"
    server = base / "server" / "inference_server.py"
    flags = {}
    for call in ast.walk(ast.parse(cfg.read_text("utf8"))):
        if not isinstance(call, ast.Call) or getattr(call.func, "attr", "") != "add_argument":
            continue
        choices = next((k.value for k in call.keywords if k.arg == "choices"), None)
        for name in call.args:
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                flags[name.value] = choices
    for key, value in {"--model": "", **opts}.items():
        require(key in flags, "This engine lacks " + key)
        choices = flags[key]
        if value is not None and isinstance(choices, (ast.List, ast.Tuple, ast.Set)) and all(isinstance(n, ast.Constant) for n in choices.elts):
            require(value in ast.literal_eval(choices), "Incompatible engine value: " + key)
    routes = {(n.func.attr, n.args[0].value) for n in ast.walk(ast.parse(server.read_text("utf8")))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.args
              and isinstance(n.args[0], ast.Constant)}
    require({("get", "/v1/models"), ("post", "/v1/chat/completions")} <= routes,
            "Check the InfiniLM model listing and chat routes")
    return {"cli_options_checked": len(opts)+1, "routes_checked": 2,
            "base_config_sha256": digest(cfg), "inference_server_sha256": digest(server)}


def provenance(source, revision):
    for value in (source, revision):
        require(isinstance(value, str) and value.strip() and value.strip()==value
                and all(c.isprintable() for c in value), "Set both weight source and version")
        url = urlsplit(value)
        require(not url.username and not url.password and not url.query and not url.fragment,
                "Use a public source and version without credentials or query parameters")
    return {"source": source, "revision": revision}


def checkpoint(folder, full=False):
    root = folder.resolve(strict=True)
    require(root.is_dir(), "Weight path is not a directory")
    cfg = root / "config.json"
    require(cfg.is_file() and isinstance(json.loads(cfg.read_text("utf-8-sig")), dict),
            "Expected model config.json")
    paths = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in {".git", ".cache", ".locks", "__pycache__"} for part in rel.parts):
            continue
        require(not p.is_symlink() or p.is_file(), "Unsupported broken link or linked folder: " + str(rel))
        if not p.is_file():
            continue
        key = str(relative_key(rel.as_posix()))
        paths[key] = p
    weights = [name for name in paths if name.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf"))]
    require(weights, "No checkpoint files found")
    for index in (p for p in paths.values() if p.name.endswith(".index.json")):
        mapping = json.loads(index.read_text("utf8")).get("weight_map")
        if mapping is None:
            continue
        require(isinstance(mapping, dict) and mapping, "Invalid weight index")
        for file in set(mapping.values()):
            key = (index.parent.relative_to(root) / relative_key(file)).as_posix()
            require(key in paths, "Missing weight shard: " + key)
    files = {}
    for key, path in paths.items():
        old = path.stat()
        if key in weights:
            require(old.st_size > 0, "Empty weight: " + key)
            with path.open("rb") as stream:
                require(not stream.read(100).startswith(b"version https://git-lfs.github.com/spec/"),
                        "Unresolved Git LFS pointer: " + key)
        files[key] = {"size": old.st_size}
        if full:
            files[key]["sha256"] = digest(path)
            now = path.stat()
            require((old.st_size,old.st_mtime_ns)==(now.st_size,now.st_mtime_ns),
                    "Checkpoint changed during hashing: " + key)
    return files


def record(folder, manifest, source, revision):
    require(not manifest.resolve().is_relative_to(folder.resolve()), "Keep manifest outside weights")
    data = {"schema": 1, **provenance(source, revision), "files": checkpoint(folder, True)}
    manifest.parent.mkdir(exist_ok=True, parents=True)
    with manifest.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False)+"\n")
    return {"file_count":len(data["files"]), "manifest_sha256":digest(manifest)}


def verify(folder, manifest, source=None, revision=None, expected_hash=None):
    identity = digest(manifest)
    require(not expected_hash or identity == expected_hash.lower(), "Manifest digest mismatch")
    saved = json.loads(manifest.read_text("utf8"))
    require(saved["schema"]==1, "Unsupported manifest schema")
    provenance(saved["source"],saved["revision"])
    for key,want in (("source",source),("revision",revision)):
        require(not want or saved[key]==want, "Mismatch in checkpoint " + key)
    current = checkpoint(folder, True)
    expected = saved["files"]
    diff = sorted(p for p in set(current)|set(expected) if current.get(p)!=expected.get(p))
    require(not diff, "Mismatched checkpoint files: "+", ".join(diff[:6]))
    return {"file_count":len(current), "manifest_sha256":identity, "verified":True}

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "record", "verify", "command", "serve"])
    p.add_argument("--model-path",type=Path,default=os.getenv("QY_MODEL_PATH") or None)
    p.add_argument("--manifest",type=Path,default=os.getenv("QY_WEIGHT_MANIFEST") or None)
    p.add_argument("--source",default=os.getenv("QY_WEIGHT_SOURCE"))
    p.add_argument("--revision",default=os.getenv("QY_WEIGHT_REVISION"))
    p.add_argument("--manifest-sha256",default=os.getenv("QY_WEIGHT_SHA256"))
    p.add_argument("--engine-src",type=Path)
    p.add_argument("--release",action="store_true")
    args=p.parse_args(argv)
    data={}
    try:
        if args.action=="record":
            require(args.model_path and args.manifest,"Set --model-path and --manifest")
            data=record(args.model_path,args.manifest,args.source,args.revision)
        else:
            if args.action=="verify":
                require(args.manifest,"Set --manifest")
            if args.action=="check":
                data=package(ROOT,args.release)
            if args.action!="verify":
                opts=options(os.environ)
                tree=args.engine_src or ROOT/".cloud"/"InfiniLM"
                if args.engine_src or tree.exists():
                    data["engine_source"]=engine(tree,opts)
                data["server_options"]=opts
            if args.action!="check" or args.manifest or args.manifest_sha256:
                require(args.model_path,"Set QY_MODEL_PATH or --model-path")
            if args.manifest_sha256:
                require(args.manifest,"Set a weight manifest for digest verification")
            if args.manifest:
                data["weights"]=verify(args.model_path,args.manifest,args.source,args.revision,args.manifest_sha256)
            elif args.model_path:
                data["weights"]={"file_count":len(checkpoint(args.model_path)),"verified":False}
            else:
                data["weights"]="not supplied"
            if args.action in ("serve","command"):
                cmd=[sys.executable,"-m",MODULE,"--model",str(args.model_path.absolute())]
                for k,v in opts.items():
                    cmd.append(k)
                    if v is not None:
                        cmd.append(v)
                if args.action=="serve":
                    print(json.dumps(data,ensure_ascii=False),file=sys.stderr,flush=True)
                    os.execv(sys.executable,cmd)
                data["argv"]=cmd
        print(json.dumps(data,indent=2,ensure_ascii=False))
        return 0
    except (ValueError, TypeError, AttributeError, KeyError, OSError, SyntaxError) as exc:
        print("Preflight failed: "+str(exc),file=sys.stderr)
        return 2

if __name__=="__main__":
    raise SystemExit(main())

