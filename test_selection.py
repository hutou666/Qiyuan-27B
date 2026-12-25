"""Pick a public test runner from repository files without importing the project."""
import ast
import configparser
import os
import stat
import tomllib
from pathlib import Path


__test__ = False
_IGNORE = {"build", "dist", "venv", "__pycache__", "site-packages", "node_modules", "vendor"}
_TEST_DIRS = {"test", "tests", "testing", "spec", "specs"}
_MAX_FILE = 256 * 1024


def _safe_entry(path, kind):
    try:
        info = path.lstat()
    except OSError:
        return False
    # Never follow a symlink, Windows junction or other reparse point.
    attributes = getattr(info, "st_file_attributes", 0) or 0
    if attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return False
    return kind(info.st_mode) and (stat.S_ISDIR(info.st_mode) or info.st_nlink == 1)


def _read(path):
    if not _safe_entry(path, stat.S_ISREG):
        return ""
    try:
        with path.open("rb") as stream:
            data = stream.read(_MAX_FILE + 1)
        return data.decode("utf-8-sig") if len(data) <= _MAX_FILE else ""
    except (OSError, UnicodeError):
        return ""


def _configured(repo):
    if any(_safe_entry(repo / name, stat.S_ISREG) for name in ("pytest.ini", ".pytest.ini")):
        return True
    for name, section in (("setup.cfg", "tool:pytest"), ("tox.ini", "pytest")):
        ini = configparser.ConfigParser(interpolation=None, strict=False)
        try:
            ini.read_string(_read(repo / name))
        except configparser.Error:
            continue
        if ini.has_section(section):
            return True
    try:
        tool = tomllib.loads(_read(repo / "pyproject.toml")).get("tool")
    except (tomllib.TOMLDecodeError, RecursionError):
        return False
    return isinstance(tool, dict) and isinstance(tool.get("pytest"), dict)


def _uses_pytest(source):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "pytest" for alias in node.names):
                return True
        if isinstance(node, ast.ImportFrom) and not node.level:
            if (node.module or "").split(".")[0] == "pytest":
                return True
    # Plain tests need pytest collection even when they use only built-in assert.
    def test_function(node):
        return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")
    for node in tree.body:
        if test_function(node):
            return True
        if isinstance(node, ast.ClassDef) and not node.bases and node.name.startswith("Test"):
            if any(test_function(member) for member in node.body):
                return True
    return False


def choose_suite(repo: Path, requested: str = "auto") -> str:
    """An explicit argument overrides QY_TEST_SUITE. Unknown projects use unittest."""
    selection = requested.strip().lower()
    if selection in ("auto", ""):
        selection = os.getenv("QY_TEST_SUITE", "auto").strip().lower()
    if selection in ("unittest", "pytest"):
        return selection
    if selection not in ("auto", ""):
        raise ValueError("QY_TEST_SUITE must be auto, unittest or pytest")
    repo = Path(repo)
    if not _safe_entry(repo, stat.S_ISDIR):
        return "unittest"
    if _configured(repo):
        return "pytest"

    files_left = 128
    for index, (path, dirs, files) in enumerate(os.walk(repo, followlinks=False)):
        if index >= 2048:
            break
        folder = Path(path)
        dirs[:] = sorted(
            (d for d in dirs if d not in _IGNORE and not d.startswith(".")
             and _safe_entry(folder / d, stat.S_ISDIR)),
            key=lambda name: (name.lower() not in _TEST_DIRS, name),
        )
        for name in sorted(files):
            if not name.endswith(".py") or not (
                name.startswith("test_") or name.endswith("_test.py")
                or name in {"conftest.py", "test.py", "tests.py"}
            ):
                continue
            if _uses_pytest(_read(folder / name)):
                return "pytest"
            files_left -= 1
            if not files_left:
                return "unittest"
    return "unittest"
