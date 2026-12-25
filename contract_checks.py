"""Separate stated examples from model hypotheses, and test the requested path first."""
from __future__ import annotations

import ast
import re


def stdin_task(task):
    return bool(re.search(r"标准输入|\bstdin\b|standard input", task, re.I))


def instruction(task):
    text = """Return only executable Python. Start with up to 3 short # comments identifying the changed path, the boundary cases and what must stay unchanged. Then write a minimal reproducer with imports and direct top-level asserts for the requested NEW behavior.
First exercise the feature ENABLED, using an input where the old behavior is visibly different. Assert its exact public result. Include one distinct boundary or specified rejection. Use only semantics stated in the user task. No guesses about existing behavior, no invented type restrictions. Existing tests check compatibility separately. No wrappers, helper functions, pytest, shell, network, or writing files. No mock implementations. Under 20 lines."""
    if stdin_task(task):
        text += """
The payload goes through stdin ONLY. For each case use subprocess.run([sys.executable, "-m", "module", *flags], input=payload, text=True, capture_output=True). Do not use check=True. Assert returncode and the exact stdout or stderr required. If some input TYPES are disallowed, test a well-formed value of an invalid type too."""
    if re.search(r"惰性|迭代器|生成器|lazy|iterator|generator", task, re.I):
        text += """
Exercise the new behavior on a finite iterable that includes the boundary. Consume the result before comparing. Do not write a test for an unspecified combination."""
    return text


def extract(raw, task):
    """The model never certifies an example. Reject common mis-specified probes."""
    notes = []
    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        if not line.lstrip().startswith("#"):
            break
        notes.append(line.lstrip().lstrip("# ").strip())
    notes = "\n".join(notes[:3])[:520]
    try:
        tree = ast.parse(raw)
    except (ValueError, SyntaxError, RecursionError):
        return notes, "", "invalid reproducer"
    nodes = list(ast.walk(tree))
    if len(nodes) > 540 or any(isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef,
                                             ast.With, ast.While, ast.Lambda)) for n in nodes):
        return notes, "", "expected a small direct check"
    if not any(isinstance(n, ast.Assert) for n in tree.body):
        return notes, "", "no top-level assertion"
    for node in nodes:
        if isinstance(node, ast.ExceptHandler) and (
            node.type is None or isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
        ):
            return notes, "", "overbroad exception handler"
    if stdin_task(task):
        calls = [n for n in nodes if isinstance(n, ast.Call) and
                 (isinstance(n.func, ast.Attribute) and n.func.attr == "run" or
                  isinstance(n.func, ast.Name) and n.func.id == "run")]
        if not calls or any(not any(k.arg == "input" for k in call.keywords) for call in calls):
            return notes, "", "requested stdin was not supplied as input"
    # Duplicated top-level assertions are often hallucinated repetitions.
    seen = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assert):
            key = ast.dump(stmt.test)
            if key in seen:
                return notes, "", "duplicate assertion"
            seen.add(key)
    return notes, ast.unparse(tree), ""


def guidance(task):
    text = ("Verify each requested condition against the code, including negative cases. "
            "Preserve old behavior, return type and signature. No extra restrictions. "
            "Treat the reproducer as a hypothesis. Fix only what the request requires.")
    if stdin_task(task):
        text += (" Keep data out of argv. Check payload type and format separately before conversion. "
                 "Handle all requested failures with the required status and streams.")
    if re.search(r"惰性|迭代器|生成器|lazy|iterator|generator", task, re.I):
        text += (" Implement the NEW output path as well as validation, without eagerly consuming the input. "
                 "Preserve the timing of validation. An outer yield would defer the whole function.")
    return text
