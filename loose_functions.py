"""Merge @@FUNC fragments that also contain imports or new top-level functions."""
import ast
import re
import textwrap

_FN = (ast.FunctionDef, ast.AsyncFunctionDef)
_IMPORT = (ast.Import, ast.ImportFrom)
_GUARD = ast.parse('if __name__ == "__main__": main()').body[0]


def _is_guard(node):
    return isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(_GUARD.test)


def _loads(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _alias(node, item):
    key = item.asname or (item.name.split('.')[0] if isinstance(node, ast.Import) else item.name)
    return key, (getattr(node, "level", None), getattr(node, "module", None), item.name, item.asname)


def _imports(original, offered, used, reserved):
    seen = set()
    for node in original.body:
        if isinstance(node, _IMPORT):
            for item in node.names:
                name, identity = _alias(node, item)
                seen.add(identity)
                reserved.add(name)
    lines = []
    for node in offered:
        fresh = []
        for item in node.names:
            name, identity = _alias(node, item)
            if item.name == "*":
                raise ValueError("No wildcard imports")
            if identity in seen:
                continue
            if getattr(node, "module", None) == "__future__" and not node.level:
                raise ValueError("Cannot change module-wide future features")
            if name not in used:
                continue
            if name in reserved:
                raise ValueError("Conflicting import: " + name)
            fresh.append(item)
            reserved.add(name)
            seen.add(identity)
        if fresh:
            node.names = fresh
            lines.append(ast.unparse(node))
    return lines


def merge(src: str, fragment: str, task: str, replace_functions) -> str:
    """Preserve the module and pass all pre-existing definitions to the strict editor."""
    base = ast.parse(src)
    proposal = ast.parse(textwrap.dedent(fragment))
    names = {n.name for n in base.body if isinstance(n, _FN)}
    for cls in base.body:
        if isinstance(cls, ast.ClassDef):
            names.update(n.name for n in cls.body if isinstance(n, _FN))
    reserved = {n.name for n in base.body if isinstance(n, (*_FN, ast.ClassDef))}
    for n in base.body:
        if isinstance(n, _IMPORT):
            reserved.update(_alias(n, a)[0] for a in n.names)
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            reserved.update(t.id for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store))

    existing, added, imports, seen = [], {}, [], set()
    for i, node in enumerate(proposal.body):
        if not i and ast.get_docstring(proposal, clean=False) is not None:
            continue
        if isinstance(node, _IMPORT) and not seen:
            imports.append(node)
            continue
        if i == len(proposal.body) - 1 and _is_guard(node):
            if ast.dump(node) == ast.dump(_GUARD) and any(_is_guard(x) for x in base.body):
                continue
        if not isinstance(node, _FN) or node.decorator_list or node.name in seen:
            raise ValueError("Expected imports followed by distinct, undecorated functions")
        seen.add(node.name)
        if node.name in names:
            existing.append(ast.unparse(node))
        elif node.name not in reserved and not node.name.startswith("__"):
            added[node.name] = node
            reserved.add(node.name)
        else:
            raise ValueError("Conflicting top-level function name: " + node.name)
    if not seen:
        raise ValueError("A function fragment must contain functions")
    result = replace_functions(src, "\n\n".join(existing), task) if existing else src
    current = ast.parse(result)
    used = _loads(current)
    # Accept only helpers reachable from the edited module or requested by name.
    allowed = {k for k in added if re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", task)}
    pending = set(added)
    while pending:
        live = pending & (allowed | used)
        if not live:
            raise ValueError("Unrequested new function: " + ", ".join(sorted(pending)))
        for name in live:
            used.update(_loads(added[name]))
        pending -= live

    new_imports = _imports(base, imports, used, reserved)
    lines = result.splitlines(keepends=True)
    if added:
        boundary = next((n.lineno - 1 for n in current.body if _is_guard(n)), len(lines))
        body = "\n\n".join(ast.unparse(n) for n in added.values())
        lines.insert(boundary, "\n\n" + body + "\n\n")
    if new_imports:
        anchor = current.body[0].end_lineno if ast.get_docstring(current, clean=False) is not None else 0
        if not anchor:
            for line in result.splitlines():
                if line.strip() and not line.lstrip().startswith("#"):
                    break
                anchor += 1
        for n in current.body:
            if isinstance(n, ast.ImportFrom) and n.module == "__future__" and not n.level:
                anchor = n.end_lineno
        prefix = "\n" if anchor and not lines[anchor - 1].endswith("\n") else ""
        lines.insert(anchor, prefix + "\n".join(new_imports) + "\n")
    result = "".join(lines)
    compile(result, "<merged-functions>", "exec")
    return result
