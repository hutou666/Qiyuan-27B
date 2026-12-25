"""Handle class-method blocks, explicit package exports, and fenced task assertions."""
import ast
import copy
from pathlib import PurePosixPath
import re
import textwrap

def merge_class(src,fragment,task):
    proposed=ast.parse(textwrap.dedent(fragment))
    if len(proposed.body)!=1 or not isinstance(proposed.body[0],ast.ClassDef):
        raise ValueError("Give only one class definition per class block")
    candidate=proposed.body[0]
    targets=[n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name==candidate.name]
    if len(targets)!=1:raise ValueError("Need one matching top-level class")
    original=targets[0]
    if candidate.decorator_list or candidate.keywords or (candidate.bases and [ast.dump(n) for n in candidate.bases]!=[ast.dump(n) for n in original.bases]):
        raise ValueError("Class block cannot change base classes or decorators")
    existing={n.name:n for n in original.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    lines=src.splitlines(keepends=True)
    indent=" "*original.body[0].col_offset
    if original.body[0].lineno==original.lineno:raise ValueError("Use @@EDIT for inline class")
    updates=[];appended=[];seen=set()
    for node in candidate.body:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):continue
        if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) or node.decorator_list or node.name in seen:
            raise ValueError("Class block must contain distinct plain methods")
        seen.add(node.name)
        prior=existing.get(node.name)
        if prior:
            if prior.decorator_list or type(node)!=type(prior):raise ValueError('Use @@EDIT for decorated methods')
            if ast.get_docstring(node,clean=False) is not None:node.body=node.body[1:]
            if ast.get_docstring(prior,clean=False) is not None:node.body.insert(0,prior.body[0])
            if not node.body:raise ValueError('Empty method')
            if ast.dump(node)!=ast.dump(prior):
                updates.append((prior.lineno-1,prior.end_lineno,textwrap.indent(ast.unparse(node),indent)+'\n'))
        elif node.name.startswith('__') or not re.search(r'\b'+re.escape(node.name)+r'\b',task,re.ASCII):
            raise ValueError("New method not named by the request")
        else:appended.append(textwrap.indent(ast.unparse(node),indent))
    if appended:
        lines.insert(original.end_lineno,'\n\n'+'\n\n'.join(appended)+'\n')
    for start,end,repl in sorted(updates,reverse=True):lines[start:end]=[repl]
    result=''.join(lines)
    compile(result,'<proposed-class>','exec')
    return result

def fenced(task):
    """Only collect self-contained public calls with literal arguments and results."""
    out=[]
    for source in re.findall(r'(?ms)^\x60{3}(?:python|py)?[ \t]*\n(.*?)^\x60{3}',task):
        if len(source)>3600:continue
        try:tree=ast.parse(source)
        except SyntaxError:continue
        aliases={}
        for n in tree.body:
            if isinstance(n,ast.ImportFrom) and not n.level and n.module:
                for item in n.names:
                    if not item.name.startswith('_') and item.name.isidentifier():
                        aliases[item.asname or item.name]=n.module+'.'+item.name
            if not isinstance(n,ast.Assert):continue
            check=n.test
            if not isinstance(check,ast.Compare) or len(check.ops)!=1 or not isinstance(check.ops[0],ast.Eq):continue
            call=check.left
            if not isinstance(call,ast.Call) or any(not k.arg for k in call.keywords):continue
            key=ast.unparse(call.func)
            if key in aliases:key=aliases[key]
            if not re.fullmatch(r'[A-Za-z]\w*(?:\.[A-Za-z]\w*)+',key):continue
            try:
                for arg in [*call.args,*(k.value for k in call.keywords),check.comparators[0]]:ast.literal_eval(arg)
            except (ValueError,TypeError,RecursionError):continue
            call.func=ast.parse(key,mode='eval').body
            out.append('import '+key.rsplit('.',1)[0]+'\n'+ast.unparse(n))
    return out[:8]

def exports(repo,updates,task,safe_path):
    """Honor an explicit import from the public package after a new function is added."""
    requests=set(re.findall(r'(?m)^\s*from\s+([a-zA-Z]\w*)\s+import\s+([a-zA-Z]\w*)\s*$',task))
    changes=dict(updates)
    for package,symbol in sorted(requests):
        matches=[]
        for path,data in updates.items():
            f=PurePosixPath(path)
            if not data or f.parent.name!=package or f.stem.startswith('_') or f.suffix!='.py':continue
            if any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n.name==symbol for n in ast.parse(data.decode()).body):
                matches.append(f)
        if len(matches)!=1:continue
        module=matches[0]
        key=(module.parent/'__init__.py').as_posix()
        init=safe_path(repo,key)
        if not init.is_file() or (key in changes and changes[key] is None):continue
        content=(changes[key] if key in changes else init.read_bytes()).decode()
        tree=ast.parse(content)
        lines=content.splitlines(keepends=True)
        names=set()
        for n in tree.body:
            if isinstance(n,(ast.Import,ast.ImportFrom)):names.update(a.asname or a.name for a in n.names)
            elif isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):names.add(n.name)
            elif isinstance(n,ast.Assign):names.update(t.id for t in n.targets if isinstance(t,ast.Name))
        for n in tree.body:
            if (isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='__all__'
                and isinstance(n.value,(ast.List,ast.Tuple)) and all(isinstance(t,ast.Constant) for t in n.value.elts)):
                if symbol not in [t.value for t in n.value.elts]:
                    n.value.elts.append(ast.Constant(symbol))
                    lines[n.lineno-1:n.end_lineno]=[ast.unparse(n)+'\n']
                break
        if symbol not in names:lines.append('\nfrom .'+module.stem+' import '+symbol+'\n')
        result=''.join(lines)
        compile(result,key,'exec')
        if content!=result:changes[key]=result.encode()
    return changes

