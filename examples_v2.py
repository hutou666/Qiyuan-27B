"""Extract a small public API example with local variables, without importing user text."""
import ast
import re
from repository_map import module_name

def from_task(task,view):
    roots={module_name(k).split('.')[0] for k in view.sources}
    def allowed(n,imports,objects):
        if isinstance(n,ast.Attribute) and not n.attr.startswith('_'):
            return allowed(n.value,imports,objects)
        if isinstance(n,ast.Name):return n.id in objects
        if isinstance(n,ast.Subscript):
            return allowed(n.value,imports,objects) and literal(n.slice)
        if isinstance(n,ast.Call):
            if isinstance(n.func,ast.Name):base=n.func.id in imports|objects
            elif isinstance(n.func,ast.Attribute):
                base=(isinstance(n.func.value,ast.Name) and n.func.value.id in imports|objects and not n.func.attr.startswith('_'))
            else:base=False
            return base and all(literal(v) for v in n.args) and all(k.arg and literal(k.value) for k in n.keywords)
        return False
    def literal(n):
        try:ast.literal_eval(n);return True
        except (ValueError,TypeError,RecursionError):return False
    for fragment in re.findall(r'(?ms)^\x60{3}(?:python|py)?[ \t]*\n(.*?)^\x60{3}',task):
        if len(fragment)>3600:continue
        try:tree=ast.parse(fragment)
        except (SyntaxError,ValueError,RecursionError):continue
        imports=set();objects=set();asserts=0
        for n in tree.body:
            if isinstance(n,ast.ImportFrom) and not n.level and (n.module or '').split('.')[0] in roots:
                if any(a.name.startswith('_') or a.name=='*' for a in n.names):break
                imports.update(a.asname or a.name for a in n.names)
            elif isinstance(n,ast.Import) and all(a.name in roots for a in n.names):
                imports.update(a.asname or a.name for a in n.names)
            elif (isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
                  and n.targets[0].id not in imports and allowed(n.value,imports,objects)):
                objects.add(n.targets[0].id)
            elif isinstance(n,ast.FunctionDef):
                # A single public decorator plus a trivial pure return fixture.
                a=n.args
                if (len(n.decorator_list)!=1 or not isinstance(n.decorator_list[0],ast.Call)
                        or not isinstance(n.decorator_list[0].func,ast.Name) or n.decorator_list[0].func.id not in imports
                        or not allowed(n.decorator_list[0],imports,objects) or n.name.startswith('_')
                        or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or n.returns
                        or any(t.annotation for t in a.args) or any(not literal(t) for t in a.defaults)
                        or len(n.body)!=1 or not isinstance(n.body[0],ast.Return)):break
                x=n.body[0].value; params={t.arg for t in a.args}
                if isinstance(x,ast.Call):
                    if (x.args or x.keywords or not isinstance(x.func,ast.Attribute)
                            or x.func.attr not in {'upper','lower','strip','casefold'}):break
                    x=x.func.value
                if not isinstance(x,ast.Name) or x.id not in params:break
                objects.add(n.name)
            elif isinstance(n,ast.Assert) and not n.msg and isinstance(n.test,ast.Compare):
                c=n.test
                if len(c.ops)!=1 or not isinstance(c.ops[0],ast.Eq) or not literal(c.comparators[0]) or not allowed(c.left,imports,objects):break
                asserts+=1
            else:break
        else:
            if 0<asserts<=10 and imports:
                from workflow import prepare_checks
                return prepare_checks(ast.unparse(tree))
    return ''
