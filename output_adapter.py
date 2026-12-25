"""An optional scoped repair. Keep the old calculation and transform its result."""
import ast
import copy
import re
import textwrap

def find_candidate(original,changed,task):
    """Conservative eligibility: a single new optional keyword on a public function."""
    options=[]
    for path,data in changed.items():
        if not data or not original.get(path):continue
        try:
            old=ast.parse(original[path].decode())
            current=ast.parse(data.decode())
        except (SyntaxError,UnicodeError):continue
        targets={n.name:n for n in current.body if isinstance(n,ast.FunctionDef)}
        for f in old.body:
            if not isinstance(f,ast.FunctionDef) or f.name.startswith('_') or f.name not in targets:continue
            if not re.search(r'\b'+re.escape(f.name)+r'\b',task,re.ASCII):continue
            g=targets[f.name]
            if f.decorator_list or g.decorator_list or f.args.vararg or f.args.kwarg:continue
            if any(isinstance(t,(ast.Yield,ast.YieldFrom,ast.Global,ast.Nonlocal)) for t in ast.walk(f)):continue
            if not any(isinstance(t,ast.Return) and t.value is not None for t in ast.walk(f)):continue
            before=f.args.posonlyargs+f.args.args+f.args.kwonlyargs
            current_args=g.args.posonlyargs+g.args.args+g.args.kwonlyargs
            names={a.arg for a in before}
            if not names.issubset({a.arg for a in current_args}):continue
            new=[a for a in current_args if a.arg not in names]
            if len(new)!=1:continue
            a=new[0]
            if not re.search(r'\b'+re.escape(a.arg)+r'\b',task,re.ASCII):continue
            defaults={k.arg:v for k,v in zip(g.args.kwonlyargs,g.args.kw_defaults)}
            if g.args.defaults:
                defaults.update({k.arg:v for k,v in zip((g.args.posonlyargs+g.args.args)[-len(g.args.defaults):],g.args.defaults)})
            default=defaults.get(a.arg)
            if not isinstance(default,ast.Constant) or (default.value is not None and default.value is not False):continue
            # Do not infer interface changes for a constructor, a generator or a variadic callable.
            options.append((path,old,f,g,a,default))
    return options[0] if len(options)==1 else None

def transform(original,changed,task,ask,log,limited=False):
    item=find_candidate(original,changed,task)
    if not item:return None
    path,tree,f,g,arg,default=item
    argname=arg.arg
    old_body=copy.deepcopy(f.body)
    doc=old_body.pop(0) if ast.get_docstring(f,clean=False) is not None else None
    if not old_body or any(t.id=='_previous_result' for t in ast.walk(f) if isinstance(t,ast.Name)):return None
    oldcode='\n'.join(ast.unparse(t) for t in old_body)
    if len(oldcode)>3800:return None
    constants='\n'.join(ast.unparse(n) for n in tree.body if isinstance(n,(ast.Assign,ast.AnnAssign)))[:1200]
    enabled=(argname+' is True' if default.value is False else argname+' is not None')
    prompt="""现在只写 Python 函数最后的一小段。旧函数已经执行完，正确的旧返回值在局部变量 _previous_result 中。所有原参数和新增参数都可读。只输出启用新选项时需要做的最后几行逻辑，最外层最后一句必须是 return。不要写 def、注释、导入、测试、代码围栏，也不要重复实现整个函数。不要修改输入。核对负数、零、单数、大小写和题面中的例子。输出字符串中需原样保留的部分不能被重复转换，不能擅自加空格。"""
    context='原始函数签名 '+f.name+'('+ast.unparse(f.args)+')\n'+constants+'\n旧算法，已执行完：\n'+oldcode+'\n请续写：\nif '+enabled+':\n    # use _previous_result'
    log('scoped_result_repair',path=path,function=f.name,parameter=argname)
    if limited:
        from repair_policy import result_prompt,restrict_result
        prompt,context=result_prompt(task,f,argname,default.value)
    response=ask(prompt,context,'result_repair',520)
    if response.strip().startswith('\x60\x60\x60'):response='\n'.join(response.splitlines()[1:-1])
    try:
        added=ast.parse(textwrap.dedent(response).strip()).body
        if limited:added=restrict_result(added,f,argname)
        if not added or not isinstance(added[-1],ast.Return):raise ValueError('Expected a final return')
        if any(isinstance(t,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.FunctionDef,ast.ClassDef,ast.Yield,ast.YieldFrom)) for x in added for t in ast.walk(x)):
            raise ValueError('Unexpected declaration')
        old=copy.deepcopy(f)
        old.name='_previous'
        old.body=old_body
        old.returns=None
        old.args.defaults=[]
        old.args.kw_defaults=[None]*len(f.args.kwonlyargs)
        for a in old.args.args+old.args.kwonlyargs+old.args.posonlyargs:a.annotation=None
        sig=copy.deepcopy(f.args)
        sig.kwonlyargs.append(arg)
        sig.kw_defaults.append(default)
        call_args=[n.arg for n in f.args.posonlyargs+f.args.args]
        call_args.extend(n.arg+'='+n.arg for n in f.args.kwonlyargs)
        previous=ast.parse('_previous_result = _previous('+', '.join(call_args)+')').body[0]
        guard=ast.If(test=ast.parse(enabled,mode='eval').body,body=added,orelse=[])
        repaired=copy.deepcopy(f)
        repaired.args=sig
        repaired.body=([doc] if doc else [])+[old,previous,guard,ast.parse('return _previous_result').body[0]]
        lines=changed[path].decode().splitlines(True)
        out=''.join(lines[:g.lineno-1])+ast.unparse(ast.fix_missing_locations(repaired))+'\n'+''.join(lines[g.end_lineno:])
        compile(out,path,'exec')
        return {path:out.encode()}
    except (SyntaxError,ValueError) as exc:
        log('scoped_result_rejected',reason=str(exc));return {}

