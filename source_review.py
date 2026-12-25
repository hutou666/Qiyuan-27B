"""Source-only review of proposed Python changes. Works without a task-specific grader."""
import ast
import re
from pathlib import Path
def names(node):
    return {n.id for n in ast.walk(node) if isinstance(n,ast.Name)}
def args_of(fn):
    return [p.arg for p in fn.args.args+fn.args.kwonlyargs+fn.args.posonlyargs]
def funcs(src):
    return {n.name:n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef)}
def identical_options(before,after):
    """Report identical branches controlled by a newly added argument."""
    warnings=[]
    for path,buf in after.items():
        if not buf:continue
        try:
            previous=funcs((before.get(path) or b'').decode())
            current=funcs(buf.decode())
        except (SyntaxError,UnicodeError):
            continue
        for name,fn in current.items():
            if name not in previous:continue
            new_args=set(args_of(fn))-set(args_of(previous[name]))
            if not new_args:continue
            for node in ast.walk(fn):
                if not isinstance(node,(ast.If,ast.IfExp)) or not node.orelse:continue
                active=sorted(names(node.test)&new_args)
                if not active:continue
                def fingerprint(block):
                    return [ast.dump(t,include_attributes=False) for t in (block if isinstance(block,list) else [block])]
                if fingerprint(node.body)==fingerprint(node.orelse):
                    warnings.append(f"{path}:{node.lineno} {name}: {', '.join(active)} has identical true and false branches.")
    return warnings[:6]

def inspect_edit(before,after,task):
    """Produce review hypotheses; an alert is not a failing acceptance test."""
    findings={}
    for file,src in after.items():
        current=src.decode()
        baseline=(before.get(file) or b'').decode()
        if current==baseline:continue
        try:
            old=funcs(baseline)
            new=funcs(current)
        except SyntaxError:continue
        alerts=[]
        for n,fn in new.items():
            params=args_of(fn)
            prev=set(args_of(old[n])) if n in old else set()
            extra=set(params)-prev if prev else set()
            if re.search(r'仅(?:限|接受)?(?:使用|通过)?关键字|只(?:能|允许)(?:使用|通过)?关键字|keyword.only',task,re.I):
                positional=extra&{a.arg for a in fn.args.args}
                if positional:alerts.append(f'{n}: new parameters {sorted(positional)} are still positional. Use *, before the new keyword-only parameter. Keep old positional arguments intact.')
            if not extra:continue
            accessed=set()
            for node in fn.body:
                accessed|=names(node)
                ignored=extra-accessed
                if ignored and isinstance(node,ast.If) and any(isinstance(x,ast.Return) for x in ast.walk(node)):
                    alerts.append(f'{n}: an early return at line {node.lineno} ignores {sorted(ignored)}. Use one common processing path for the old option present AND absent, then apply the new option. Avoid early returns before validation.')
                    break
            if any(isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Slice) for t in ast.walk(fn)):
                alerts.append(f'{n}: explicitly check zero, missing and negative slice bounds. Do not equate -0 with an empty result.')
            if any(isinstance(t,ast.Attribute) and t.attr in ('upper','lower','strip','casefold','title','capitalize') for t in ast.walk(fn)):
                alerts.append(f'{n}: check which input may be transformed. Transform only the original operand before joining any new value that must keep its spelling. Keep the old order of operations for old arguments.')
        if re.search(r'大整数|精确|整数|precis|large intege',task,re.I) and any(isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div) for n in ast.walk(ast.parse(current))):
            alerts.append('An exact integer result is requested. A / B passes through float and loses bits above 2**53. Prefer pure integer arithmetic such as divmod plus a nonzero-remainder adjustment. Retain all input validation.')
        joined='\n'.join(x.decode() for x in after.values())
        if ('StringIO' in joined or 'writerow' in joined) and ('print(' in joined or 'stdout' in joined):
            if 'writerow' in current or 'DictWriter(' in current:
                alerts.append('A text writer expects a writable text stream (io.StringIO), not a list. Specify lineterminator="\\n" for portable records. Emit the header even for empty input. Preserve embedded control characters with the standard writer.')
            if 'print(' in current or 'stdout' in current:
                alerts.append('A serialized stream may already end in a line terminator. Use sys.stdout.write for that stream to avoid an extra record. Preserve the original print and final newline for the old output mode. Check explicit and default format flags separately.')
        if alerts:findings[file]=list(dict.fromkeys(alerts))
    return findings

def review(repo,task,original,best,ask,check,suite,smoke,parse,persist,log,limit,strict=True):
    alerts=inspect_edit(original,best,task)
    log('source_review',files=alerts)
    if not alerts:return best
    small={k:v for k,v in best.items() if len(v.decode())<=5800}
    if not set(alerts)<=set(small):return best
    evidence='\n'.join('--- '+k+'\n'+v.decode() for k,v in small.items())
    notes='\n'.join(k+': '+' '.join(v) for k,v in alerts.items())
    instruction="""You are fixing issues in your own Python patch. Review the listed issues against the task. Return only the corrected source files using @@FILE relative/name.py, then full Python code, then a line with @@END for EACH file. 先逐条落实审查建议。例如修改大小写、裁剪等处理的顺序时，先把旧函数的返回值放到临时变量，再拼接新内容。需在所有入口检查新增参数，保留旧的输出结尾。只输出改动的文件，每个文件必须各有一个 @@END。Keep imports, docstrings and previous working features. Never output tests. No markdown or commentary. If the issues are irrelevant return @@KEEP."""
    answer=ask(instruction,evidence+'\nREVIEW NOTES\n'+notes,'review',1100)
    if answer.strip()=='@@KEEP':return best
    try:
        updates=parse(repo,answer)
        if not set(updates)<=set(small):raise ValueError('review may only touch the original patch')
    except (ValueError,SyntaxError,UnicodeError) as e:
        log('review_skipped',reason=str(e));return best
    if all(best[k]==v for k,v in updates.items()):return best
    persist(repo,updates)
    legacy,old_out=check('public-review',suite)
    ok,new_out=check('feature-review',smoke) if smoke else (False,'')
    if not legacy or (strict and smoke and not ok):
        persist(repo,best)
        log('review_rollback',reason='public tests or previously passing feature checks failed')
        return best
    log('review_kept',paths=sorted(updates),feature_check=ok)
    return {**best,**updates}


def focus_function(original,changed,issues,ask,log):
    """Scope a corrective generation to the executable body of one existing function."""
    import textwrap
    if not issues:return None
    path,detail=issues[0].split(':',1)
    line=detail.split()[0]
    if not original.get(path) or not changed.get(path):return None
    text=changed[path].decode()
    funcs_here=[f for f in ast.walk(ast.parse(text)) if isinstance(f,ast.FunctionDef) and f.lineno<=int(line)<=f.end_lineno]
    if len(funcs_here)!=1:return None
    fn=funcs_here[0]
    baseline=original[path].decode()
    previous=funcs(baseline).get(fn.name)
    if previous is None:return None
    doc=ast.get_docstring(fn,clean=False)
    statements=fn.body[1:] if doc is not None else fn.body
    if not statements or statements[0].lineno<=fn.lineno:return None
    start=statements[0].lineno-1
    lines=text.splitlines(True)
    indent=lines[start][:statements[0].col_offset]
    if not indent or indent.strip():return None
    signature=ast.unparse(fn.args)
    globals_text=baseline[:1200].split('def ')[0]
    if ast.get_docstring(previous,clean=False) is not None:previous.body=previous.body[1:]
    old=ast.unparse(previous)
    if len(old)>4200:return None
    context=('Module declarations (read only):\n'+globals_text+'\nOriginal working function:\n'+old+
             '\nTarget signature (already installed):\ndef '+fn.name+'('+signature+'):\n'+'\n'.join(issues[:3]))
    prompt="""The last attempt made both branches do exactly the same thing. Start over from the ORIGINAL working body shown below. Implement the newly requested option. Consider all return paths including early returns, and preserve existing behavior when disabled. Check all examples from the user task. Inspect constants for any existing separators. Return ONLY executable Python statements for the body of the function, with no def line, docstring, code fences, imports or file markers. Keep changes minimal."""
    # With a new disabled-by-default bool, protect the original path. Only ask
    # for the new path after the common setup; the model cannot erase that setup.
    boolean=[a.arg for a,v in zip(fn.args.kwonlyargs,fn.args.kw_defaults)
             if a.arg not in args_of(previous) and isinstance(v,ast.Constant) and v.value is False]
    special=None
    if len(boolean)==1 and fn.col_offset==0 and not any(isinstance(n,(ast.Yield,ast.YieldFrom)) for n in ast.walk(previous)):
        for idx,stmt in enumerate(previous.body):
            if not any(isinstance(t,ast.Return) for t in ast.walk(stmt)):continue
            if idx>0 and isinstance(previous.body[-1],ast.Return):
                prefix='\n'.join(ast.unparse(t) for t in previous.body[:idx])
                tail='\n'.join(ast.unparse(t) for t in previous.body[idx:])
                special=(boolean[0],prefix,tail)
                context=('Read-only module declarations:\n'+globals_text+'\nFunction: '+fn.name+'('+signature+')'
                    +'\nAlready executed for both modes (do NOT repeat):\n'+prefix+
                    '\nExisting default behavior (do NOT repeat):\n'+tail+'\nWrite only the statements for '+boolean[0]+'=True.')
                prompt="""你正在补全一个新开关开启时的 Python 逻辑。公共的初始化代码已经执行，变量和常量都可以直接引用。旧版逻辑在其他分支完整保留。现在只输出新模式的计算和返回语句，覆盖需求示例和所有提前返回情况，不要再判断新开关本身。检查常量中各字符串的实际内容，区分程序增加的分隔符与用户自定义的格式。输出纯 Python 代码，最后一条语句应当是 return，不要 def、注释、解释、导入或 Markdown。"""
            break
    log('focus_function',file=path,function=fn.name,mode='new_boolean' if special else 'body')
    raw=ask(prompt,context,'repair_function',900).strip('\n')
    if raw.startswith('```') and raw.endswith('```'):raw='\n'.join(raw.splitlines()[1:-1])
    raw=textwrap.dedent(raw).strip()
    try:
        body=ast.parse(raw)
        if not body.body:raise ValueError('No body')
        if len(body.body)==1 and isinstance(body.body[0],ast.FunctionDef) and body.body[0].name==fn.name:
            decorated=body.body[0]
            if ast.get_docstring(decorated,clean=False) is not None:decorated.body=decorated.body[1:]
            raw=ast.unparse(ast.Module(body=decorated.body,type_ignores=[]))
            body=ast.parse(raw)
        if any(isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)) for n in ast.walk(body)):
            raise ValueError('Expected a function body only')
        if special:
            name,prefix,tail=special
            if not isinstance(body.body[-1],ast.Return):raise ValueError("Missing return for option")
            raw=prefix+'\nif '+name+':\n'+textwrap.indent(raw,'    ')+'\n'+tail
        new=''.join(lines[:start])+textwrap.indent(raw,indent)+'\n'+''.join(lines[fn.end_lineno:])
        compile(new,path,'exec')
        return {path:new.encode()}
    except (ValueError,SyntaxError) as exc:
        log('focus_rejected',reason=str(exc))
        return {}
