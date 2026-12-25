"""Narrow repairs for public API extensions and text streams. No fixture data."""
import ast
import re
from pathlib import PurePosixPath

def bind(node):
    return node.id if isinstance(node,ast.Name) else None

def _line_buffers(fn):
    """Find an unconditional final CSV line emitted into a local text buffer."""
    streams=set()
    writers={}
    complete=set()
    for n in fn.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.value,ast.Call):
            key=bind(n.targets[0])
            if not key:continue
            streams.discard(key)
            writers.pop(key,None)
            complete.discard(key)
            factory=ast.unparse(n.value.func)
            if factory=='io.StringIO' and not n.value.args:
                streams.add(key)
            elif factory in ('csv.writer','csv.DictWriter') and n.value.args:
                stream=bind(n.value.args[0])
                if stream not in streams:continue
                if any(k.arg in ('lineterminator','dialect') and not (k.arg=='lineterminator' and isinstance(k.value,ast.Constant) and k.value.value in ('\n','\r\n')) for k in n.value.keywords):continue
                writers[key]=stream
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute):
            method=n.value.func
            if method.attr in ('writerow','writeheader') and bind(method.value) in writers:
                complete.add(writers[bind(method.value)])
    if not complete:return False
    values=[n.value for n in ast.walk(fn) if isinstance(n,ast.Return)]
    if not values or not isinstance(fn.body[-1],ast.Return):return False
    if any(isinstance(n,ast.Attribute) and n.attr in ('write','truncate','seek') and bind(n.value) in complete for n in ast.walk(fn)):return False
    return all(isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr=='getvalue' and bind(v.func.value) in complete for v in values)

def normalize_streams(repo,changes,log):
    """Avoid print adding a second delimiter to the result of a new text serializer."""
    updates=dict(changes)
    producers=set()
    trees={k:ast.parse(b) for k,b in changes.items() if b}
    for path,tree in trees.items():
        current=repo/path
        old={n.name for n in ast.parse(current.read_bytes()).body if isinstance(n,ast.FunctionDef)} if current.exists() else set()
        for fn in tree.body:
            if isinstance(fn,ast.FunctionDef) and fn.name not in old and _line_buffers(fn):
                producers.add((PurePosixPath(path).stem,fn.name))
    if not producers:return updates
    for path,tree in trees.items():
        imported={a.asname or a.name for n in tree.body if isinstance(n,ast.ImportFrom) and n.module
                  for a in n.names if (n.module.split('.')[-1],a.name) in producers}
        if not imported:continue
        if any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store) and n.id in imported|{'print'} or
               isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in imported|{'print'} or
               isinstance(n,ast.arg) and n.arg in imported|{'print'} for n in ast.walk(tree)):continue
        points=[]
        for e in ast.walk(tree):
            if not isinstance(e,ast.Expr) or not isinstance(e.value,ast.Call):continue
            call=e.value
            if bind(call.func)!='print' or len(call.args)!=1 or call.keywords:continue
            arg=call.args[0]
            if not isinstance(arg,ast.Call) or bind(arg.func) not in imported or arg.end_lineno!=call.end_lineno:continue
            points.append((arg.end_lineno-1,arg.end_col_offset,bind(arg.func)))
        lines=changes[path].splitlines(keepends=True)
        for row,col,fn in sorted(points,reverse=True):
            lines[row]=lines[row][:col]+b', end=""'+lines[row][col:]
            log('stream_output',source=path,line=row+1,producer=fn)
        updates[path]=b''.join(lines)
        compile(updates[path],path,'exec')
    return updates

def result_prompt(task,fn,arg,default):
    """Make the implicit local scope explicit. The old function's locals are unavailable."""
    enabled=arg+' is not None' if default is None else arg
    context='可用变量清单：'+ast.unparse(fn.args)+', '+arg+', _previous_result\n'
    context+='旧算法已经完成且不可修改，_previous_result 就是应用新选项之前的返回值。'
    if re.search('最后|最近|last\\b',task,re.I):
        context+='若取序列末尾，先检查负数和零。注意 s[-0:] 是整个序列，s[:n] 是开头。'
    if re.search('保留|preserve',task,re.I):
        context+='仅改指定的部分，不全局删除字符，注意自定义格式和旧参数。'
    return ('只输出一段 Python 代码。不要 def、不要 Markdown、不要重复条件 '+enabled+
            '。此处新参数已启用。直接对 _previous_result 进行处理，禁止重写旧算法。'
            '允许 if、raise 和 return，使用四空格缩进，第一行从第 0 列开始。最后一行必须是顶层 return 表达式。',context)

def restrict_result(stmts,fn,arg):
    """A scoped answer may not refer to private locals of the old implementation."""
    if len(stmts)==1 and isinstance(stmts[0],ast.If) and not stmts[0].orelse:
        if ast.unparse(stmts[0].test) in (arg,arg+' is not None',arg+' is True'):
            stmts=stmts[0].body
    ids={a.arg for a in fn.args.args+fn.args.kwonlyargs+fn.args.posonlyargs}
    ids.update((arg,'_previous_result'))
    import builtins
    ids.update(dir(builtins))
    nodes=[t for s in stmts for t in ast.walk(s)]
    ids.update(t.id for t in nodes if isinstance(t,ast.Name) and isinstance(t.ctx,ast.Store))
    unknown={t.id for t in nodes if isinstance(t,ast.Name) and isinstance(t.ctx,ast.Load)}-ids
    if unknown:raise ValueError('Names unavailable in result scope: '+', '.join(sorted(unknown))[:150])
    return stmts
