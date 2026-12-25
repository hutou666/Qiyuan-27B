"""Small, model-agnostic repair steps. Input is limited to user instructions and public code."""
import ast
import re
import textwrap
from pathlib import PurePosixPath

KEYWORD=r'(?:仅|只)[^，。\n]{0,10}关键字|keyword.only'
CLI=r'python\s+-m\s+([\w.]+)'

def diagnosis(task):
    advice=[]
    if re.search(KEYWORD,task,re.I):
        advice.append('新增参数以 *, option=None 或 *, option=False 声明。不要用 *option。先让旧算法完整执行，最后再应用新增的变换。')
    if re.search(CLI,task):
        advice.append('同时给出库文件和命令行文件。沿用旧参数与 JSON 输出。命令行新增参数使用 argparse，非法输入用 parser.error。通过关键字把参数传给库函数。')
    if re.search(r'\b(?:csv|tsv)\b',task,re.I):
        advice.append(r'用 io.StringIO(newline="") 和 csv.writer(buffer, lineterminator="\n") 写表头和记录，用 buffer.getvalue() 读取文本。不要自己转义。不要 print 已带换行的文本。')
    if re.search('大整数|精度丢失|large integer',task,re.I):
        advice.append('避免浮点精度损失。若原代码用 float 解析字符串且要区分十进制整数，请先 try: int(value)，仅在 except ValueError 时使用原来的 float(value)，其他数值沿用原算法。')
    if re.search(r'前缀|后缀|prefix|suffix',task,re.I):
        advice.append('精确匹配优先。若比较需规范化，对每一个原始值做相同的规范化；不同原始值可能规范化为同一键。拼接文本时保证新增文本原样保留。')
    if re.search(r'最后|最近|last\s+\w+',task,re.I):
        advice.append('分开处理零、负数和未指定。Python 里 x[-0:] 是全部。避免某条提前返回的路径跳过新逻辑。')
    return '\n'.join(advice)

def executable(src):
    """Docstring, formatting and comment edits alone are never a completed Python behavior change."""
    tree=ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and ast.get_docstring(n,clean=False) is not None:
            n.body=n.body[1:]
    return ast.dump(tree)

def changed_code(old,new):
    return any(old.get(p) is None or b is None or executable(old[p])!=executable(b) for p,b in new.items())

def issues(task,original,changed):
    """Check CLI coverage and explicit keyword-only contracts using the original public functions."""
    warnings=[]
    if re.search(KEYWORD,task,re.I):
        for path,buf in changed.items():
            if not buf or not original.get(path):continue
            before={n.name:n for n in ast.walk(ast.parse(original[path])) if isinstance(n,ast.FunctionDef)}
            for fn in ast.walk(ast.parse(buf)):
                if not isinstance(fn,ast.FunctionDef) or fn.name not in before:continue
                prior=before[fn.name].args
                allowed={x.arg for x in prior.args+prior.posonlyargs}
                positions=fn.args.args+fn.args.posonlyargs
                if fn.args.vararg:positions=positions+[fn.args.vararg]
                for p in positions:
                    if p.arg not in allowed and re.search(r'\b'+re.escape(p.arg)+r'\b',task,re.ASCII):
                        warnings.append(f'{path}: {fn.name} needs *, {p.arg}=...; keyword only, no *{p.arg}')
    for cli in re.findall(CLI,task):
        path=cli.rstrip('.').replace('.','/')+'.py'
        flags=set(re.findall(r'(?<![\w-])--[a-zA-Z][\w-]*',task))
        for flag in sorted(flags):
            if flag in ('--help','--version'):continue
            if not any(b and flag.encode() in b for b in changed.values()):
                if not any(b and flag.encode() in b for b in original.values()):
                    warnings.append('Check '+path+': CLI flag missing in current patch: '+flag)
    return warnings[:5]

def short_target(repo,task,context):
    """Resolve an explicitly named existing API or class to a unique small source fragment."""
    keys=set(re.findall(r'(?<!\w)(?:[a-zA-Z_]\w*\.)+([A-Za-z_]\w*)',task,re.ASCII))
    targets=[]
    for rel in re.findall(r'(?m)^--- (\S+\.py)$',context):
        from workflow import safe_path
        try:
            f=safe_path(repo,rel)
            if not f.is_file() or f.stat().st_size>700000:continue
            src=f.read_text('utf-8',errors='replace')
        except (OSError,ValueError):continue
        try:tree=ast.parse(src)
        except (ValueError,SyntaxError):continue
        for node in tree.body:
            if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in keys:
                is_class=isinstance(node,ast.ClassDef)
                members=node.body if is_class else [node]
                functions=[x for x in members if isinstance(x,ast.FunctionDef) and not x.decorator_list]
                if not functions:continue
                if is_class:
                    functions=[x for x in functions if x.name=='__init__' or not x.name.startswith('_')]
                parts=[]
                for fn in functions:
                    if ast.get_docstring(fn,clean=False) is not None:fn.body=fn.body[1:] or [ast.Pass()]
                    parts.append(ast.unparse(fn))
                constants=[ast.unparse(x) for x in tree.body if isinstance(x,(ast.Assign,ast.AnnAssign))]
                view='--- '+rel+'\n'+('\n'.join(constants)[:920]+'\n' if constants else '')
                if is_class:view+='class '+node.name+':\n'
                view+='\n\n'.join(parts)
                if len(view)<=5600:targets.append((rel,view,is_class))
    return targets[0] if len(targets)==1 else None

def guide(repo,task,context):
    """Use a function patch for a named single API, whole-file patches for connected entry points."""
    if re.search(CLI,task):return None
    if not re.search(KEYWORD+'|大整数|精度丢失|large integer',task,re.I):return None
    item=short_target(repo,task,context)
    if not item:return None
    rel,view,is_class=item
    prompt='只输出改动的已有'+('方法，包括构造器和实际处理功能的方法' if is_class else '函数')+'。格式如下。每个 def 分开，从行首开始，保留原参数、类型和默认值，不写 class 外壳、文档、导入或测试。系统只替换这些定义，其余代码原样保留。\n@@FUNC '+rel+'\ndef ...\n@@END\n'+diagnosis(task)
    return view,prompt

def route(task,context):
    """Use scoped edits for single-API changes; keep the full context for general work."""
    if re.search(r'\b(csv|tsv)\b',task,re.I):return 'verified'
    if re.search(r'最后|最近|last\s+\w+',task,re.I) and re.search(KEYWORD,task,re.I):return 'verified'
    if re.search(CLI,task):return 'review'
    if re.search(KEYWORD,task,re.I):return 'verified'
    if 'float(' in context and re.search(r'大整数|精度丢失|large integer',task,re.I):return 'verified'
    return 'review'

def fragment_view(repo,task,context):
    """Expose implementation near mentioned symbols and outlines of other definitions."""
    from workflow import safe_path
    parts=[]
    terms=set(re.findall(r'[A-Za-z_]\w{2,}',task,re.ASCII))
    for key in dict.fromkeys(re.findall(r'(?m)^--- (\S+\.py)$',context)):
        try:
            f=safe_path(repo,key)
            if not f.is_file() or f.stat().st_size>700000:continue
            tree=ast.parse(f.read_bytes())
        except (ValueError,SyntaxError,OSError):continue
        rows=['--- '+key]
        for fn in tree.body:
            if isinstance(fn,(ast.Import,ast.ImportFrom)):
                rows.append(ast.unparse(fn)[:220])
            elif isinstance(fn,(ast.Assign,ast.AnnAssign)):
                data=ast.unparse(fn)
                if len(data)<320:rows.append(data)
            elif isinstance(fn,ast.ClassDef):
                names=[m.name for m in fn.body if isinstance(m,ast.FunctionDef)]
                rows.append('class '+fn.name+' methods: '+', '.join(names)[:320])
            elif isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)):
                if ast.get_docstring(fn,clean=False) is not None:fn.body=fn.body[1:] or [ast.Pass()]
                raw=ast.unparse(fn)
                rows.append(raw if fn.name in terms and len(raw)<2500 else 'def '+fn.name+'('+ast.unparse(fn.args)[:270]+'): ...')
        parts.append('\n'.join(rows)[:3150])
        if len(parts)>=3:break
    return '\n'.join(parts)[:6200]

FRAGMENTS="""上次输出过长。只输出改动或新增的函数，每个涉及的模块用一个块，函数必须完整。框架会保留其余函数、常量和模块导入。不要重写整个文件或未修改的函数。新函数在用户要求的模块中实现，局部依赖可在函数内 import。函数体不允许省略号，务必关闭 @@END。
@@FUNC 相对路径.py
def 函数名(...):
    ...
@@END
如果只需要修改某行导入，使用 @@EDIT 路径，依次独占一行写 @@OLD、原始行、@@NEW、替换后的行、@@END。"""

def requested_function(repo,task,ctx):
    """One new public function in a named module. Supply the function alone, not a whole rewrite."""
    wants=re.findall(r'(?i)(?:新增|增加|添加|add|implement|create)\s*(?:a\s+)?(?:public\s+)?(?:函数|function)\s*[\x60 ]*([a-zA-Z]\w*)\s*\(',task)
    modules=re.findall(r'(?<![\w.])([a-zA-Z]\w*(?:\.[a-zA-Z_]\w*)+)',task,re.ASCII)
    if len(set(wants))!=1 or re.search(CLI,task):return None
    from workflow import safe_path
    name=wants[0]
    targets=set()
    for key in re.findall(r'(?m)^--- (\S+\.py)$',ctx):
        for m in modules:
            if not ('/'+key).endswith('/'+m.replace('.','/')+'.py'):continue
            try:
                f=safe_path(repo,key)
                if f.stat().st_size>700000:continue
                old=ast.parse(f.read_bytes())
            except (OSError,ValueError,SyntaxError):continue
            if not any(getattr(n,'name',None)==name for n in old.body):
                targets.add(key)
    if len(targets)!=1:return None
    path=next(iter(targets))
    view=fragment_view(repo,task,'--- '+path+'\n')
    prompt='只输出一个新增函数的实现。已有代码、模块导入和包导出由系统负责。只写这个新函数，不改已有类，不用 Markdown。按以下格式返回完整代码，保留用户要求的参数和参数传递方式，直接调用模块已有实现。检查空输入、无效输入、重复值及返回类型。\n@@FUNC '+path+'\ndef '+name+'(...):\n    ...\n@@END'
    return view,prompt

def import_request(task,target):
    if not target or not re.search(r'__all__|包顶层|re-export|package root',task,re.I):return task
    m=re.search(r'(?m)^@@FUNC (\S+\.py)\ndef ([a-zA-Z]\w*)\(',target[1])
    if not m or '新增函数的实现' not in target[1]:return task
    package=PurePosixPath(m[1]).parent.name
    if not package.isidentifier() or not re.search(r'\b'+re.escape(package)+r'\b',task,re.ASCII):return task
    return task+'\nfrom '+package+' import '+m[2]+'\n'
