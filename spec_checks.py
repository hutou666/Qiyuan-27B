"""Evidence-aware checks and scoped Python edits. No fixture or evaluator imports."""
import ast
import copy
import re
import textwrap
from pathlib import PurePosixPath

CHECKS="""你负责把用户明确给出的例子写成可执行的 Python 断言。只输出 import、简单的输入赋值、3 到 6 行独立的 assert，不要函数定义、pytest、代码围栏、文件写入或解释。
首先逐字采用题面给定的输入和期望输出（数字精度、负号、大小写、空格、单位均不可擅改）。输出精度以仓库原有格式为准。如果用户仅明确给出了结果，依据代码反推合理输入，不要创造其他期望字符串。没有明确例子时，优先用新旧调用的等价关系、边界或反例验证规则。
每条写成 assert 实际调用 == 期望值。尽量只测公共函数。不要依赖虚构字段或第三方库。"""
CODE="""请直接完成 Python 仓库功能，不要输出解释或测试。输出每个需要修改的完整函数，格式如下。
@@FUNC package/example.py
def some_function(...):
    ...
@@END
同一文件中改多个函数就重复该块。保留旧参数、类型和默认值。只替换已有顶层函数时，原模块的导入和常量将自动保留。需要添加 import 可放在函数体内；如果要新增函数、调整文件级导入或同时修改多处短文件，可以改用 @@FILE 相对路径，下一行写完整代码，末尾单独一行 @@END。不要输出未修改文件。CLI 和库都需要变化时，一次给出全部改动。不可篡改测试。
逐项核对用户给的调用和输出。仅关键字参数必须写成 def f(old, *, option=None)，所有调用者使用 option=...。所有分支都必须考虑新功能，包括提前返回、空值和零。尽量复用旧算法，完整保留旧行为。改显示格式时区别数据本身、用户指定的格式及程序追加的字符，检查模块常量里的空白。整数及字符串表示的整数不能过早转换成浮点数。"""
LONG="""请只输出需要替换的已有函数或方法，每个函数一块。格式为 @@FUNC 相对路径，下一行开始写完整 def，最后单独一行 @@END。每个方法从行首开始，保留原有参数、装饰器与行为，不写 class 外壳。系统通过方法名和类定位并恢复缩进。不可重写整个文件。注意仅关键字参数必须放在 *, 之后。改类的行为时同时修改构造方法和使用参数的方法。"""
def quoted(task):
    return list(dict.fromkeys(v for v in re.findall(r'\x60([^\x60\n]{1,120})\x60',task)))[:40]

def rules(task):
    hints=[]
    examples=[x.strip() for x in re.split(r'[。\n]',task) if re.search(r'例如|示例|比如|应返回|返回值|输出为|e\.g\.|example|==|→|->',x,re.I)]
    if examples:hints.append('题面原例（优先级最高）\n'+'\n'.join(examples)[:950])
    if re.search(r'(?:仅|只)[^，。\n]{0,10}关键字|keyword.only',task,re.I):
        hints.append('接口验收：新形参使用 *, name=value，拒绝新增位置参数。不要用 *name 或 **kwargs 替代。')
    if re.search(r'命令行|python\s+-m\s+|--[a-z]',task,re.I):
        hints.append('沿调用链检查参数解析、库函数和输出；保留无参数模式的标准输出，尤其最后的换行。命令行错误遵循原有解析器的退出码。')
    if re.search(r'前缀|后缀|prefix|suffix',task,re.I):
        hints.append('检查转换顺序与大小写。用户要求原样保留的内容不得参与转换。规范化后仍需区分不同原始值。')
    if re.search(r'csv|tsv|表格',task,re.I):
        hints.append('标准库文本序列化器可能要求实现 write 的文本流，例如 io.StringIO。检查序列化后的结尾并确保只输出一次记录分隔符。')
    flags=list(dict.fromkeys(re.findall(r'(?<![A-Za-z0-9_])(\w+)\s*=\s*True\b',task,re.ASCII)))
    if flags:hints.append('新增功能自测必须明确启用 '+', '.join(v+'=True' for v in flags)+'。')
    return '\n'.join(hints)

def named_class(task):
    return set(re.findall(r'\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*\.([A-Z]\w*)\b',task,re.ASCII))

def concise(context,task):
    """Remove long example docstrings from read context, never from the repository."""
    parts=re.split(r'(?m)^--- ([^\n]+)\n',context)
    chunks=[]
    for name,src in zip(parts[1::2],parts[2::2]):
        if not src.strip():continue
        if src.startswith('[excerpt,'):
            chunks.append('--- '+name+'\n'+src)
            continue
        try:tree=ast.parse(src)
        except SyntaxError:continue
        definitions=[f for f in tree.body if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
        if not definitions and len(src)>2000:continue
        for node in ast.walk(tree):
            if isinstance(node,(ast.Module,ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)) and ast.get_docstring(node,clean=False) is not None:
                node.body=node.body[1:] or [ast.Pass()]
        chunks.append('--- '+name+'\n'+ast.unparse(tree))
    return '\n'.join(chunks)[:9500] or context

def explicit_examples(task):
    """Extract literal function(input) -> value examples, without evaluating task text."""
    from package_edits import fenced
    result=fenced(task)
    for line in task.splitlines():
        text=line.strip().strip('\x60').replace('\x60','')
        text=re.sub(r'^(?:例如|示例|例子|example|[-*])\s*[：:]?\s*','',text,flags=re.I)
        if len(text)>520:continue
        sides=re.split(r'\s*(?:==|->|=>|→|应返回|返回值为)\s*',text,maxsplit=1)
        if len(sides)!=2:continue
        try:
            lhs=ast.parse(sides[0],mode='eval').body
            rhs=ast.literal_eval(sides[1].strip().rstrip('。'))
            if not isinstance(lhs,ast.Call) or not isinstance(lhs.func,ast.Attribute):continue
            target=ast.unparse(lhs.func)
            if not re.fullmatch(r'[A-Za-z]\w*(?:\.[A-Za-z]\w*)+',target):continue
            if any(k.arg is None for k in lhs.keywords):continue
            for v in [*lhs.args,*(k.value for k in lhs.keywords)]:ast.literal_eval(v)
            result.append('import '+target.rsplit('.',1)[0]+'\nassert '+ast.unparse(lhs)+' == '+repr(rhs))
        except (ValueError,TypeError,SyntaxError,RecursionError):continue
    return list(dict.fromkeys(result))[:8]

def checks(task, response):
    """Separate copied examples from model hypotheses and report actual values."""
    import_lines=[]; assignments=[]; pairs=[]; ignored=[]
    literals=quoted(task)
    examples=explicit_examples(task)
    strict=bool(literals and re.search('比如|例如|示例|example',task,re.I))
    def scan(source,exact=False):
        try:tree=ast.parse(source)
        except (ValueError,SyntaxError):return
        body=tree.body[:]
        for n in body:
            if isinstance(n,ast.FunctionDef) and n.name.startswith('test') and not n.args.args and not n.decorator_list:
                body.extend(n.body)
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                if (isinstance(n,ast.ImportFrom) and (n.level or n.module in ('pytest','__future__'))) or any(x.name=='pytest' for x in n.names):continue
                import_lines.append(ast.unparse(n))
            elif isinstance(n,ast.Assign) and all(isinstance(t,ast.Name) for t in n.targets):assignments.append(ast.unparse(n))
            elif isinstance(n,ast.Assert):
                test=n.test
                if isinstance(test,ast.Compare) and len(test.ops)==1 and isinstance(test.ops[0],ast.Eq):
                    left,right=test.left,test.comparators[0]
                else:left,right=ast.Call(func=ast.Name(id='bool',ctx=ast.Load()),args=[test],keywords=[]),ast.Constant(True)
                if not any(isinstance(x,ast.Call) for x in ast.walk(left)) and not any(isinstance(x,ast.Name) for x in ast.walk(left)):continue
                val=right.value if isinstance(right,ast.Constant) else None
                if strict and not exact and isinstance(val,str) and val and val not in literals:
                    ignored.append(ast.unparse(n)[:250]);continue
                label='explicit' if exact else ('quoted-output' if isinstance(val,str) and val in literals else 'hypothesis')
                item=(ast.unparse(left),ast.unparse(right),label)
                if item[:2] not in [p[:2] for p in pairs]:pairs.append(item)
    for example in examples:scan(example,True)
    scan(response)
    pairs=pairs[:9]
    if not pairs:return '',[],ignored
    if any(label=='explicit' for _,_,label in pairs):
        # Extra guesses must not block imports or setup for a literal task example.
        trusted=[item for item in pairs if item[2]=='explicit']
        ignored.extend(l+' == '+r for l,r,b in pairs if b!='explicit')
        pairs=trusted
        assignments=[]
        import_lines=[ex.splitlines()[0] for ex in examples]
    summary=[{'call':l,'expected':r,'basis':b} for l,r,b in pairs]
    program='\n'.join(dict.fromkeys(import_lines+assignments))+'\n_qy_bad=0\n'
    for i,(l,r,basis) in enumerate(pairs):
        program+=f"""try:
    _qy_output=({l})
    _qy_want=({r})
    if _qy_output!=_qy_want:
        _qy_bad+=1
        print('FAIL {i} {basis}', 'actual=',repr(_qy_output)[:120], 'expected=',repr(_qy_want)[:120])
    else:
        print('_QY_ASSERT_OK_ {i} {basis}')
except Exception as _qy_exc:
    _qy_bad+=1
    print('FAIL {i} {basis}',type(_qy_exc).__name__,str(_qy_exc)[:120])
"""
    program+="if _qy_bad: raise AssertionError('Unmet examples: '+str(_qy_bad))\n"
    compile(program,'<feature-check>','exec')
    return program,summary,ignored

def replace_functions(src,fragment,task):
    """Replace complete existing definitions by name; keep untouched code and docs."""
    base=ast.parse(src)
    selected=named_class(task)
    defs=[(f,None) for f in base.body if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef))]
    for cls in base.body:
        if isinstance(cls,ast.ClassDef):
            defs.extend((f,cls.name) for f in cls.body if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)))
    proposal=ast.parse(textwrap.dedent(fragment))
    repairs=[];seen=set()
    for new in proposal.body:
        if not isinstance(new,(ast.FunctionDef,ast.AsyncFunctionDef)) or new.decorator_list:
            raise ValueError('Use only existing functions, no imports or decorators outside the function')
        options=[(f,c) for f,c in defs if f.name==new.name and type(f)==type(new)]
        if len(options)>1:options=[(f,c) for f,c in options if c in selected]
        if len(options)!=1 or new.name in seen:raise ValueError('No unique function '+new.name+'; use @@EDIT or @@FILE')
        seen.add(new.name)
        old,_=options[0]
        if ast.get_docstring(new,clean=False) is not None:new.body.pop(0)
        if ast.get_docstring(old,clean=False) is not None:new.body.insert(0,old.body[0])
        if not new.body:raise ValueError('Empty function')
        if ast.dump(old.args)==ast.dump(new.args) and all(ast.dump(a)==ast.dump(b) for a,b in zip(old.body,new.body)) and len(old.body)==len(new.body):
            continue
        text=ast.unparse(new)
        repairs.append((old.lineno-1,old.end_lineno,textwrap.indent(text,' '*old.col_offset)+'\n'))
    lines=src.splitlines(keepends=True)
    for start,end,text in sorted(repairs,reverse=True):lines[start:end]=[text]
    out=''.join(lines)
    compile(out,'<proposed-function>','exec')
    return out

def edit(repo,raw,task,parse,safe_path,log):
    # Validate every filename and syntax before persisting any part of the reply.
    if '@@FUNC ' not in raw:
        from package_edits import exports
        return exports(repo,parse(repo,raw,ignore_tests=True,log=log),task,safe_path)
    blocks=list(re.finditer(r'(?ms)^@@(FUNC|FILE|EDIT)[ \t]+([^\s]+)[ \t]*\n(.*?)^@@END[ \t]*$',raw))
    if not blocks or len(blocks)>10 or len(blocks)!=len(re.findall(r'(?m)^@@(?:FUNC|FILE|EDIT|DELETE)\b',raw)):
        raise ValueError('Complete each @@FUNC with its own @@END')
    updates={}
    remaining=[]
    for block in blocks:
        mode,path,code=block.groups()
        if mode!='FUNC':
            remaining.append(block[0]);continue
        p=safe_path(repo,path)
        if not p.is_file():raise ValueError('Need existing file '+path)
        src=updates[path].decode() if path in updates else p.read_text('utf8')
        from loose_functions import merge
        if re.match(r'\s*class\s+',code):
            from package_edits import merge_class
            updates[path]=merge_class(src,code,task).encode()
        else:updates[path]=merge(src,code,task,replace_functions).encode()
    if remaining:
        extra=parse(repo,'\n'.join(remaining),ignore_tests=True,log=log)
        if updates.keys() & extra.keys():raise ValueError('Use one edit mode per file')
        updates.update(extra)
    from package_edits import exports
    return exports(repo,updates,task,safe_path)

def compare_progress(text):
    failed=len(re.findall(r'(?m)^FAIL \d+ ',text))
    passed=len(re.findall(r'(?m)^_QY_ASSERT_OK_ \d+ ',text))
    return passed if passed or failed else -1

