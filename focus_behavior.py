"""Find *inputs* in the project's own public calls. No test is edited or transplanted.

Only explicit task requirements determine the relation to check. Old behavior is
compared only if the task asks to preserve it. Never take expected values from a
proposed patch or its example. Skip dynamic calls and unsupported objects.
"""
from __future__ import annotations

import ast
import re

from repository_map import bindings, target


KEEP = re.compile(r'(?:保持|保留|兼容|沿用)(?:原有|原来|原先|已有|之前|旧)?(?:的)?'
                  r'(?:无参数形式|无参调用|默认|不传参|省略参数)(?:时的?|调用的?)?(?:输出|结果|行为|语义)|'
                  r'(?:原有|旧|默认)(?:调用|行为|输出|语义|结果)(?:必须|应当|应|保持)?不变|'
                  r'\b(?:preserve|retain|keep|maintain)\s+(?:the\s+)?(?:previous\s+|original\s+|old\s+)?'
                  r'default (?:behavior|behaviour|semantics|result|output)s?\b|'
                  r'\bdefault (?:behavior|behaviour|output) (?:must |should |is |remains? )*(?:remain )?unchanged\b',
                  re.I|re.ASCII)
MIX = re.compile(r'交替.{0,30}(?:互不影响|不应影响|互不干扰|相互独立)|'
                 r'(?:interleav\w*|alternat\w*).{0,64}(?:independent|not affect|no (?:interaction|leak))',re.I)
SKIP = re.compile(r'不(?:应|再|必|用|得|需要)?(?:保持|保留|兼容|沿用)|随机|时间戳|非确定|副作用|有状态|'
                  r'\b(?:not (?:keep|preserve|maintain)|random\w*|timestamp|nondeterministic|stateful|side effects?)\b',
                  re.I|re.ASCII)


def literal(node):
    if (sum(1 for _ in ast.walk(node))>30 or
            not all(isinstance(n,(ast.Tuple,ast.List,ast.Dict,ast.Constant,ast.Load,ast.UnaryOp,ast.USub,ast.UAdd))
                    for n in ast.walk(node))):
        raise ValueError('dynamic expression')
    value=ast.literal_eval(node)
    if len(ascii(value))>230:
        raise ValueError('oversize input')
    return value


def calls_in(path,source,targets):
    try:
        tree=ast.parse(source)
        names=bindings(path,tree)
        # Shadowing makes a local spelling ambiguous, even with a matching top-level import.
        for n in ast.walk(tree):
            if isinstance(n,ast.arg):
                names.pop(n.arg,None)
            elif isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del)):
                names.pop(n.id,None)
        for call in ast.walk(tree):
            if not isinstance(call,ast.Call) or len(call.args)+len(call.keywords)>6:
                continue
            name=target(call,names)
            if name not in targets or any(not k.arg for k in call.keywords):
                continue
            try:
                args=[literal(n) for n in call.args]
                kwargs={k.arg:literal(k.value) for k in call.keywords}
                if len(kwargs)!=len(call.keywords) or len(ascii((args,kwargs)))>400:
                    continue
                yield name,args,kwargs
            except (ValueError,TypeError,OverflowError):
                continue
    except (ValueError,TypeError,SyntaxError,RecursionError,UnicodeError,OverflowError):
        return


def freeze(task,checks,targets,examples):
    """One small, stable set of direct calls for all alternatives, including the original."""
    keep=bool(KEEP.search(task) and not SKIP.search(task))
    mix=bool(MIX.search(task) and not SKIP.search(task))
    groups={}
    for s in targets:
        if s['kind']!='keyword' or '.' in s['name'] or not s['module']:
            continue
        name=s['module']+'.'+s['name']
        groups.setdefault(name,[]).append(s)
    if not groups or SKIP.search(task):
        return []
    def sources():
        for i,example in enumerate(examples):
            yield 'example'+str(i)+'.py',example
        total=0
        for path in (checks.selected or checks.public_modules)[:24]:
            try:
                p=checks.repo/path
                if p.stat().st_size>160000:
                    continue
                total+=p.stat().st_size
                if total>480000:
                    break
                yield path,p.read_text('utf8')
            except (OSError,UnicodeError):
                continue
    found={}
    for path,source in sources():
        for name,args,kw in calls_in(path,source,groups):
            group=groups[name]
            base={k:v for k,v in kw.items() if k not in {t['arg'] for t in group}}
            for item in group:
                default=item['default']
                variations=[]
                if mix:
                    if type(default) is bool:
                        variations=[not default]
                    elif item.get('domain'):
                        variations=[v for v in item['domain'] if v!=default][:1]
                sample=dict(item,kind='sample',args=args,kwargs=base,alternate=variations,
                            preserve=keep and item.get('prior',False))
                k=(name,item['arg'],ascii((args,base)))
                if k not in found:
                    found[k]=sample
                if len(found)>=12:
                    break
        if len(found)>=12:
            break
    ordered=[]
    for name in sorted(groups):
        ordered.extend([v for k,v in found.items() if k[0]==name][:2])
    return ordered[:4]


def describe(r):
    return (r['path']+' '+r['name']+'('+', '.join(
        [repr(v) for v in r['args']]+[k+'='+repr(v) for k,v in r['kwargs'].items()])+') '+r['arg'])


def protected_examples(task,targets,examples,checks):
    """Nest observed tokens only if the original grammar recognizes the new outer token.

    The example supplies text, never its expected output. The existing public patterns
    define the boundaries. Do not invent delimiters or assume a shape from the project.
    """
    if (not re.search(r'正则|regex|regular expression',task,re.I)
            or not re.search(r'原样保留|保持原样|unchanged|verbatim',task,re.I)
            or not re.search(r'内部|里面|内含|嵌套|inside|within|nested',task,re.I)):
        return []
    owners=sorted(set(re.findall(r'\b[A-Z][A-Za-z_0-9]*\b',task,re.ASCII)))[:24]
    for item in targets:
        arg=item.get('arg','')
        if item['kind']!='keyword' or '.' in item['name'] or type(item['default']) is not bool:
            continue
        alternate=not item['default']
        switch=r'(?<!\w)'+re.escape(arg)+r'\s*=\s*'+str(alternate)+r'(?!\w)'
        clauses=re.split(r'[。；;\n]|(?<=[.!?])\s+',task)
        keep=[c for c in clauses if re.search(switch,c,re.ASCII) and
              re.search(r'原样保留|保持原样|unchanged|verbatim',c,re.I) and
              not re.search(r'不要|不应|不能|无须|\b(?:not|never|avoid)\b',c,re.I|re.ASCII)]
        if not keep:
            continue
        paths={item['module']+'.'+item['name']}
        for e in targets:
            if e['kind']=='identity' and e['name']==item['name'] and item['module'] in (e['module'],e['peer']):
                paths.update(m+'.'+item['name'] for m in (e['module'],e['peer']))
        seeds=[]
        for source in examples:
            for _,args,kw in calls_in('example.py',source,paths):
                if (len(args)==1 and type(args[0]) is str and 0<len(args[0])<=120
                        and set(kw)<={arg} and args[0] not in seeds):
                    seeds.append(args[0])
        if not seeds:
            continue
        req=dict(item,kind='grammar',owners=owners,seeds=seeds[:5])
        code,body=checks.observe(checks.repo,[req],'grammar-original')[0]
        if code!='pass':
            continue
        try:
            tokens=ast.literal_eval(body)
            if (not isinstance(tokens,list) or len(tokens)>6 or
                    any(not isinstance(t,tuple) or len(t)!=3 or not all(
                        type(v) is str and 0<len(v)<=96 for v in t) for t in tokens)):
                continue
        except (ValueError,SyntaxError,RecursionError):
            continue
        if tokens:
            return [dict(item,kind='protected',tokens=tokens)]
    return []


def check_protected(repo,checks,specs,outcome):
    for spec,row in zip(specs,checks.observe(repo,specs,'protected-candidate')):
        name=spec['path']+' '+spec['name']+' '+spec['arg']
        if row[0]=='pass':
            outcome.confirmed.add(name+' protected')
        elif row[0]=='broken' and checks.observe(repo,[spec],'protected-recheck')[0]==row:
            outcome.errors.append(name+' '+row[1])
        else:
            outcome.unknown.append(name+' 保护范围未能确认')


def compare(checks,repo,samples,baselines,outcome):
    """Only a reproducible difference can disqualify a candidate."""
    if not samples:
        return
    old=[dict(s,kind='sample_old') for s in samples
         if s['preserve'] and describe(s) not in baselines]
    for s,row in zip(old,checks.observe(checks.repo,old,'behavior-original')):
        baselines[describe(s)]=row
    changed=[]
    for sample,(state,detail) in zip(samples,checks.observe(repo,samples,'behavior-candidate')):
        name=describe(sample)
        before=baselines.get(name)
        if state=='broken':
            changed.append((sample,detail,None,None))
        elif state!='pass':
            outcome.unknown.append(name+' '+detail)
        elif before and before[0]=='pass' and detail!=before[1]:
            difference='省略新参数后原版返回 '+before[1][65:]+'，现返回 '+detail[65:]
            changed.append((sample,difference,before[1],detail))
        else:
            outcome.confirmed.add(name+' default')
            if before:
                if before[0]=='pass':
                    outcome.confirmed.add(name+' preserved')
                else:
                    outcome.unknown.append(name+' 不能在原版独立复现')
    for sample,detail,old_value,new_value in changed:
        name=describe(sample)
        state,note=checks.observe(repo,[sample],'behavior-recheck')[0]
        if old_value is not None:
            baseline=checks.observe(checks.repo,[dict(sample,kind='sample_old')],'behavior-control')[0]
            repeated=(state=='pass' and tuple(baseline)==('pass',old_value) and note==new_value)
        else:
            repeated=(state=='broken' and note==detail)
        if repeated:
            outcome.errors.append(name+' '+detail)
        else:
            outcome.unknown.append(name+' 隔离复测不一致')
