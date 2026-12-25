"""Small differential checks derived only from the public task and repository.

The controller parses source, never imports the repository. The data-only requests below
run in Checks' fresh task process. A missing dependency, unsupported signature or timeout
is explicitly inconclusive. New API tests and legacy compatibility are distinct.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re

from focus_behavior import check_protected, compare, freeze, protected_examples
from focus_edit import shape
from repository_map import FN, module_name


WORD = r'[A-Za-z_][A-Za-z_0-9]*'
KW = re.compile(r'仅(?:限|允许|支持|能|可|接受|用)?(?:以|使用|通过)?关键字|只(?:能|允许|接受|可)(?:以|使用|通过)?关键字|'
                r'\bkeyword[- ]only\b', re.I | re.ASCII)
NEST = re.compile(r'嵌套|\bnest(?:ed|ing)\b|\bre-?entrant\b', re.I | re.ASCII)
RESTORE = re.compile(r'恢复|还原|退出.*(?:原先|原来)|restor|prior state|outer state', re.I)
NUM_RANGE = re.compile(r'(?<![\w.])(-?\d{1,7})\s*(?:至|到|~|…|–|\.\.|to|through)\s*(-?\d{1,7})(?!\w|\.\d)',re.I|re.ASCII)
PARAM = re.compile(r'\b('+WORD+r')\s*=(?!=)\s*(True|False|None|-?(?:0|[1-9]\d{0,8}))(?!\w|\.\d)',re.ASCII)


def words(text):
    return set(re.findall(WORD,text))


def change_requested(task, name):
    """A request to remove a parameter must not authorize disappearance of its owner."""
    short = name.split('.')[-1]
    for clause in re.split(r'[。；;\n！？]|(?<=[.!?])\s+', task):
        if re.search(r'\b(?:not|no|never|avoid|without|keep)\b|n.t\b|禁止|不要|不允许|不可|勿|避免|保留',clause,re.I|re.ASCII):
            continue
        action = (r'(?:\b(?:rename|remove|delete|replace|drop)\s+(?:(?:the|deprecated|old|method|class|function|api)\s+)*'
                  r'|(?:删除|移除|重命名|更名|替换|废弃)\s*(?:(?:原有|旧的?|方法|接口|函数|类)\s*)*)')
        obj=r'((?:'+WORD+r'\.)*'+re.escape(short)+r')(?!\w|\.[a-zA-Z_])'
        for pattern in (action+r'[\x60"\x27]?'+obj,
                        r'(?<![\w.])'+obj+r'[\x60"\x27]*\s*(?:重命名|改名|更名|替换)为'):
            for found in re.finditer(pattern,clause,re.ASCII|re.I):
                target=found[1]
                if not (target==short or target==name or target.endswith('.'+name)):
                    continue
                if re.match(r'[\x60"\x27]*\s*(?:的|所用|中|内|参数|[’\x27]s|argument|parameter|option|flag)',
                            clause[found.end():],re.I):
                    continue
                return True
    return False


def parameters(fn):
    return {a.arg for a in (*fn.args.posonlyargs,*fn.args.args,*fn.args.kwonlyargs)}


def calls(fn,changed=()):
    """Represent valid call shapes, with no evaluation of defaults or argument values."""
    a=fn.args
    pos=a.posonlyargs+a.args
    required=len(pos)-len(a.defaults)
    kw=[n.arg for n,v in zip(a.kwonlyargs,a.kw_defaults) if v is None]
    shapes=[(required,kw),(len(pos),[n.arg for n in a.kwonlyargs])]
    # Bind the receiver positionally, as a bound method would.
    prefix=max(len(a.posonlyargs),int(bool(pos and pos[0].arg in ('self','cls'))))
    shapes.append((prefix,[n.arg for n in pos[prefix:]]+kw))
    if a.vararg:
        shapes.append((len(pos)+1,kw))
    if a.kwarg:
        extra='_extra_option'
        while extra in parameters(fn):
            extra+='_'
        shapes.append((required,[*kw,extra]))
    return [{'n':n,'keys':keys} for n,keys in shapes if n<=48 and len(keys)<=48 and
            not set(changed).intersection([*keys,*(p.arg for p in pos[:n])])]


def public(name):
    return all(not p.startswith('_') or p in ('__init__','__call__','__enter__','__exit__',
               '__iter__','__next__','__aenter__','__aexit__') for p in name.split('.'))


def incompatible(before,after):
    if not isinstance(after,FN):
        return True
    a,b=before.args,after.args
    left=[x.arg for x in a.posonlyargs+a.args]
    right=[x.arg for x in b.posonlyargs+b.args]
    return (left != right[:len(left)] or len(right)-len(b.defaults)>len(left)-len(a.defaults)
            or len(b.posonlyargs)>len(a.posonlyargs) or (a.vararg and not b.vararg) or (a.kwarg and not b.kwarg)
            or not {k.arg for k in a.kwonlyargs} <= parameters(after)
            or not {k.arg for k,v in zip(b.kwonlyargs,b.kw_defaults) if v is None}
               <= {k.arg for k,v in zip(a.kwonlyargs,a.kw_defaults) if v is None})


def explicit_options(task):
    """Anchor only literal defaults next to a positive declaration. Never infer them from examples."""
    options={}
    for phrase in re.split(r'[。；;\n]|(?<=[.!?])\s+',task):
        match=KW.search(phrase)
        if re.search(r'不(?:再|是|应|要求|需|用|得|允许)|无需|禁止|避免|不必|不要|\b(?:not|no|avoid|without|never)\b',
                     phrase,re.I|re.ASCII):
            continue
        # A requested Python signature with a bare * also specifies keyword-only arguments.
        if re.search(r'增加|添加|新增|提供|实现|\b(?:add|implement|expose|introduce|provide)\b',phrase,re.I|re.ASCII):
            for sig in re.finditer(r'(?<!\w)('+WORD+r')\s*\((?:[^()]{0,240}?,)?\s*\*\s*,([^()]{1,200})\)',
                                   phrase,re.ASCII):
                for item in sig[2].split(','):
                    m=PARAM.fullmatch(item.strip())
                    if m:
                        options.setdefault(m[1],[]).append((ast.literal_eval(m[2]),{sig[1]}))
        if not match:
            continue
        left,right=phrase[:match.start()],phrase[match.end():]
        prefix=re.compile(r'[\s\x60"\x27]*(?:(?:的|参数|可选|新|argument|parameter|option|named|flag)s?[\s\x60"\x27]*)*',re.I|re.ASCII)
        join=re.compile(r'[\s\x60"\x27]*(?:、|，|,|和|与|and)\s*(?:and\s+)?[\x60"\x27]*',re.ASCII|re.I)
        pos=prefix.match(right).end()
        matches=[]
        while len(matches)<5:
            item=PARAM.match(right,pos)
            if not item:
                break
            matches.append(item)
            following=join.match(right,item.end())
            if not following:
                break
            pos=following.end()
        if not matches:
            # "make option=3 keyword-only" or "让 option=3 仅限关键字".
            found=list(PARAM.finditer(left))
            if len(found)==1 and not left[found[0].end():].strip(' \x60"\'为'):
                matches=found
        for m in matches:
            options.setdefault(m[1],[]).append((ast.literal_eval(m[2]),words(phrase)))
    return [(p,values[0][0],set.union(*(v[1] for v in values))) for p,values in options.items()
            if len({(type(v[0]),v[0]) for v in values})==1]


def integer_domain(task, value):
    """Skip vague constraints, ambiguous ranges and unspecified error types."""
    spans={pair for sentence in re.split(r'[。；;\n]|(?<=[.!?])\s+',task)
           if re.search(r'整数|\bintegers?\b',sentence,re.I|re.ASCII)
           for pair in NUM_RANGE.findall(sentence)}
    if (type(value) is not int or len(spans)!=1 or not re.search(r'整数|\bintegers?\b',task,re.I|re.ASCII)
            or not re.search(r'拒绝.{0,10}布尔|布尔.{0,12}(?:拒绝|不允许|无效)|不(?:接受|允许|含|包括)布尔|'
                             r'(?:reject|exclude|not|except|no)\w*\s+bool',task,re.I|re.ASCII)
            or not re.search(r'(?:布尔|类型|\bbool\w*|\btype\w*)[^。；;\n]{0,52}?\bTypeError\b',task,re.I|re.ASCII)
            or not re.search(r'(?:越界|超出|范围外|\bout[- ]of[- ](?:range|bounds)|\boutside)[^。；;\n]{0,38}?\bValueError\b',
                             task,re.I|re.ASCII)):
        return None
    lo,hi=map(int,next(iter(spans)))
    if lo<=value<=hi and lo<hi and max(abs(lo),abs(hi))<=1000:
        return [lo,hi]
    return None


def mandatory(task,entry,arg):
    """Restrict strong decisions to entry lists in a positive option declaration."""
    for clause in re.split(r'[。；;\n]|(?<=[.!?])\s+',task):
        kw=KW.search(clause)
        if not kw or not any(a==arg and entry in terms for a,_,terms in explicit_options(clause)):
            continue
        head=clause[:kw.start()].strip()
        # A helper named as an example, consumer, or implementation detail is not a target.
        if re.search(r'例如|参照|参考|通过调用|内部|经由|\b(?:using|via|example|helper|internally)\b',
                     clause,re.I|re.ASCII):
            continue
        if (entry in words(head) and re.search(r'(?:为|给|在).+(?:新增|添加|增加|支持|改为)|'
                                              r'\b(?:give|add to|extend|expose on)\b',head,re.I|re.ASCII)):
            return True
        if re.search(r'^(?:please\s+)?add\s+',head,re.I) and re.search(
                r'\bto\s+[^,;.]{0,85}?\b'+re.escape(entry)+r'\b',clause[kw.end():],re.I|re.ASCII):
            return True
    return False


def changed_parameters(task,name,fn,options):
    """A deliberate parameter migration still has to leave the callable itself usable."""
    owner,_,method=name.rpartition('.')
    entry=owner if method=='__init__' else method
    changed={arg for arg,value,entries in options if entry in entries and arg in parameters(fn)}
    for clause in re.split(r'[。；;\n]|(?<=[.!?])\s+',task):
        if entry not in words(clause) or re.search(r'保留|不|勿|禁止|\b(?:not|never|keep|avoid)\b',clause,re.I|re.ASCII):
            continue
        for arg in parameters(fn)-{'self','cls'}:
            key=r'(?<!\w)'+re.escape(arg)+r'(?!\w)'
            if re.search(r'(?:\b(?:remove|drop|rename|delete)\s+(?:the )?(?:parameter|argument|option)\s+|'
                         r'(?:移除|删除|重命名).{0,45}?参数\s*)[\x60]*'+key,clause,re.I|re.ASCII):
                changed.add(arg)
    return changed


def instructions(task):
    lines=[]
    # Simple signatures are already visible in the task and checked independently.
    # Reserve prompt space for a specific interaction that an ordinary example can miss.
    if re.search(r'构造|工厂|多入口|多个入口|已有实例|\b(?:constructor|factory|wrapper|multiple entry points)\b',
                 task,re.I|re.ASCII):
        for name,default,_ in explicit_options(task):
            lines.append(f'按题面逐个入口核对 {name}={default!r} 的参数位置、默认值、校验和向下传递。'
                         '检查直接构造与间接调用，包括已有对象、其他实现类和重复调用。')
    if NEST.search(task) and RESTORE.search(task):
        lines.append('逐层记录进入前的状态，在正常与异常退出时恢复本层进入之前的值。')
    if re.search(r'原样保留|保持原样|verbatim|unchanged',task,re.I) and re.search(
            r'内部|里面|嵌套|inside|within|nested',task,re.I):
        lines.append('保护范围内若还含可变换的内容，核对选项开关、范围边界和相邻片段，避免二次处理。')
    return lines


@dataclass
class Outcome:
    errors: list[str] = field(default_factory=list)
    confirmed: set[str] = field(default_factory=set)
    unknown: list[str] = field(default_factory=list)
    feedback: list[str] = field(default_factory=list)


def _spec(path,name,kind,**args):
    return dict(path=path, module=module_name(path), name=name, kind=kind, **args)


def _locations(path,raw):
    if not raw or not path.endswith('.py'):
        return {}
    try:
        return shape(ast.parse(raw))
    except (ValueError,SyntaxError,RecursionError):
        return {}


def public_obligations(task, path, prior, after):
    """Create pairwise checks for changed old bindings and explicit task behavior."""
    before=_locations(path,prior)
    current=_locations(path,after)
    named=words(task)
    options=explicit_options(task)
    for name,old in before.items():
        if not public(name) or change_requested(task,name):
            continue
        new=current.get(name)
        if new is None or (isinstance(old,FN) and incompatible(old,new)):
            changed=changed_parameters(task,name,old,options) if isinstance(old,FN) else ()
            yield _spec(path,name,'old',calls=calls(old,changed) if isinstance(old,FN) else [])
    nested=NEST.search(task) and RESTORE.search(task)
    for name,fn in current.items():
        if not isinstance(fn,FN) or not public(name):
            continue
        owner,_,method=name.rpartition('.')
        target=owner if method=='__init__' else method
        for arg,default,entries in options:
            old=before.get(name)
            if (target in entries and arg in parameters(fn) and
                    (not isinstance(old,FN) or arg not in parameters(old) or arg in changed_parameters(task,name,old,options))):
                yield _spec(path,name,'keyword',arg=arg,default=default,prior=isinstance(old,FN),
                            domain=integer_domain(task,default))
        asynchronous=isinstance(fn,ast.AsyncFunctionDef)
        decorator='asynccontextmanager' if asynchronous else 'contextmanager'
        if nested and owner and method in named and any(
                getattr(d,'id',getattr(d,'attr',None))==decorator for d in fn.decorator_list):
            flags={n.attr for n in ast.walk(fn) if isinstance(n,ast.Attribute) and
                   isinstance(n.value,ast.Name) and n.value.id=='self' and n.attr in named}
            for flag in sorted(flags)[:2]:
                yield _spec(path,name,'restore',field=flag,asynchronous=asynchronous)


def label(spec):
    return f"{spec['path']} {spec['name']} {spec['kind']} {spec.get('arg',spec.get('field',''))}".strip()


def _public_targets(task,initial):
    """Freeze explicit entry points found in public code, so an untouched wrapper cannot disappear."""
    targets=[target for option in explicit_options(task) for target in _entry_targets(task,initial,option)]
    return targets+list(_export_targets(task,initial))


def _export_targets(task,initial):
    """Only import locations named in the task and present in the repository are eligible."""
    module=r'('+WORD+r'(?:\.'+WORD+r')*)'
    pair=module+r'\s*(?:和|与|、|以及|\band\b)\s*'+module
    patterns=(r'从\s*'+pair+r'\s*(?:两处|均|同时|都可以|都能)?导入的?同一(?:个|份)?\s*('+WORD+r')',
              r'\b(?:import|export|expose|re-export)\s+(?:the )?same\s+('+WORD+r')\s+'
              r'(?:from|in|at)\s+(?:both\s+)?'+pair)
    locations={}
    for path in initial.index.catalog:
        if path.endswith('.py'):
            locations.setdefault(module_name(path),[]).append(path)
    for clause in re.split(r'[。；;\n]|(?<=[.!?])\s+',task.replace(chr(96),'')):
        if re.search(r'不|禁止|无需|\b(?:not|avoid|never|without)\b',clause,re.I|re.ASCII):
            continue
        for idx,pattern in enumerate(patterns):
            found=re.search(pattern,clause,re.I|re.ASCII)
            if not found:
                continue
            first,second,name=found.groups() if not idx else (found[2],found[3],found[1])
            if first==second or any(len(locations.get(k,[]))!=1 for k in (first,second)):
                continue
            yield _spec(locations[first][0],name,'identity',peer=second,path2=locations[second][0])


def _entry_targets(task,initial,option):
    param,default,named=option
    targets={}
    for path,src in initial.sources.items():
        if not path.endswith('.py'):
            continue
        for name,fn in _locations(path,src).items():
            if not isinstance(fn,FN) or not public(name):
                continue
            owner,_,method=name.rpartition('.')
            entry=owner if method=='__init__' else method
            if (entry not in named or entry==param or
                    (owner and method!='__init__' and owner not in named) or
                    fn.lineno not in initial.visible.get(path,set()) or param in parameters(fn)):
                continue
            # Do not charge an implementation dependency merely mentioned after the request.
            if method=='__init__' and not re.search(r'构造|constructor|__init__|\binit\b',task,re.I):
                continue
            spec=_spec(path,name,'keyword',arg=param,default=default,domain=integer_domain(task,default),prior=True)
            targets.setdefault(entry,[]).append(spec)
    return [v[0] for v in targets.values() if len(v)==1]


class ContractAudit:
    """One public task, immutable originals, independently observed alternative worktrees."""
    def __init__(self,task,initial,checks):
        self.task=task
        self.checks=checks
        self.targets=_public_targets(task,initial)
        self.baseline={}
        self.samples=None
        self.data={}

    def evaluate(self,repo,original,current,examples=()):
        items={label(s):s for s in self.targets}
        for path,data in current.items():
            if not data:
                # A file deletion is separately authorized by exact path in the edit parser.
                continue
            for s in public_obligations(self.task,path,original.get(path),data):
                items[label(s)]=s
        result=Outcome()
        valid=[s for s in items.values() if s['module'] and all(k.isidentifier() for k in s['module'].split('.'))
               and not s['module'].endswith('__main__')]
        pending=sorted(valid,key=lambda s:(s['kind']!='old',label(s)))
        requests=pending[:12]
        if self.samples is None:
            self.protected=protected_examples(self.task,requests,examples,self.checks)
            self.samples=freeze(self.task,self.checks,requests,examples)
        if len(pending)>len(requests):
            result.unknown.append('过多改动，需要核对其余公开入口')
        for s in pending[12:]:
            if s['kind']=='old':
                result.errors.append('无法同时复核大量既有接口变更，请缩小修改范围。')
                break
        legacy=[s for s in requests if s['kind']=='old' and label(s) not in self.baseline]
        for s,row in zip(legacy,self.checks.observe(self.checks.repo,legacy,'original')):
            self.baseline[label(s)]=row
        for s,(state,detail) in zip(requests,self.checks.observe(repo,requests,'candidate')):
            k=label(s)
            entry=s['path']+' '+s['name']
            if s['kind']=='old' and self.baseline[k][0]!='pass':
                result.unknown.append(entry+' 原版调用形式无法确认')
            elif state=='pass':
                result.confirmed.add(k)
            elif state=='unknown':
                result.unknown.append(entry+' '+detail)
            elif (s['kind']=='keyword' and s in self.targets and '缺少参数' in detail
                  and not mandatory(self.task,(s['name'].removesuffix('.__init__')).split('.')[-1],s['arg'])):
                # A named helper might be context, not an independent target. Require a second look.
                result.feedback.append(entry+' '+detail+'，核实题面是否要求这一入口')
            else:
                result.errors.append(entry+' '+detail)
        compare(self.checks,repo,self.samples,self.data,result)
        check_protected(repo,self.checks,self.protected,result)
        return result
