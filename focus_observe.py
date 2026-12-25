"""Runtime side of the public contract checks. Executed in disposable task copies only."""
from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import sys


def legacy(obj, calls):
    if not callable(obj):
        return 'broken', '原可调用对象已不可调用'
    if not calls:
        return 'pass', 'callable'
    sig = inspect.signature(obj)
    for shape in calls:
        try:
            sig.bind(*([None]*shape['n']), **dict.fromkeys(shape['keys']))
        except TypeError as error:
            return 'broken', f'原调用形式不再接受，位置参数数目 {shape["n"]}，关键字 {shape["keys"]}，{error}'
    return 'pass', 'bind'


def integer_calls(obj, arg, low, high):
    """Use only constructors and ordinary pure-looking call forms. Abstain on unknown inputs."""
    if inspect.iscoroutinefunction(obj) or inspect.isgeneratorfunction(obj):
        return 'unknown', '延迟执行或异步入口'
    signature = inspect.signature(obj)
    positional=[]
    for p in signature.parameters.values():
        if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL,p.VAR_KEYWORD) and p.name != arg:
            if p.kind == p.KEYWORD_ONLY or p.annotation not in (str, 'str') or positional:
                return 'unknown','需要额外实参，无法构造独立验证'
            positional.append('')
    for good in dict.fromkeys((low,high)):
        try:
            obj(*positional, **{arg:good})
        except Exception as exc:
            return 'unknown',f'边界输入 {arg}={good} 出现 {type(exc).__name__}，需核对调用前提'
    failures=[]
    for bad,expected in ((True,TypeError),('1',TypeError),(0.5,TypeError),(low-1,ValueError),(high+1,ValueError)):
        try:
            obj(*positional, **{arg:bad})
        except expected:
            continue
        except Exception as exc:
            outcome = type(exc).__name__
        else:
            outcome = '未拒绝'
        failures.append(f'{arg}={bad!r} 应抛 {expected.__name__}，实际{outcome}')
    if failures:
        return 'broken','，'.join([failures[0],failures[-1]] if len(failures)>1 else failures)
    return 'pass', 'integer limits and types'


def keyword(module, obj, spec):
    param = spec['arg']
    signature = inspect.signature(obj)
    p=signature.parameters.get(param)
    if p is None:
        if any(a.kind==a.VAR_KEYWORD for a in signature.parameters.values()):
            return 'unknown',f'动态参数 {param} 需确认转发和验证'
        return 'broken',f'缺少参数 {param}'
    errors=[]
    if p.kind != p.KEYWORD_ONLY:
        errors.append(f'{param} 应仅限关键字传入，当前为 {p.kind.name}')
    if type(p.default) is not type(spec['default']) or p.default != spec['default']:
        errors.append(f'{param} 默认值应为 {spec["default"]!r}')
    if spec['domain']:
        name=spec['name']
        if name.endswith('.__init__'):
            obj=getattr(module,name.split('.')[0])
        elif '.' in name:
            obj=None
        if obj is None:
            state,note='unknown','实例方法需要已有对象'
        else:
            state,note=integer_calls(obj,param,*spec['domain'])
        if state=='broken':
            errors.append(note)
        elif state=='unknown' and not errors:
            return state,note
    return ('broken','，'.join(errors)) if errors else ('pass','explicit keyword')


async def asynchronous_scope(cls,name,field):
    """Keep both levels in the same event-loop task, including context-local state."""
    class ExitProbe(Exception):
        pass
    for exceptional in (False,True):
        instance=cls()
        before=getattr(instance,field)
        if type(before) is not bool:
            return 'unknown','异步状态不是布尔变量'
        use=getattr(instance,name)
        try:
            async with use():
                outer=getattr(instance,field)
                if type(outer) is not bool or outer==before:
                    return 'unknown','异步调用未产生可核对的外层状态'
                try:
                    async with use():
                        if exceptional:
                            raise ExitProbe()
                except ExitProbe:
                    pass
                if getattr(instance,field) is not outer:
                    return 'broken',f'嵌套 {name}() 内层退出后 {field} 应恢复为 {outer}'
                if exceptional:
                    raise ExitProbe()
        except ExitProbe:
            pass
        if getattr(instance,field) is not before:
            return 'broken',f'异步 {name}() 外层退出后 {field} 未恢复为 {before}'
    return 'pass','async nested normal and exceptional exit'


def check_scope(module,spec):
    owner,name=spec['name'].split('.')
    field=spec['field']
    cls=getattr(module,owner)
    if spec.get('asynchronous'):
        import asyncio
        return asyncio.run(asynchronous_scope(cls,name,field))
    class ExitProbe(Exception):
        pass
    for exceptional in (False,True):
        instance=cls()
        original=getattr(instance,field)
        if type(original) is not bool:
            return 'unknown','非布尔状态，缺少等价关系'
        def call():
            return getattr(instance,name)()
        with call():
            outer=getattr(instance,field)
            if type(outer) is not bool or outer == original:
                return 'unknown','外层调用没有可观测的开关变化'
            try:
                with call():
                    if exceptional:
                        raise ExitProbe()
            except ExitProbe:
                pass
            now=getattr(instance,field)
            if now is not outer:
                return 'broken',(f'嵌套两次 {name}()，内层退出后 {field} 应为 {outer}，实为 {now}。'
                                 '退出时须恢复进入前的状态，包括异常路径。')
        if getattr(instance,field) is not original:
            return 'broken', f'退出 {name}() 后 {field} 没有恢复为 {original}'
        if exceptional:
            try:
                with call():
                    raise ExitProbe()
            except ExitProbe:
                pass
            if getattr(instance,field) is not original:
                return 'broken',f'{name}() 外层异常退出后 {field} 未恢复为 {original}'
    return 'pass','nested normal and exceptional exit'


def freeze_value(value,depth=0,budget=None):
    """Compare concrete data only. Reject opaque, unbounded or unstable return values."""
    if budget is None:
        budget=[150]
    budget[0]-=1
    if depth>6 or budget[0]<0:
        raise ValueError
    t=type(value)
    if (value is None or t in (bool,int) or (t is float and math.isfinite(value))
            or (t in (str,bytes) and len(value)<=2048)):
        return (t.__name__,value)
    if t in (tuple,list,dict) and len(value)<=32:
        values=list(value.items()) if t is dict else value
        return (t.__name__,tuple(freeze_value(x,depth+1,budget) for x in values))
    raise ValueError


def sample(obj,spec):
    if not inspect.isfunction(obj) or inspect.iscoroutinefunction(obj) or inspect.isgeneratorfunction(obj):
        return 'unknown','不支持的调用类型'
    key=spec['arg']
    def result(overrides):
        args,kw=deepcopy((spec['args'],spec['kwargs']))
        kw.update(overrides)
        inspect.signature(obj).bind(*args,**kw)
        value=obj(*args,**kw)
        data=ascii(freeze_value(value))
        if len(data)>8000:
            raise ValueError
        return hashlib.sha256(data.encode('ascii')).hexdigest(),repr(value)[:68]
    original=result({})
    if original!=result({}):
        return 'unknown','相同调用两次返回不同结果'
    if spec['kind']=='sample':
        option={key:spec['default']}
        explicit=result(option)
        if explicit!=result(option):
            return 'unknown','显式默认值返回不稳定'
        if explicit!=original:
            return 'broken',(f'省略得到 {original[1]}，显式 {key}={spec["default"]!r} 得到 {explicit[1]}')
        for other in spec['alternate']:
            result({key:other})
            after=result({})
            if after!=original:
                return 'broken',(f'先省略得到 {original[1]}，传入 {key}={other!r} 后再省略得到 {after[1]}')
    return 'pass',original[0]+' '+original[1]


def grammar(module,spec):
    scopes=[vars(module)]+[vars(v) for k,v in vars(module).items()
                           if k in spec['owners'] and isinstance(v,type) and v.__module__==module.__name__]
    matches={}
    for scope in scopes:
        for k,p in scope.items():
            if isinstance(p,re.Pattern) and not k.startswith('_') and type(p.pattern) is str:
                matches[p]=list(dict.fromkeys(m.group() for text in spec['seeds'] for m in p.finditer(text)
                                             if 1<=len(m.group())<=36))[:4]
                if len(matches)>16:
                    return 'unknown','原有匹配规则不唯一'
    result=[]
    for outer,parts in matches.items():
        for base in sorted(parts,key=len,reverse=True):
            for inner,atoms in matches.items():
                if inner is outer:
                    continue
                for token in atoms:
                    if outer.fullmatch(token) or inner.fullmatch(base):
                        continue
                    order=sorted(range(1,len(base)),key=lambda pos:abs(pos*2-len(base)))
                    for i in order:
                        combined=base[:i]+token+base[i:]
                        if outer.fullmatch(combined) and inner.match(combined,i):
                            item=(base,token,combined)
                            if item not in result and len(repr(result+[item]))<=300 and len(result)<6:
                                result.append(item)
                            break
    return ('pass',repr(result)) if result else ('unknown','缺少能交叉构造的完整片段')


def protected(obj,spec):
    key=spec['arg']
    kw={key:not spec['default']}
    tested=0
    for outer,inner,nested in spec['tokens']:
        # Two independent controls identify which grammar denotes the protected part.
        if obj(outer,**kw)!=outer or obj(inner,**kw)==inner:
            continue
        if obj(outer)!='' or obj(nested)!='':
            continue
        actual=obj(nested,**kw)
        if actual!=nested:
            return 'broken',f'{key}={kw[key]} 时，完整片段 {nested!r} 应原样保留，实际 {actual!r}。检查内部内容被二次变换。'
        tested+=1
    return ('pass',f'{tested} protected inputs') if tested else ('unknown','没有匹配的独立对照')


def observe(spec):
    module=importlib.import_module(spec['module'])
    if os.path.realpath(getattr(module,'__file__',''))!=os.path.realpath(spec['path']):
        return 'unknown','导入路径与本仓源码不符'
    if spec['kind']=='grammar':
        return grammar(module,spec)
    obj=module
    for part in spec['name'].split('.'):
        try:
            obj=getattr(obj,part)
        except AttributeError:
            return 'missing','找不到原入口或成员'
    if spec['kind']=='old':
        return legacy(obj,spec['calls'])
    if spec['kind']=='identity':
        second=importlib.import_module(spec['peer'])
        if os.path.realpath(getattr(second,'__file__',''))!=os.path.realpath(spec['path2']):
            return 'unknown','第二处导入的来源未确认'
        if not hasattr(second,spec['name']) or getattr(second,spec['name']) is not obj:
            return 'broken',f'题目要求与 {spec["peer"]}.{spec["name"]} 导出同一对象'
        return 'pass','same object at both public paths'
    if spec['kind']=='keyword':
        return keyword(module,obj,spec)
    if spec['kind']=='restore':
        return check_scope(module,spec)
    if spec['kind'] in ('sample','sample_old'):
        return sample(obj,spec)
    if spec['kind']=='protected':
        return protected(obj,spec)
    return 'unknown','未知检查'


def main(requests, marker):
    items=[]
    for req in requests:
        try:
            status,detail=observe(req)
        except (Exception,SystemExit) as exc:
            status,detail='unknown',type(exc).__name__
        items.append([status,detail[:310]])
    print('\n'+marker+json.dumps(items,ensure_ascii=True),file=sys.__stdout__)


if __name__=='__main__' and '_qy_requests' in globals():
    main(_qy_requests, _qy_marker)
