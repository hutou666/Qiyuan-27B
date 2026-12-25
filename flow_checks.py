"""Validate API changes and repair narrow omissions before running candidate tests."""
import ast
import re
from collections import defaultdict
from repository_map import bindings, target, module_name, functions, terms, FN
from verified_edits import KEYWORD

def names(fn):
    return [a.arg for a in (*fn.args.posonlyargs,*fn.args.args,*fn.args.kwonlyargs)]

def new_defaults(fn,old):
    if old is None:return {}
    a=fn.args;args=a.posonlyargs+a.args
    pairs=[*zip(args[len(args)-len(a.defaults):],a.defaults),*zip(a.kwonlyargs,a.kw_defaults)]
    return {p.arg:val for p,val in pairs if val is not None and p.arg not in names(old)}

def offset(lines,node,end=False):
    line,col=(node.end_lineno,node.end_col_offset) if end else (node.lineno,node.col_offset)
    return sum(map(len,lines[:line-1]))+col

def calls(fn):
    def visit(n):
        if isinstance(n,(*FN,ast.ClassDef,ast.Lambda,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp)):return
        if isinstance(n,ast.Call):yield n
        for child in ast.iter_child_nodes(n):yield from visit(child)
    for stmt in fn.body:yield from visit(stmt)

def loaded(fn,name):
    return any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id==name for n in ast.walk(fn))

def safe_default(v):
    return isinstance(v,ast.Constant) or isinstance(v,ast.Tuple) and not v.elts

def rethrow(task):
    """A strictly requested error must not be silently skipped in a new loop."""
    pat=r'(?:抛出|引发|\braise[s]?)\s*[` ]*([A-Z]\w*(?:Error|Exception))'
    out=set()
    for piece in re.split(r'[。；;\n]|\.\s',task):
        if re.search(r'不(?:要|能|应|得|再|会|用)?(?:在.{0,10})?\s*(?:抛出|引发)|(?:never|not|without|avoid)\s+rais',piece,re.I):continue
        if re.search(r'(?:不能|不可|不得|不要|禁止|不允许)\s*(?:静默)?跳过|(?:must not|do not|never|instead of)\s+skip',piece,re.I):
            out.update(re.findall(pat,piece,re.ASCII))
    return out

def improve(task,before,candidate,log):
    """Only patch statically unambiguous sites. Revalidate the complete result."""
    patches=defaultdict(dict); data={}; registry=defaultdict(list); issues=[]; keywords=terms(task)
    errors=rethrow(task)
    def patch(key,a,b,body,why):
        pos=(a,b)
        if pos in patches[key] and patches[key][pos][0]!=body:raise ValueError('Ambiguous edit in '+key)
        patches[key][pos]=(body,why)
    for key,buf in candidate.items():
        if not buf:continue
        src=buf.splitlines(keepends=True)
        orig=ast.parse(before.get(key) or b''); now=ast.parse(buf)
        old={q:f for q,f in functions(orig)}
        data[key]=src,bindings(key,now),old
        for q,n in functions(now):
            prev=old.get(q)
            registry[module_name(key)+'.'+q].append((key,n,prev))
            if prev and ast.dump(n)==ast.dump(prev):continue
            if prev and not n.name.startswith('_') and not n.decorator_list:
                prior=[a.arg for a in prev.args.posonlyargs+prev.args.args]
                new=[a.arg for a in n.args.posonlyargs+n.args.args]
                if prior!=new[:len(prior)] or set(names(prev))-set(names(n)):
                    issues.append(f'{key}: original signature of {q} was {ast.unparse(prev.args)}; preserve previous callers.')
            if prev is None and not n.decorator_list and errors:
                handlers=[e for e in ast.walk(n) if isinstance(e,ast.ExceptHandler) and isinstance(e.type,ast.Name)
                          and e.type.id in errors and len(e.body)==1 and isinstance(e.body[0],ast.Continue)]
                if len(handlers)==1 and not any(isinstance(x,(*FN,ast.ClassDef)) and x!=n for x in ast.walk(n)):
                    c=handlers[0].body[0]
                    patch(key,offset(src,c),offset(src,c,True),b'raise','explicit no-skip requirement')
            if not prev or n.decorator_list:continue
            add=new_defaults(n,prev)
            if not add:continue
            # Keyword-only enforcement for a single, appended, explicitly named public option.
            args=n.args
            if (re.search(KEYWORD,task,re.I) and len(add)==1 and args.args and
                    args.args[-1].arg in keywords&add.keys() and not args.kwonlyargs and not args.vararg
                    and (n.name in keywords or n.name=='__init__' and q.partition('.')[0] in keywords)
                    and [x.arg for x in args.args[:-1]]==[x.arg for x in prev.args.args]
                    and not prev.args.kwonlyargs and not prev.args.vararg):
                i=offset(src,args.args[-1]);patch(key,i,i,b'*, ','explicit keyword-only requirement')
    for full,records in registry.items():
        if len(records)!=1:continue
        key,fn,prior=records[0]
        if not prior or fn.decorator_list:continue
        options=new_defaults(fn,prior)
        if not options:continue
        src,scope,_=data[key]
        shadow=set(names(fn))|{v.id for v in ast.walk(fn) if isinstance(v,ast.Name) and isinstance(v.ctx,ast.Store)}
        if any(isinstance(v,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,*FN,ast.ClassDef)) and v!=fn for v in ast.walk(fn)):
            continue
        available={k:v for k,v in scope.items() if k not in shadow}
        for opt in sorted(options.keys()&keywords):
            if loaded(fn,opt):continue
            sites=[]
            for call in calls(fn):
                dest=target(call,available)
                if not dest or dest==full or len(registry.get(dest,[]))!=1:continue
                _,child,prev=registry[dest][0]
                if (child.decorator_list or not prev or child.name.startswith('__') or
                    len(module_name(key))==0 or any(isinstance(v,ast.Starred) for v in call.args)
                    or any(k.arg in (None,opt) for k in call.keywords)):continue
                added=new_defaults(child,prev)
                if (opt not in added or not loaded(child,opt) or not safe_default(added[opt])
                    or ast.dump(options[opt])!=ast.dump(added[opt])):continue
                if opt in [p.arg for p in child.args.posonlyargs+child.args.args][:len(call.args)]:continue
                sites.append((call,dest))
            if len(sites)==1 and len(options)==1 and opt not in shadow-set(names(fn)):
                call,dest=sites[0];end=offset(src,call,True)-1
                last=max([offset(src,n,True) for n in (*call.args,*call.keywords)],default=end)
                tail=candidate[key][last:end]
                if b'#' not in tail and tail.strip() in (b'',b','):
                    sep=(b', ' if (call.args or call.keywords) and not tail.strip() else b'')
                    patch(key,end,end,sep+(opt+'='+opt).encode(),f'pass {opt} from {full} to {dest}')
                    continue
            issues.append(f'{key}: {full} does not use its new option {opt}. Check all calls and return paths.')
    out=dict(candidate)
    for key,items in patches.items():
        buf=candidate[key]
        for (a,b),(v,why) in sorted(items.items(),reverse=True):
            buf=buf[:a]+v+buf[b:]
            log('contract_edit',path=key,reason=why)
        compile(buf,key,'exec');out[key]=buf
    return bridge(task,before,out,log),issues

def residual(task,original,changed):
    """Check the full patch, including files left over from earlier attempts."""
    pending=[]
    _,issues=improve(task,original,changed,lambda event,**kw:pending.append(kw.get('reason') or str(kw)))
    return issues+pending

def module_gaps(before,changed):
    """Undefined globals are useful repair evidence, including imports used only by a CLI."""
    import symtable, builtins
    allowed=set(dir(builtins))|{'__file__','__name__','__package__','__spec__','__cached__','__loader__','__annotations__'}
    def missing(src):
        table=symtable.symtable(src.decode('utf-8-sig'),'<candidate>','exec')
        defined={n.get_name() for n in table.get_symbols() if n.is_assigned() or n.is_imported() or n.is_namespace()}
        found=set();queue=[table]
        while queue:
            section=queue.pop()
            for n in section.get_symbols():
                if n.is_referenced() and n.is_global():found.add(n.get_name())
            queue.extend(section.get_children())
        return found-defined-allowed
    result=[]
    for key,src in changed.items():
        if not src or not key.endswith('.py'):continue
        try:delta=missing(src)-missing(before.get(key) or b'')
        except (SyntaxError,UnicodeError,RecursionError):continue
        if delta:result.append(f'{key}: possible missing global or import: '+', '.join(sorted(delta)[:8]))
    return result

def syntax_feedback(exc,raw):
    if not isinstance(exc,SyntaxError) or not exc.text:return str(exc)
    line=exc.text.strip()[:150]
    section=next((b.splitlines()[0] for b in raw.split('@@END') if line in b and b.strip()),'')
    return (f'{exc.msg} at proposed line {exc.lineno} near {line!r}. {section[:140]} '
            'A partial function cannot be installed. Use @@LINES for the specific statement or signature. '
            'Return all other necessary changes again; no part of the previous reply was applied.')

def bridge(task,before,candidate,log):
    """Connect A(option=option) -> unchanged B -> C(*, option=...) when both
    endpoints were edited in the same proposal. Ambiguity is left to the model.
    """
    modules={};defs=defaultdict(list);edits=defaultdict(list)
    if len(candidate)<1:return candidate
    for key,buf in candidate.items():
        if not buf or not before.get(key) or not key.endswith('.py'):continue
        tree=ast.parse(buf)
        old={q:fn for q,fn in functions(ast.parse(before[key]))}
        modules[key]=(bindings(key,tree),buf.splitlines(keepends=True))
        for q,n in functions(tree):
            if q in old:defs[module_name(key)+'.'+q].append((key,n,old[q]))
    def links(key,fn):
        scope=modules[key][0]
        shadow=set(names(fn)) | {n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
        if any(isinstance(t,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,*FN,ast.ClassDef)) and t!=fn for t in ast.walk(fn)):return
        used={n:v for n,v in scope.items() if n not in shadow}
        for c in calls(fn):
            dest=target(c,used)
            if (dest and len(defs.get(dest,[]))==1 and not any(isinstance(x,ast.Starred) for x in c.args)
                    and all(k.arg is not None for k in c.keywords)):
                yield c,dest,defs[dest][0]
    options=terms(task)
    for src,items in defs.items():
        if len(items)!=1:continue
        key,caller,old=items[0]
        if caller.decorator_list:continue
        args=new_defaults(caller,old)
        for opt in sorted(args.keys() & options):
            if not safe_default(args[opt]):continue
            for c,mid,(path,fn,prior) in links(key,caller):
                if not any(k.arg==opt and isinstance(k.value,ast.Name) and k.value.id==opt for k in c.keywords):continue
                if (src==mid or fn.decorator_list or ast.dump(prior)!=ast.dump(fn) or type(fn)!=ast.FunctionDef
                    or not fn.args.args or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs
                    or len(fn.args.args)!=len(c.args)+len(c.keywords)-1
                    or opt in names(fn) or any(isinstance(t,ast.Name) and t.id==opt for t in ast.walk(fn))):continue
                found=[]
                for link,dest,(_,leaf,orig) in links(path,fn):
                    downstream=new_defaults(leaf,orig)
                    if (dest not in {src,mid} and not leaf.decorator_list and opt in downstream and loaded(leaf,opt)
                        and opt in [k.arg for k in leaf.args.kwonlyargs]
                        and ast.dump(downstream[opt])==ast.dump(args[opt]) and not any(v.arg==opt for v in link.keywords)):
                        found.append((link,dest))
                if len(found)!=1:continue
                link,dest=found[0]
                rows=modules[path][1];buf=candidate[path]
                last=(fn.args.defaults or fn.args.args)[-1]
                pos=offset(rows,last,True)
                if not buf[pos:].lstrip().startswith(b')'):continue
                end=offset(rows,link,True)-1
                if buf[end:end+1]!=b')' or b'\n' in buf[offset(rows,link):end] or buf[:end].rstrip().endswith(b','):continue
                suffix=(', ' if link.args or link.keywords else '')+opt+'='+opt
                edits[path].append((pos,end,(', *, '+opt+'='+ast.unparse(args[opt])).encode(),suffix.encode(),src,mid,dest,opt))
    out=dict(candidate)
    for path,changes in edits.items():
        if len(changes)!=1:continue
        pos,end,signature,call,src,mid,dest,opt=changes[0]
        buf=out[path];buf=buf[:pos]+signature+buf[pos:end]+call+buf[end:]
        compile(buf,path,'exec');out[path]=buf
        log('bridge',option=opt,caller=src,middle=mid,callee=dest)
    return out
