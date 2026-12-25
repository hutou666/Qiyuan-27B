"""Bounded Python source index for linked, local edits. No importing the target."""
import ast
import re
from collections import defaultdict
from pathlib import PurePosixPath
import hashlib
from workflow import protected, code_files

FN=(ast.FunctionDef,ast.AsyncFunctionDef)
def terms(task):
    return set(re.findall(r'[A-Za-z_]\w*',task,re.ASCII))-set('python import from tests unittest def for in on def and with not add only set use to or the False True None self return'.split())

def module_name(key):
    mods=list(PurePosixPath(key).with_suffix('').parts)
    if mods[0]=='src' and len(mods)>1:mods.pop(0)
    if mods[-1]=='__init__':mods.pop()
    return '.'.join(mods)

def bindings(key,tree):
    module=module_name(key)
    package=module if key.endswith('/__init__.py') else module.rpartition('.')[0]
    result={}
    def put(k,v):
        result[k]=v if k not in result else ''
    for n in tree.body:
        if isinstance(n,ast.ImportFrom):
            parts=package.split('.') if package else []
            if n.level>len(parts):continue
            prefix=parts[:len(parts)+1-n.level] if n.level else []
            for item in n.names:
                put(item.asname or item.name,'.'.join(x for x in (*prefix,n.module,item.name) if x))
        elif isinstance(n,ast.Import):
            for item in n.names:
                head=item.name.split('.')[0]
                put(item.asname or head,item.name if item.asname else head)
        elif isinstance(n,(*FN,ast.ClassDef)):
            put(n.name,module+'.'+n.name)
        elif isinstance(n,(ast.Assign,ast.AnnAssign)):
            for el in ast.walk(n):
                if isinstance(el,ast.Name) and isinstance(el.ctx,ast.Store):put(el.id,'')
    return result

def target(call,scope):
    x=call.func; attrs=[]
    while isinstance(x,ast.Attribute):
        attrs.append(x.attr);x=x.value
    if not isinstance(x,ast.Name) or not scope.get(x.id):return None
    return '.'.join((scope[x.id],*reversed(attrs)))

def functions(tree):
    for node in tree.body:
        if isinstance(node,FN):
            yield node.name,node
        if isinstance(node,ast.ClassDef):
            for fn in node.body:
                if isinstance(fn,FN):yield node.name+'.'+fn.name,fn

def signature(fn):
    return ('async ' if isinstance(fn,ast.AsyncFunctionDef) else '')+'def '+fn.name+'('+ast.unparse(fn.args)+')'

def scores(repo,task,extra):
    names=terms(task)
    keys=set(re.findall(r'\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b',task,re.ASCII))
    entries=[]
    for path,f in code_files(repo).items():
        if protected(path) or f.suffix not in ('.py','.pyi'):continue
        mod=module_name(path)
        direct=mod and any(k==mod or k.startswith(mod+'.') for k in keys)
        size=f.stat().st_size
        src=f.read_text(encoding='utf-8',errors='replace')
        defined=set(re.findall(r'(?m)^\s*(?:async\s+)?(?:class|def)\s+(\w+)',src))
        s=(3000*(path in extra)+700*(path in task)+240*bool(direct)+80*(f.stem in names)
           +40*len(names&defined)+len(names&set(re.findall(r'[a-zA-Z_]\w*',src,re.ASCII))))
        entries.append((-s,size,path,f))
    return sorted(entries)

class View:
    def __init__(self,repo,task,extra=(),limit=8900):
        self.visible=defaultdict(set);self.sources={};self.edges=[];self.names=terms(task)
        anchors={}
        for value in extra:
            k,_,line=value.partition(':')
            if line.isdigit() and len(line)<8:anchors[k]=int(line)
            else:anchors[k]=1
        extra=list(anchors)
        files=scores(repo,task,extra)
        top=files[:14]
        refs=set(re.findall(r'\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b',task,re.ASCII))
        self.commands=[]
        paths={x[2] for x in files}
        for raw in re.findall(r'python(?:3)?\s+-m\s+([\w.]+)',task,re.ASCII):
            cmd=raw.rstrip('.').replace('.','/')
            for root in ('','src/'):
                path=root+cmd
                if path+'/__init__.py' in paths:
                    self.commands.append(path+'/__main__.py')
                elif path+'.py' in paths:
                    self.commands.append(path+'.py')
        definitions=defaultdict(list); graph=defaultdict(list)
        candidates=[]; ranks={}
        for rank,(_,size,key,f) in enumerate(top):
            src=f.read_text('utf-8',errors='replace')
            self.sources[key]=src
            try:tree=ast.parse(src)
            except (SyntaxError,ValueError,RecursionError):continue
            module=module_name(key);scope=bindings(key,tree)
            for symbol,fn in functions(tree):
                full=module+'.'+symbol
                definitions[full].append((key,fn))
                weight=(100*(full in refs)+50*(fn.name in self.names)+
                        65*(symbol.rpartition('.')[0] in self.names and fn.name=='__init__')+
                        35*(key in self.commands and fn.name=='main')+
                        20*(key in extra)+max(0,10-rank))
                ranks[full]=weight
                for c in ast.walk(fn):
                    if isinstance(c,ast.Call):
                        dest=target(c,scope)
                        if dest:graph[full].append(dest)
            if not src.strip():continue
            for n in tree.body:
                if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign,ast.AnnAssign,ast.If)):
                    if n.end_lineno-n.lineno<=16 or (isinstance(n,ast.If) and key in self.commands):
                        candidates.append((22-rank,key,n.lineno,n.end_lineno))
        for _ in range(3):
            prior=dict(ranks)
            for a,targets in graph.items():
                for b in targets:
                    if b in ranks:
                        ranks[b]=max(ranks[b],prior[a]-20)
                        ranks[a]=max(ranks[a],min(32,prior[b]-25))
        for a in sorted(graph,key=lambda k:-ranks[k]):
            for b in sorted(set(graph[a])):
                if b in definitions and max(ranks[a],ranks[b])>=25:
                    self.edges.append(a+' -> '+b)
        for full,items in definitions.items():
            for key,n in items:
                begin=min([n.lineno]+[v.lineno for v in n.decorator_list])
                candidates.append((ranks[full],key,begin,n.end_lineno))
        lines={k:s.splitlines() for k,s in self.sources.items()}
        header=['Sources: '+', '.join(x[2] for x in files[:26])[:800]]
        if self.commands:header.append('CLI: '+', '.join(k+(' (create with @@FILE)' if k not in paths else '') for k in self.commands))
        if self.edges:header.append('Call sites (check each link):\n'+'\n'.join(self.edges[:10])[:700])
        budget=limit-len('\n'.join(header))-180
        def reserve(key,a,b):
            nonlocal budget
            choices=set(range(a,b+1))-self.visible[key]
            cost=sum(7+len(lines[key][i-1]) for i in choices)+(0 if self.visible[key] else len(key)+12)
            if cost<=budget:
                self.visible[key].update(choices);budget-=cost
                return True
            return False
        for key,i in anchors.items():
            if key in lines and 1<=i<=len(lines[key]):
                reserve(key,max(1,i-8),min(i+36,len(lines[key]))) or reserve(key,i,i)
        for key in self.sources:
            if key.endswith('/__init__.py') and module_name(key) in self.names and len(lines[key])<=85:
                reserve(key,1,len(lines[key]))
        # Always show the complete short definitions. Split large ones at matching lines.
        for score,key,a,b in sorted(candidates,key=lambda s:-s[0]):
            if score<18 and key not in [f[2] for f in top[:4]]:continue
            if b-a<85 and reserve(key,a,b):continue
            if score<18:continue
            reserve(key,a,min(b,a+6))
            matches=[i for i in range(a,b+1) if terms(lines[key][i-1])&self.names]
            for i in matches[:6]:reserve(key,max(a,i-3),min(b,i+5))
            reserve(key,max(a,b-3),b)
        for _,_,key,_ in top[:5]:
            if key not in lines:continue
            if len(lines[key])<=135:reserve(key,1,len(lines[key]))
            if not self.visible[key]:reserve(key,1,min(22,len(lines[key])))
        parts=[]
        for _,_,key,_ in top:
            if not self.visible[key]:continue
            rows=['--- '+key]
            prev=0
            for i in sorted(self.visible[key]):
                if prev and prev+1!=i:rows.append('...')
                rows.append(str(i)+'|'+lines[key][i-1]);prev=i
            parts.append('\n'.join(rows))
        self.text='\n'.join(header+parts)
        self.digest=hashlib.sha256(self.text.encode()).hexdigest()
    def report(self):
        return dict(files=[k for k in self.sources if self.visible[k]],calls=self.edges[:16],
                    cli=self.commands,chars=len(self.text),sha256=self.digest)
