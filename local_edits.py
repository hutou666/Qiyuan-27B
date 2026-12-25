"""Transactional interval patches tied to the source lines visible to the model."""
import re,ast
import workflow as w
import spec_checks as spec
from package_edits import exports
from collections import defaultdict
from repository_map import module_name, FN

PROMPT="""Implement the entire task. Output only CLOSED patch blocks. The view contains 1-based line numbers and omissions.
For existing source prefer small replacements of visible ranges (inclusive). Keep indentation, omit line numbers. Repeat for each disjoint range, using the ORIGINAL displayed numbers:
@@LINES pkg/file.py 51:52
    updated_statement()
@@END
To add or replace a complete function, including helpers, use a separate block:
@@FUNC pkg/module.py
def example(...):
    ...
@@END
For a NEW module (especially __main__.py), use @@FILE path.py then its full source, then @@END. Never truncate or rewrite an existing file. No prose or markdown. Never change tests.
Follow the entire call chain; preserve old signatures/defaults and pass new options at each hop. Delegate CLI behavior to the library and avoid reimplementing it.
When context is insufficient, request an additional source with just @@READ path.py or @@READ path.py:123."""
HEADER=re.compile(r'(?m)^@@(FUNC|EDIT|FILE|LINES|DELETE)\b')
BLOCK=re.compile(r'(?ms)^@@(FUNC|EDIT|FILE|LINES|DELETE)[ \t]+(\S+?)(?:[ \t]+(\d+):(\d+))?[ \t]*\n(.*?)^@@END[ \t]*$')

def _export_hint(task,patch):
    if not re.search(r'__all__|包顶层|package root|re-export',task,re.I):return task
    for key,b in sorted(patch.items()):
        if not b or key.endswith('/__init__.py'):continue
        parent=module_name(key).rpartition('.')[0]
        if not parent or '.' in parent or parent not in task:continue
        for node in ast.parse(b).body:
            if isinstance(node,(*FN,ast.ClassDef)) and not node.name.startswith('_'):
                if re.search(r'(?:新增|增加|添加|实现|add|create|implement)[^。\n]{0,55}\b'+re.escape(node.name)+r'\s*\(',task,re.I|re.ASCII):
                    task+='\nfrom '+parent+' import '+node.name+'\n'
    return task

_READ_PATH = re.compile(r'([\w./-]+\.pyi?)(?::(\d{1,6})(?::(\d{1,6}))?)?')
_READ_XML = re.compile(r'<tool_call>\s*<function=Read>\s*(.*?)\s*</function>\s*</tool_call>',re.S)
_PARAM = re.compile(r'<parameter=(file_path|offset|limit)>\s*([^<>\s]+)\s*</parameter>')

def read_requests(raw, repo):
    """Legacy workflows consume point anchors."""
    return list(dict.fromkeys(':'.join(item.split(':')[:2]) for item in read_intervals(raw,repo)))


def read_intervals(raw, repo):
    """Validated paths with one-based anchors or inclusive start and end lines."""
    text=raw.strip()
    if HEADER.search(text) or '@@END' in text or len(text)>6000:
        return []
    requests=[]
    if '<tool_call>' in text:
        prefix,rest=text.split('<tool_call>',1)
        if len(prefix)>260 or '@@' in prefix or '<' in prefix:
            return []
        rest='<tool_call>'+rest
        while rest:
            match=_READ_XML.match(rest)
            if not match:
                return []
            fields=_PARAM.findall(match[1])
            values=dict(fields)
            if len(fields)!=len(values) or _PARAM.sub('',match[1]).strip():
                return []
            line=values.get('offset','1')
            if not re.fullmatch(r'\d{1,6}',line) or not re.fullmatch(r'\d{1,6}',values.get('limit','40')):
                return []
            first=max(1,int(line))
            size=int(values.get('limit','40'))
            if not size:
                return []
            requests.append((values.get('file_path',''),first,first+size-1))
            rest=rest[match.end():].lstrip()
    elif '@@READ ' in text:
        prefix,rest=text.split('@@READ ',1)
        if len(prefix)>260 or '@@' in prefix or '<' in prefix or (prefix.strip() and not prefix.endswith('\n')):
            return []
        for row in ('@@READ '+rest).splitlines():
            if not row.strip():
                continue
            if not row.startswith('@@READ '):
                return []
            m=_READ_PATH.fullmatch(row[7:].strip())
            if not m or (m[2] and not int(m[2])) or (m[3] and int(m[3])<int(m[2])):
                return []
            requests.append((m[1],int(m[2] or '1'),int(m[3]) if m[3] else None))
    if not 1<=len(requests)<=4:
        return []
    allowed=w.code_files(repo)
    result=[]
    for name,line,last in requests:
        path=name.removeprefix('./')
        if path not in allowed or not path.endswith(('.py','.pyi')) or w.protected(path):
            return []
        try:
            if not w.safe_path(repo,path).is_file():
                return []
        except (ValueError,OSError):
            return []
        result.append(f'{path}:{line}' + (f':{last}' if last is not None else ''))
    return list(dict.fromkeys(result))

def unframe(raw):
    """Accept complete fenced patch groups, preserving the exact body of each block."""
    text=raw.replace('\r\n','\n').strip()
    if not text.startswith(('\x60\x60\x60','~~~')):
        return text
    chunks=[]
    opening=None
    for line in text.split('\n'):
        if opening is None:
            if not line.strip():
                continue
            match=re.fullmatch(r'(\x60{3}|~{3})[ \t]*(?:python|py|diff|patch|text)?[ \t]*',line,re.I)
            if not match:
                raise ValueError('Only fenced patches are allowed. Remove surrounding prose.')
            opening=match[1]
            lines=[]
        elif line.rstrip()==opening:
            body='\n'.join(lines).strip('\n')
            if not HEADER.match(body) or not body.rstrip().endswith('\n@@END'):
                raise ValueError('Each fence must contain whole blocks ending in @@END')
            chunks.append(body)
            opening=None
        else:
            lines.append(line)
    if opening or not chunks:
        raise ValueError('Unclosed Markdown patch group')
    return '\n'.join(chunks)

def decode(repo,raw,task,view,log):
    raw=unframe(raw)
    blocks=list(BLOCK.finditer(raw))
    if not blocks or len(blocks)>24 or len(blocks)!=len(HEADER.findall(raw)) or BLOCK.sub('',raw).strip():
        raise ValueError('Use only closed patch blocks; finish every block with @@END')
    grouped=defaultdict(list);changes={}
    for m in blocks:grouped[m[2]].append(m)
    for key,blocks in grouped.items():
        path=w.safe_path(repo,key)
        modes={m[1] for m in blocks}
        if len(modes)!=1:raise ValueError('Choose one patch format per file: '+key)
        mode=next(iter(modes))
        if mode!='LINES' and any(m[3] for m in blocks):raise ValueError('Unexpected line range')
        if path.is_file() and key in view.sources and path.read_text('utf8')!=view.sources[key]:
            raise ValueError('Stale source view: '+key)
        if mode=='LINES':
            if key not in view.sources or not path.is_file():raise ValueError('Read the file before editing: '+key)
            rows=view.sources[key].splitlines(keepends=True);last=len(rows)+1
            for m in sorted(blocks,key=lambda m:int(m[3] or 0),reverse=True):
                a,b=int(m[3] or 0),int(m[4] or 0)
                if not (0<a<=b<last and b-a<160 and all(i in view.visible[key] for i in range(a,b+1))):
                    raise ValueError('Use disjoint visible line ranges in '+key)
                body=m[5]
                if re.search(r'(?m)^\d+\|',body):raise ValueError('Omit view line numbers')
                rows[a-1:b]=[body];last=a
            data=''.join(rows)
            if not data.strip():raise ValueError('Empty source')
            compile(data,key,'exec'); changes[key]=data.encode()
        elif mode=='FUNC' and not path.exists() and key in view.commands:
            if len(blocks)!=1:raise ValueError('Provide one complete CLI file')
            body=blocks[0][5]
            if not any(isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) for n in ast.parse(body).body):
                raise ValueError('Missing main guard in proposed new module')
            compile(body,key,'exec');changes[key]=body.encode()
        else:
            text='\n'.join(m[0] for m in blocks)
            if mode=='FUNC':
                updates=spec.edit(repo,text,task,w.parse,w.safe_path,log)
                changes[key]=updates[key]
            else:
                if mode=='FILE' and path.exists() and len(blocks)>1:raise ValueError('Repeated whole-file replacement')
                updates=w.parse(repo,text,allow_delete=w.deletions(task),log=log)
                changes.update(updates)
    return exports(repo,changes,_export_hint(task,changes),w.safe_path)
