"""Run the repository's own pytest suite and compare test identities across edits."""
import json
from collections import Counter

MARKER = "_QY_PYTEST_RESULT_"
PYTEST = r"""
import sys, os, json
is_wasi = sys.platform == "wasi"
if is_wasi:
    sys.path.append("/runtime/lib")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
import pytest
class Report:
    def __init__(self):
        self.cases={}
        self.errors={}
    def pytest_collectreport(self, report):
        if report.failed:
            self.errors[report.nodeid]=str(report.longrepr)[-220:]
    def pytest_runtest_logreport(self, report):
        if report.when != 'call' and report.passed: return
        status=report.outcome
        if report.failed and report.when!='call': status='error'
        if report.skipped and hasattr(report,'wasxfail'): status='xfailed'
        if report.nodeid in self.cases and self.cases[report.nodeid][0] in ('failed','error'):return
        self.cases[report.nodeid]=[status,str(report.longrepr)[-200:] if report.failed else '']
report=Report()
args=['-q','-p','no:cacheprovider','--color=no','--tb=line','--continue-on-collection-errors']
if is_wasi:
    args.extend(['--capture=sys','--assert=plain','-p','no:logging','-p','no:faulthandler',
        '--import-mode=importlib','-o','filterwarnings=','-o','addopts='])
    if os.path.isdir('tests'):args.append('tests')
args.extend(globals().get('_qy_test_args', ()))
exit_code=pytest.main(args, plugins=[report])
print('\n_QY_PYTEST_RESULT_'+json.dumps([report.cases,report.errors],separators=(',',':')))
raise SystemExit(exit_code)
"""

class PublicChecks:
    def __init__(self):
        self.original=None
        self.preserved=False

    def result(self,title,code,stdout,stderr):
        self.preserved=False
        body,sep,raw=stdout.rpartition(MARKER)
        try:
            if not sep or code not in (0,1):raise ValueError()
            cases,errors=json.loads(raw.strip())
            if type(cases)!=dict or type(errors)!=dict:raise ValueError()
            counts=Counter(v[0] for v in cases.values())
            if not counts["passed"]:raise ValueError()
            if any(v[0] not in {"passed","skipped","xfailed","failed","error"} for v in cases.values()):raise ValueError()
        except (ValueError,IndexError,KeyError,TypeError):
            return False,('pytest unavailable or incomplete (exit '+str(code)+')\n'+((body if sep else stdout)+'\n'+stderr)[-1250:]),dict(available=False,exit=code)
        lost=[]
        if title=='public-before':
            self.original=cases,errors
        elif self.original is not None:
            initial,old_errors=self.original
            for name,(old,_) in initial.items():
                now,msg=cases.get(name,("missing",""))
                if now==old or now=='passed':continue
                if old=='passed' or now in ('missing','failed','error'):
                    lost.append(name+' '+old+' -> '+now+' '+msg)
            for name,(now,msg) in cases.items():
                if name not in initial and now in ('failed','error'):
                    lost.append(name+' '+now+' '+msg)
            for name in errors.keys()-old_errors.keys():
                lost.append('collection '+name+' '+errors[name])
            self.preserved=not lost
        clean=code==0 and not errors and not counts['failed'] and not counts['error'] and not lost
        summary=f"pytest {dict(counts)}; collection errors={len(errors)}; new regressions={len(lost)}"
        notes=lost[:4]
        if not notes and not clean:
            notes=['Existing suite incomplete. Only previously passing tests can be verified.']
        return clean, (summary+'\n'+'\n'.join(notes))[:1600],dict(available=True,exit=code,
            counts=dict(counts),collection_errors=sorted(errors)[:16],regressions=lost[:8],
            existing_failures=[(name,desc) for name,(outcome,desc) in cases.items()
                               if outcome in ('failed','error')][:4] if title=='public-before' else [],
            preserved=self.preserved if title!='public-before' else None)

