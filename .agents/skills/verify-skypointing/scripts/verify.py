"""Run only reviewed SkyPointing tests and report Git reproducibility separately."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from guard import HERE, ROOT, check

def git(*args):
    return subprocess.check_output(['git','--no-optional-locks','-C',ROOT,*args],
                                   encoding='utf8',timeout=25).rstrip('\n')

def audit():
    head = git('rev-parse','HEAD')
    state = git('status','--porcelain=v1','--untracked-files=all','-z').split('\0')
    changes = [x for x in state if x]
    required = ['AGENTS.md','pyproject.toml','uv.lock','pytest.ini','.github/workflows/offline.yml']
    required += [p.relative_to(ROOT).as_posix() for p in HERE.parent.rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts]
    committed = set(git('ls-tree','-r','--name-only','-z','HEAD').split('\0'))
    missing = sorted(x for x in required if x not in committed or not (ROOT/x).is_file())
    return dict(head=head,dirty=bool(changes),pending_count=len(changes),missing_from_head_or_disk=missing,
                checkpoint_ready=not changes and not missing)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group',nargs='?',default='all',choices=['all','hi','baseline','coverage','line','sky','radio','audit'])
    ap.add_argument('--require-clean',action='store_true')
    args = ap.parse_args()
    py=ROOT/'.venv/app314/Scripts/python.exe'
    if Path(sys.executable).resolve()!=py.resolve() or sys.version_info[:2]!=(3,14):
        ap.error('Use the project .venv/app314 Python 3.14')
    (ROOT/'work').mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='offline-',dir=ROOT/'work'))
    print('Evidence:',out,flush=True)
    result={'group':args.group,'source':'offline software only','passed':False,'tests_ran':False}
    def finish(code):
        (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        print(json.dumps(result))
        return code
    try:
        result.update(audit())
        if not result['checkpoint_ready']:
            print('NOTICE: current files are not fully recoverable from HEAD. Inspect git status; no staging or push.')
        groups, excluded = check()
        result['outside_functions']=excluded
        if args.require_clean and not result['checkpoint_ready']:
            raise ValueError('clean checkpoint required')
        if args.group=='audit':
            result['passed']=result['checkpoint_ready']
            return finish(0 if result['passed'] else 2)
        keys=list(groups) if args.group=='all' else ['baseline','coverage','line'] if args.group=='hi' else [args.group]
        if any(k not in groups for k in keys):
            raise ValueError('group unavailable in this checkout')
        nodes=[n for k in keys for n in groups[k]]
        policy=json.loads((HERE/'scope.json').read_text(encoding='utf8'))
        plan=out/'plan.json'
        plan.write_text(json.dumps(dict(selected=nodes,exclude=policy['outside'])),encoding='utf8')
        env=dict(os.environ,TEMP=str(out),TMP=str(out),TMPDIR=str(out),MPLBACKEND='Agg',
                 MPLCONFIGDIR=str(out/'mpl'),RTL_SDR_DATA_DIR=str(out/'simulation'),
                 SKY_TEST_PLAN=str(plan),PYTHONPATH=str(HERE),PYTHONDONTWRITEBYTECODE='1')
        for k in ('PYTEST_ADDOPTS','PYTEST_PLUGINS','PYTEST_CURRENT_TEST'):
            env.pop(k,None)
        xml=out/'results.xml'
        paths=sorted({n.split('::')[0] for n in nodes})
        result['expected']=len(nodes)
        run=subprocess.run([py,'-B','-m','pytest','-q','--tb=short','--disable-plugin-autoload',
                            '-p','no:cacheprovider','-p','guard','-c','pytest.ini','--junitxml='+str(xml),*paths],
                           cwd=ROOT,env=env,timeout=180)
        result.update(tests_ran=True,pytest_exit=run.returncode)
        cases=list(ET.parse(xml).iter('testcase')) if xml.exists() else []
        actual=Counter((next((s for s in t.get('classname','').split('.') if s.startswith('test_')),''),t.get('name')) for t in cases)
        expected=Counter((Path(n.split('::')[0]).stem,n.split('::')[-1]) for n in nodes)
        bad=sum(any(t.find(tag) is not None for tag in ('error','failure','skipped')) for t in cases)
        ok=run.returncode==0 and actual==expected and not bad
        result.update(reported=len(cases),matched=actual==expected,errors_failures_skips=bad,passed=ok)
        return finish(0 if ok else 1)
    except (OSError,ValueError,SyntaxError,TypeError,KeyError,ET.ParseError,subprocess.SubprocessError) as exc:
        result['error']=str(exc)[:600]
        return finish(2)

if __name__=='__main__':
    sys.exit(main())
