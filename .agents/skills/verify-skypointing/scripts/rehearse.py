"""Rehearse only local HEAD, without copying the current working tree or contacting a remote."""
from pathlib import Path
import argparse,json,os,subprocess as sp,sys,tempfile

root=Path(__file__).resolve().parents[4]
runner=Path('.agents/skills/verify-skypointing/scripts/verify.py')
ap=argparse.ArgumentParser()
ap.add_argument('--out-parent',type=Path,required=True,help='existing local scratch directory outside the repo')
args=ap.parse_args()
parent=args.out_parent.resolve(strict=True)
if not parent.is_dir() or parent.is_relative_to(root):
    ap.error('use an external scratch folder')
def git(cwd,*cmd):
    return sp.check_output(['git','--no-optional-locks','-C',cwd,*cmd],text=True,encoding='utf8',timeout=60).strip()
sha=git(root,'rev-parse','HEAD')
branch=git(root,'branch','--show-current')
if not branch:
    ap.error('select a local branch first')
evidence=Path(tempfile.mkdtemp(prefix='sky-head-',dir=parent))
dest=evidence/'SkyPointing'
print('Evidence:',evidence,flush=True)
git(root,'clone','--quiet','--no-hardlinks','--single-branch','--branch',branch,str(root),str(dest))
if git(dest,'rev-parse','HEAD')!=sha or git(dest,'status','--porcelain'):
    sys.exit('checkout changed or not clean')
required=[runner,runner.parent/'guard.py',runner.parent/'cases.json',runner.parent/'scope.json',
          runner.parents[1]/'SKILL.md',Path('.github/workflows/offline.yml'),Path('uv.lock'),Path('pyproject.toml')]
if (root/'src/radio_source_panel.py').exists():
    required.extend([Path('src/radio_source_panel.py'),Path('tests/test_radio_sources.py')])
missing=[p.as_posix() for p in required if not (dest/p).is_file()]
record=dict(head=sha,branch=branch,missing=missing,
            original_dirty=bool(git(root,'status','--porcelain')),reproduced=False)
def save():
    (evidence/'restore.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(json.dumps(record))
if missing:
    save()
    sys.exit(2)
env=dict(os.environ,UV_PROJECT_ENVIRONMENT='.venv/app314',PYTHONUTF8='1')
for name in ['VIRTUAL_ENV','PYTHONHOME','PYTHONPATH','UV_PROJECT','UV_WORKING_DIRECTORY']:
    env.pop(name,None)
commands=[['uv','sync','--locked','--offline','--no-python-downloads','--python','3.14.6','--group','dev','--extra','science','--extra','observatory','--quiet'],
          [dest/'.venv/app314/Scripts/python.exe','-B',runner,'all','--require-clean']]
for step,cmd in zip(['sync','verify'],commands):
    rc=sp.run(cmd,cwd=dest,env=env,timeout=300).returncode
    record[step]=rc
    if rc:
        save()
        sys.exit(rc)
record['reproduced']=True
save()
