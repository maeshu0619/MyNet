"""Complete ONLY the already authorized one-to-two CPU resume diagnostic."""
import json,time,subprocess,hashlib,fcntl
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
BASE=Path('/data/maejima/log/independent_experiments')
SPLIT=BASE/'report43_cpu_v5_split';CONT=BASE/'report43_cpu_v5_continuous'
PY='/home/maejima/miniconda3/envs/myOA/bin/python'
deadline=time.monotonic()+3600
def finished(root,count):
    if not (root/'qualification.json').is_file() or not (root/'history.json').is_file():return False
    try:history=json.loads((root/'history.json').read_text())
    except (OSError,json.JSONDecodeError):return False
    if len(history)!=count:return False
    with (root/'.lock').open('r') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        fcntl.flock(stream,fcntl.LOCK_UN)
    return True
while not finished(SPLIT,1):
    if time.monotonic()>deadline:raise TimeoutError('Capped CPU split has not completed; no additional training launched')
    time.sleep(3)
before=hashlib.sha256((SPLIT/'initial.pth').read_bytes()).hexdigest()
command=[PY,'-B','train.py','--test_route','12','--full-bd-policy','--run-root',str(SPLIT),
    '--cpu-diagnostic','--observer-stage','full','--horizon-curves','8','--series','loot',
    '--credit','rb','--checkpoint-every','2','--validation-every','0','--budget','160',
    '--reuse-run',str(BASE/'report43_cpu_full_v4'),'--reuse-run',str(BASE/'report43_cpu_auto_v5'),
    '--curves','2','--resume']
with (OUT/'cpu_v5_resume.log').open('w') as stream:
    subprocess.run(command,cwd=str(REPO),stdout=stream,stderr=subprocess.STDOUT,check=True)
after=hashlib.sha256((SPLIT/'initial.pth').read_bytes()).hexdigest()
(OUT/'resume_v5_initial_protection.json').write_text(json.dumps(dict(before=before,after=after,unchanged=before==after,command=command),indent=2))
assert before==after
while not finished(CONT,2):
    if time.monotonic()>deadline:raise TimeoutError('Continuous CPU comparison has not completed')
    time.sleep(3)
subprocess.run([PY,'-B',str(OUT/'check_resume.py'),CONT.name,SPLIT.name,'resume_v5_equality.json'],cwd=str(REPO),check=True)
