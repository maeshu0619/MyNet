"""Run only the authorized bounded epsilon comparison, preserving every old Run."""
import argparse,json,time,subprocess,concurrent.futures,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
BASE=Path('/data/maejima/log/independent_experiments')
PY='/home/maejima/miniconda3/envs/myOA/bin/python'
SHARED=BASE/'report44_initial_cpu_v2'
def command(epsilon,learn,target,root):
    runtime=BASE/'report44_comparison_code/myNet/runtime_exploration.py'
    values=[PY,'-B',str(runtime),'--run-root',str(root),'--cpu-diagnostic',
        '--observer-stage','full','--series','loot,redandblack,david','--curves',str(target),
        '--horizon-curves','32','--validation-every','0','--checkpoint-every','1',
        '--epsilon',str(epsilon),'--epsilon-floor','.08','--learn',learn,'--credit','rb','--budget','400']
    for n in ['report44_initial_cpu_v2','report41_cpu_curve_v4','report41_cpu_curve_v5','report41_cpu_curve_v6',
              'report43_cpu_full_v4','report43_cpu_curve_control','report43_cpu_training_greedy8']:
        values+=['--reuse-run',str(BASE/n)]
    if (root/'config.json').exists():values+=['--resume']
    return values
def task(epsilon,learn,target):
    label=f"e{int(round(epsilon*100)):02d}_{learn}"
    root=BASE/('report44_'+label+'_cpu')
    completed=len(json.loads((root/'history.json').read_text())) if (root/'history.json').exists() else 0
    if completed>=target:return dict(label=label,root=str(root),already_complete=completed)
    cmd=command(epsilon,learn,target,root)
    logfile=OUT/f'{label}_to{target}_saved.log'
    if logfile.exists():raise FileExistsError(logfile)
    (OUT/f'{label}_to{target}_saved_command.json').write_text(json.dumps(cmd,indent=2))
    tick=time.monotonic()
    with logfile.open('x') as f:
        result=subprocess.run(cmd,cwd=str(BASE/'report44_comparison_code/myNet'),stdout=f,stderr=subprocess.STDOUT)
    return dict(label=label,root=str(root),exit_code=result.returncode,wall_seconds=time.monotonic()-tick)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--curves',type=int,choices=[3,8,16,32],default=3);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.curves>8:p.error('16/32 require a separate evidence-based selected-arm command, not six automatic long trials')
    deadline=time.monotonic()+3600
    while not (SHARED/'initial_evaluation.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Shared initialization incomplete')
        time.sleep(3)
    jobs=[(e,learn,a.curves) for e in (.26,.45,.60) for learn in ('joint','none')]
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(task,*j) for j in jobs]
        for f in concurrent.futures.as_completed(futures):
            value=f.result();results.append(value)
            (OUT/f'cohort_to{a.curves}_saved.json').write_text(json.dumps(results,indent=2))
            print(value,flush=True)
    if any(r.get('exit_code',0)!=0 for r in results):raise RuntimeError('Some capped trials failed; preserve their logs, do not treat as completed')
if __name__=='__main__':main()
