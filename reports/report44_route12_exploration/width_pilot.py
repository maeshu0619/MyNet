"""After the frequency comparison, two fixed-weight, three-frame width diagnostics.

No architecture/objective changes or 16/32-curve launches. Three curves assess
diversity/stability only, not learning capacity or a final exploration choice.
"""
import json,time,subprocess,concurrent.futures,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
BASE=Path('/data/maejima/log/independent_experiments')
def one(label,temperature,sigma):
    root=BASE/f'report44_width_{label}_none_cpu'
    if root.exists():raise FileExistsError(root)
    args=[sys.executable,'-B',str(OUT/'entry.py'),'--run-root',str(root),'--cpu-diagnostic',
        '--observer-stage','full','--series','loot,redandblack,david','--curves','3','--horizon-curves','32',
        '--validation-every','0','--checkpoint-every','1','--epsilon','.45','--epsilon-floor','.08',
        '--temperature',str(temperature),'--amount-sigma-scale',str(sigma),'--learn','none','--credit','rb','--budget','200']
    for name in ['report44_initial_cpu_v2','report44_e45_none_cpu','report44_e26_none_cpu','report44_e60_none_cpu']:
        args+=['--reuse-run',str(BASE/name)]
    (OUT/f'width_{label}_command.json').write_text(json.dumps(args,indent=2))
    start=time.monotonic()
    with (OUT/f'width_{label}.log').open('x') as f:result=subprocess.run(args,cwd=str(REPO),stdout=f,stderr=subprocess.STDOUT)
    return dict(label=label,temperature=temperature,sigma_scale=sigma,root=str(root),exit_code=result.returncode,seconds=time.monotonic()-start)
def main():
    deadline=time.monotonic()+10800
    while True:
        values=json.loads((OUT/'cohort_to8_saved.json').read_text())
        if any(v.get('exit_code',0)!=0 for v in values):raise RuntimeError('Frequency trial failed; do not silently proceed')
        if len(values)==6:break
        if time.monotonic()>deadline:raise TimeoutError('Frequency trial did not finish')
        time.sleep(10)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(one,*v) for v in [('hot135',1.35,1.),('sigma150',1.,1.5)]]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result());(OUT/'width_pilot_jobs.json').write_text(json.dumps(results,indent=2));print(results[-1],flush=True)
    assert all(v['exit_code']==0 for v in results)
if __name__=='__main__':main()
