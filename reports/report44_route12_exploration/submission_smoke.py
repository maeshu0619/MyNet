"""Two bounded latest-revision runs: continuous2 versus split1+resume2."""
import concurrent.futures,json,subprocess,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
LOG=Path('/data/maejima/log/independent_experiments/report44_submission_final_checks')
BASE=Path('/data/maejima/log/independent_experiments')
def run(label,argv):
    cmd=[sys.executable,'-B',str(OUT/'formal.py')]+argv
    (OUT/f'{label}_command.json').write_text(json.dumps(cmd,indent=2))
    path=OUT/f'{label}.log'
    with path.open('x') as f:r=subprocess.run(cmd,cwd=str(REPO),stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(label+' failed; log retained')
    root=next(line.split(' ',1)[1] for line in path.read_text().splitlines() if line.startswith('ROUTE12_RUN_ROOT '))
    return root
def task(split):
    label='submission_split' if split else 'submission_continuous'
    args=['--log-root',str(LOG),'--diagnostic','--cpu-diagnostic','--curves','1' if split else '2',
          '--horizon-curves','32','--validation-every','0','--checkpoint-every','1','--budget','160']
    for name in ['report44_initial_cpu_v2','report44_e26_joint_cpu','report44_e26_none_cpu']:
        args+=['--reuse-run',str(BASE/name)]
    root=run(label,args)
    if split:run('submission_resume',['--run-root',root,'--resume','--curves','2'])
    return dict(kind=label,root=root)
def main():
    values=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for f in concurrent.futures.as_completed([pool.submit(task,s) for s in [False,True]]):
            values.append(f.result());(OUT/'submission_smoke_roots.json').write_text(json.dumps(values,indent=2));print(values[-1],flush=True)
if __name__=='__main__':main()
