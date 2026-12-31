"""Three matched-budget SHORT experiments only, never a long-training launcher."""
import subprocess,json,time,os
from pathlib import Path
O=Path(__file__).parent;py='/home/maejima/miniconda3/envs/myOA/bin/python';base=Path('/data/maejima/log/independent_experiments')
val='development/8i_loot_loot_vox10_1152_9f7fd7c6'
results=[]
for label,observer,objective in [('A','fixed','point-j'),('B','fixed','bd'),('C','where','bd')]:
 root=base/f'report42_compare_{label}_8_v2'
 if root.exists():raise FileExistsError(root)
 args=[py,'-B','train.py','--test_route','12','--bd-curve-policy','--run-root',str(root),'--series','loot','--observer-stage',observer,'--objective',objective,'--curves','8','--horizon-curves','8','--epsilon','.26','--epsilon-floor','.08','--seed','247','--validation-every','4','--validation-series',val,'--budget','400','--reuse-run','/data/maejima/log/independent_experiments/report42_compare_A_8_v1']
 started=time.time();samples=[]
 with (O/f'compare_{label}_v2.log').open('w') as log:
  child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
  while child.poll() is None:
   try:
    stat=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    samples.append(dict(elapsed=time.time()-started,gpu=stat))
   except Exception as error:samples.append(dict(error=str(error)))
   time.sleep(5)
 rc=child.returncode;results.append(dict(label=label,args=args,returncode=rc,seconds=time.time()-started,gpu_samples=samples))
 (O/'comparison_processes_v2.json').write_text(json.dumps(results,indent=2))
 if rc:print('Trial failed; preserve evidence and stop the queue',label,rc,flush=True);break
 print('TRIAL_COMPLETE',label,flush=True)
