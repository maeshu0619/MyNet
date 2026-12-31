"""Bounded real-cloud continuous/split test (two curves each), queued after A/B/C."""
import sys,json,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
O=Path(__file__).parent;py=sys.executable;base=Path('/data/maejima/log/independent_experiments')
# Respect the ongoing short comparison's GPU ownership; do not stop it.
while not (O/'comparison_processes_v2.json').exists() or len(json.loads((O/'comparison_processes_v2.json').read_text()))<3:
 if (O/'comparison_processes_v2.json').exists() and any(r['returncode'] for r in json.loads((O/'comparison_processes_v2.json').read_text())):
  raise RuntimeError('Comparison failed; diagnose before extra tests')
 time.sleep(5)
cont=base/'report42_continuous2_fusion_v2';split=base/'report42_split2_fusion_v2'
common=['--series','loot','--observer-stage','fusion','--horizon-curves','8','--epsilon','.26','--epsilon-floor','.08','--validation-every','0','--budget','100']
for root,target,resume in [(cont,2,False),(split,1,False),(split,2,True)]:
 args=[py,'-B','train.py','--test_route','12','--bd-curve-policy','--run-root',str(root),'--curves',str(target)]+common
 if root==split:args+=['--reuse-run',str(cont)]
 if resume:args+=['--resume']
 with (O/('resume_'+root.name+'_'+str(target)+'.log')).open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
a=torch.load(cont/'latest.pth',map_location='cpu');b=torch.load(split/'latest.pth',map_location='cpu')
def equal(x,y):
 if torch.is_tensor(x):return torch.equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
 if isinstance(x,(tuple,list)):return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
 if hasattr(x,'dtype'):return bool((x==y).all())
 return x==y
check={k:equal(a[k],b[k]) for k in ['model','observer','optimizer','rng','observer_rng','torch_rng','numpy_rng','python_rng','stage','baselines','optimizer_updates']}
check['deterministic_curve_metrics_and_plans']=all(all(x[k]==y[k] for k in ('d1','d2','j_bd','plan_hashes')) for x,y in zip(a['records'],b['records']))
(O/'real_resume_equality.json').write_text(json.dumps(check,indent=2));print(check,flush=True)
