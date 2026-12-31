"""Bounded real-cloud continuous/split test (two curves each), queued after A/B/C."""
import sys,json,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
O=Path(__file__).parent;py=sys.executable;base=Path('/data/maejima/log/independent_experiments')
cont=base/'report42_current_cont2';split=base/'report42_current_split2'
common=['--series','loot','--observer-stage','fusion','--horizon-curves','8','--epsilon','.26','--epsilon-floor','.08','--validation-every','0','--budget','100','--reuse-run',str(base/'report42_continuous2_fusion_v2'),'--reuse-run',str(base/'report42_preview_pair_producer')]
initial_digest=None
for root,target,resume,mode in [(cont,2,False,'train'),(split,1,False,'initialize'),(split,1,True,'train'),(split,2,True,'train')]:
 args=[py,'-B','train.py','--test_route','12','--bd-curve-policy','--run-root',str(root),'--curves',str(target)]+common
 if root==split:args+=['--reuse-run',str(cont)]
 if mode=='initialize':args+=['--mode','initialize']
 if resume:args+=['--resume']
 with (O/('resume_'+root.name+'_'+str(target)+'_'+mode+'.log')).open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
 if mode=='initialize':
  import hashlib
  initial_digest=hashlib.sha256((root/'initial.pth').read_bytes()).hexdigest()
  (root/'latest.pth').rename(root/'boundary0_latest.pth') # Preserve the zero-boundary checkpoint; test initial fallback.
 if resume and root==split:
  assert hashlib.sha256((root/'initial.pth').read_bytes()).hexdigest()==initial_digest,'Resume rewrote initial checkpoint'
a=torch.load(cont/'latest.pth',map_location='cpu');b=torch.load(split/'latest.pth',map_location='cpu')
def equal(x,y):
 if torch.is_tensor(x):return torch.equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
 if isinstance(x,(tuple,list)):return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
 if hasattr(x,'dtype'):return bool((x==y).all())
 return x==y
check={k:equal(a[k],b[k]) for k in ['model','observer','optimizer','rng','observer_rng','torch_rng','numpy_rng','python_rng','stage','baselines','optimizer_updates']}
check['initial_checkpoint_unchanged_on_zero_boundary_resume']=initial_digest==hashlib.sha256((split/'initial.pth').read_bytes()).hexdigest()
check['deterministic_curve_metrics_and_plans']=all(all(x[k]==y[k] for k in ('d1','d2','j_bd','plan_hashes')) for x,y in zip(a['records'],b['records']))
(O/'latest_resume_equality.json').write_text(json.dumps(check,indent=2));print(check,flush=True)
