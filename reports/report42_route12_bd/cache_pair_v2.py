"""Two frozen-weight curves per path: exact losses, raw gradients and artifacts."""
import time,json,subprocess,sys
from pathlib import Path
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments')
while True:
 p=O/'comparison_processes_v2.json'
 if p.exists():
  r=json.loads(p.read_text())
  if any(v['returncode'] for v in r):raise RuntimeError('Comparison failed')
  if len(r)==3:break
 time.sleep(5)
paths=[]
for label,extra in [('fresh',['--fresh-fixed-inputs','--geometry-cache-size','0']),('reuse',[])]:
 root=B/f'report42_cache_pair_{label}_v2';paths.append(root)
 args=[sys.executable,'-B','train.py','--test_route','12','--bd-curve-policy','--run-root',str(root),'--observer-stage','fixed','--learn','joint','--series','loot','--curves','2','--horizon-curves','8','--epsilon','.26','--validation-every','0','--budget','100','--reuse-run',str(B/'report42_compare_A_8_v2'),'--reuse-run',str(B/'report42_compare_B_8_v2')]+extra
 with (O/f'cache_pair_{label}_v2.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
results=[]
for i in (1,2):
 a,b=[json.loads((p/f'curve_{i:06d}.json').read_text()) for p in paths]
 fields=['d1','d2','j_bd','pg_loss','optimization_loss','aux_loss','scorer_loss','primary_pg_audit','gradient_audit','updates','plan_hashes']
 check={k:a['summary'][k]==b['summary'][k] for k in fields}
 point_fields=['bits','d1_psnr','d2_psnr','final_plan_sha256','prune_hash','streams_sha256','decoded_sha256']
 check['all_point_artifacts']=all(x[k]==y[k] for x,y in zip(a['points'],b['points']) for k in point_fields)
 results.append(dict(curve=i,equality=check,fresh_seconds=a['summary']['seconds'],reuse_seconds=b['summary']['seconds'],fresh_actual=a['summary']['new_actual'],reuse_actual=b['summary']['new_actual'],reduction=1-b['summary']['seconds']/a['summary']['seconds']))
import torch
checkpoints=[torch.load(p/'latest.pth',map_location='cpu') for p in paths]
def equal(x,y):
 if torch.is_tensor(x):return torch.equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
 if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
 return x==y
state_equal={k:equal(checkpoints[0][k],checkpoints[1][k]) for k in ('model','optimizer','rng','torch_rng','observer_rng','baselines','stage')}
(O/'cache_pair_state_v2.json').write_text(json.dumps(state_equal,indent=2))
(O/'cache_pair_v2.json').write_text(json.dumps(results,indent=2));print(results,flush=True)
