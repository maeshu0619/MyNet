"""Bounded exact fixed-Codec-preview cache pair and gated auto-stage smoke."""
import sys,time,json,subprocess
from pathlib import Path
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments');py=sys.executable
paths=[]
for label in ('producer','consumer'):
 root=B/f'report42_preview_pair_{label}';paths.append(root)
 args=[py,'-B','train.py','--test_route','12','--bd-curve-policy','--run-root',str(root),'--observer-stage','fixed','--learn','joint','--series','loot','--curves','2','--horizon-curves','8','--epsilon','.26','--validation-every','0','--budget','100','--reuse-run',str(B/'report42_compare_B_8_v2')]
 if label=='consumer':args+=['--reuse-run',str(paths[0])]
 with (O/f'preview_pair_{label}.log').open('w') as log:
  result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError(label+' failed; inspect log')
import torch,numpy as np
def equal(x,y):
 if torch.is_tensor(x):return torch.equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
 if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
 if isinstance(x,np.ndarray):return np.array_equal(x,y)
 return x==y
records=[]
for i in (1,2):
 a,b=[json.loads((p/f'curve_{i:06d}.json').read_text()) for p in paths]
 keys=['d1','d2','j_bd','pg_loss','optimization_loss','aux_loss','scorer_loss','primary_pg_audit','gradient_audit','updates','plan_hashes']
 checks={k:a['summary'][k]==b['summary'][k] for k in keys}
 checks['all_point_artifacts']=all(x[k]==y[k] for x,y in zip(a['points'],b['points']) for k in ['bits','d1_psnr','d2_psnr','final_plan_sha256','prune_hash','streams_sha256','decoded_sha256'])
 records.append(dict(curve=i,equal=checks,producer_seconds=a['summary']['seconds'],consumer_seconds=b['summary']['seconds'],reduction=1-b['summary']['seconds']/a['summary']['seconds'],producer_actual=a['summary']['new_actual'],consumer_actual=b['summary']['new_actual']))
a,b=[torch.load(p/'latest.pth',map_location='cpu') for p in paths]
state={k:equal(a[k],b[k]) for k in ['model','optimizer','rng','observer_rng','torch_rng','numpy_rng','python_rng','baselines','stage']}
(O/'preview_pair.json').write_text(json.dumps(dict(curves=records,state=state),indent=2))
if not all(state.values()) or not all(all(r['equal'].values()) for r in records):raise RuntimeError('Cache equivalence failed')
args=[py,'-B','train.py','--test_route','12','--bd-curve-policy','--run-root',str(B/'report42_auto10'),'--observer-stage','auto','--series','loot','--curves','10','--horizon-curves','16','--epsilon','.26','--validation-every','2','--validation-series','development/8i_loot_loot_vox10_1152_9f7fd7c6','--budget','250','--reuse-run',str(paths[0]),'--reuse-run',str(B/'report42_compare_B_8_v2'),'--reuse-run',str(B/'report42_compare_C_8_v2')]
(O/'auto10_command.json').write_text(json.dumps(args,indent=2))
with (O/'auto10.log').open('w') as log:
 result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
(O/'auto10_exit.json').write_text(json.dumps(dict(returncode=result.returncode)))
