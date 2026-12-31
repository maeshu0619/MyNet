import json,hashlib,sys
from pathlib import Path
import torch,numpy as np
P=Path('/data/maejima/log/independent_experiments');out=Path(__file__).parent
A=P/(sys.argv[1] if len(sys.argv)>1 else 'report43_cpu_full_v4');B=P/(sys.argv[2] if len(sys.argv)>2 else 'report43_cpu_split_v4')
a=torch.load(A/'curve_000002.pth',map_location='cpu');b=torch.load(B/'latest.pth',map_location='cpu')
def equal(x,y):
 if torch.is_tensor(x):return torch.is_tensor(y) and torch.equal(x,y)
 if isinstance(x,np.ndarray):return isinstance(y,np.ndarray) and np.array_equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
 if isinstance(x,(tuple,list)):return len(x)==len(y) and all(equal(v,w) for v,w in zip(x,y))
 return x==y

def signature(x):
 if torch.is_tensor(x):return [str(x.dtype),list(x.shape),hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()]
 if isinstance(x,dict):return {k:signature(v) for k,v in sorted(x.items())}
 if isinstance(x,(tuple,list)):return [signature(v) for v in x]
 return x
checks={k:equal(a[k],b[k]) for k in ['model','observer','optimizer','rng','torch_rng','numpy_rng','python_rng','observer_rng','cuda_rng','stage','optimizer_updates']}
checks['reference_distributions']=sorted(json.dumps(signature(v),sort_keys=True) for v in a['observer_reference'].values())==sorted(json.dumps(signature(v),sort_keys=True) for v in b['observer_reference'].values())
checks['bd_ema']=all(a['baselines'][k]['bd']==b['baselines'][k]['bd'] and a['baselines'][k]['point_j']==b['baselines'][k]['point_j'] for k in a['baselines'])
for key in ['d1','d2','j_bd','prune_hashes','plan_hashes','stream_hashes','decoded_hashes','primary_pg_audit','gradient_audit','post_clip_audit','updates','relative_updates']:
 checks[key]=all(equal(x[key],y[key]) for x,y in zip(a['records'],b['records']))
result=dict(all_equal=all(checks.values()),checks=checks,continuous=str(A/'curve_000002.pth'),split=str(B/'latest.pth'),scope='CPU diagnostic; two completed curves, split after one; wall time and run-local reference keys excluded',reference_path_keys='run-local paths intentionally differ; distribution tensor values checked')
(out/(sys.argv[3] if len(sys.argv)>3 else 'resume_equality.json')).write_text(json.dumps(result,indent=2));print(result)
assert result['all_equal']
