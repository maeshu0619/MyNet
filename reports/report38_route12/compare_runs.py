from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from experiments.route12.joint_storage import load_history
base=Path('/data/maejima/log/independent_experiments')
a=torch.load(base/'report38_final_fast/latest.pth',map_location='cpu');b=torch.load(base/'report38_legacy_v2/latest.pth',map_location='cpu')
ah=load_history(base/'report38_final_fast',a['history_files']);bh=b['history']
def eq(x,y):
 if torch.is_tensor(x):return torch.equal(x,y)
 if isinstance(x,np.ndarray):return np.array_equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(eq(v,y[k]) for k,v in x.items())
 if isinstance(x,(tuple,list)):return len(x)==len(y) and all(eq(i,j) for i,j in zip(x,y))
 return x==y
checks={k:eq(a[k],b[k]) for k in ('model','optimizer','rng','torch_rng','numpy_rng','python_rng','archive')}
checks['point_results']=all(all(eq(x[k],y[k]) for k in ('chosen','bits','d1_psnr','d2_psnr','loss','final_plan_sha256','module_grad','module_update')) for x,y in zip(ah,bh))
def stats(rows):
 v=np.array([r['seconds'] for r in rows]);return dict(mean=float(v.mean()),median=float(np.median(v)),p95=float(np.percentile(v,95)),actual=sum(r['new_actual'] for r in rows),cache=sum(r['reused'] for r in rows))
result=dict(checks=checks,fast=stats(ah),legacy=stats(bh),note='CPU cached 4 points; includes process/environment startup, not matched hybrid or cold speed proof; profiler/plot-only changes after measured revision explicitly documented')
Path('reports/report38_route12/comparison.json').write_text(json.dumps(result,indent=2));print(result)
