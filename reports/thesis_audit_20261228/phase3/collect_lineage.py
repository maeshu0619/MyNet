from pathlib import Path
import torch,json,hashlib,csv
O=Path(__file__).parent
R=Path('/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b')
paths=list((R/'protected').glob('*.pth'))+[R/'route10_initial.pth']
def describe(v,depth=0):
 if torch.is_tensor(v):return {'tensor':list(v.shape),'dtype':str(v.dtype)}
 if isinstance(v,dict):
  if depth>=2:return {'keys':list(map(str,v))[:60],'length':len(v)}
  return {str(k):describe(x,depth+1) for k,x in v.items() if k not in ('optimizer','rng','torch_rng','numpy_rng','python_rng','cuda_rng','history','archive')}
 if isinstance(v,(list,tuple)):
  if len(v)>16:return {'length':len(v),'sample':[describe(x,depth+1) for x in v[:2]]}
  return [describe(x,depth+1) for x in v]
 if isinstance(v,(str,int,float,bool)) or v is None:return v
 return str(type(v))
results=[]
for p in paths:
 if not p.exists():continue
 d=torch.load(p,map_location='cpu')
 results.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'metadata':describe(d)})
(O/'checkpoint_lineage_metadata.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
(O/'validation_latest.csv').write_bytes((R/'validation.csv').read_bytes())
csv.field_size_limit(100000000)
with (R/'training.csv').open() as f:
 rows=list(csv.DictReader(f))
last=rows[-64:]
keys=['step','update','seconds','step_seconds','new_actual','reused','keep','candidate_count','candidate_both_count','false_accept','regret','cf_status','cf_candidates','cf_risk','measured_rd','phase','epsilon']
summary={'source':str(R/'training.csv'),'rows':len(rows),'last64':[{k:r[k] for k in keys if k in r} for r in last],'columns':list(rows[0]) if rows else []}
(O/'latest_log_excerpt.json').write_text(json.dumps(summary,indent=2))
for f in ('split.json','active_config.json'):
 if (R/f).exists():(O/('runtime_'+f)).write_bytes((R/f).read_bytes())
print(json.dumps([{'file':Path(x['path']).name,'keys':list(x['metadata'])[:18]} for x in results],ensure_ascii=False))
print('saved training rows',len(rows))
