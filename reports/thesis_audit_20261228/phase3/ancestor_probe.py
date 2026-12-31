import torch,json,hashlib
from pathlib import Path
O=Path(__file__).parent
paths=[Path('/data/maejima/log/independent_experiments/route8_stable_20261207_0220/best_verified_control_000008.pth'),Path('/data/maejima/log/independent_experiments/route9_20261209_130303/steps/000000/checkpoint.pth'),Path('/data/maejima/log/independent_experiments/route9_20261209_130303/steps/000128/checkpoint.pth')]
root=torch.load('/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b/protected/root.pth',map_location='cpu')['model'];root={k[5:]:v for k,v in root.items() if k.startswith('root.')}
out=[]
for p in paths:
 if not p.is_file():continue
 d=torch.load(p,map_location='cpu');s=d['model'];matched=[k for k,v in root.items() if k in s and v.shape==s[k].shape]
 out.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'step':d.get('step'),'schema':d.get('schema'),'keys':list(d),'config':d.get('config'),'matched_tensors':len(matched),'equal_tensors':sum(torch.equal(root[k],s[k]) for k in matched),'different_tensor_names':[k for k in matched if not torch.equal(root[k],s[k])],'unmatched_root':[k for k in root if k not in matched]})
(O/'ancestor_root_comparison.json').write_text(json.dumps(out,indent=2,default=str))
print(json.dumps([{k:v for k,v in r.items() if k in ('path','step','matched_tensors','equal_tensors','different_tensor_names')} for r in out]))
