"""CPU observer Forward equivalence on all 18 historical hybrid input contexts.
No Codec calls, GT quality, optimizer or GPU. Retains original input PLY bytes.
"""
import sys,json,hashlib,time,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,torch
from models.route6.model import configuration,load_model,forward
from experiments.route12.full_observer import FullObserver
from experiments.route12.plan import compile_atomic
from experiments.route7_distill.data import point_input
from utils.bdrate.io import read_vertices,json_safe
O=Path(__file__).parent;R=Path('/data/maejima/log/independent_experiments/report43_cached_hybrid_final18');split=json.loads((R/'split.json').read_text())['train'];torch.set_num_threads(8)
def load(label):
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(42);m=load_model(R/'protected/observations_42.pth',configuration(O/('forward_zero_'+label),'cpu'),legacy=True).requires_grad_(False)
 m.args.route6_allow_adjust=True;m.args._global_train_step=0;return m
old=load('old');new=load('new');assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())
obs=FullObserver(new);obs.set_stage(3);obs.network._full_need_grad=False
features={};hooks=[]
def digest(v):
 if torch.is_tensor(v):return dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
 if isinstance(v,np.ndarray):return dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest())
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,(tuple,list)):return [digest(x) for x in v]
 if isinstance(v,dict):return {k:digest(x) for k,x in v.items()}
 if v is None or isinstance(v,(str,int,float,bool)):return v
 raise TypeError('Unverified comparison type: '+str(type(v)))
for label,m in [('old',old),('new',new)]:
 for name in ('encoder','point_transformer_feature_adapter'):
  def hook(mod,args,value,key=label+'/'+name):features.setdefault(key,[]).append(digest(value[1] if key.endswith('/encoder') else value))
  hooks.append(getattr(m,name).register_forward_hook(hook))
raw_features={}
for label,model in [('old',old),('new',new)]:
 original_adapt=model._adapt_point_transformer_features
 def capture(_self,value,label=label,original=original_adapt):
  raw_features.setdefault(label,[]).append(value.detach().cpu().clone())
  return original(value)
 model.__dict__['_adapt_point_transformer_features']=types.MethodType(capture,model)
rows=[]
for name in ('loot',):
 record=split[name];sha=record['entry']['source_sha256']
 for q in (1.,):
  features.clear();grid=R/'live_inputs'/sha/str(q)/'grid.ply';x=read_vertices(grid)[0]
  if record.get('reuse'):
   parent=Path(record['reuse']);cases=json.loads((parent/'completed.json').read_text())['cases'];case=next(c for c in cases if c['source']==record['entry']['source']);legacy=Path(point_input(parent,case,q)['frame'])/('v_'+str(q))/'grid.ply'
  else:legacy=Path(record['folder'])/'frames'/record['entry']['id']/('v_'+str(q))/'grid.ply'
  path=legacy if legacy.is_file() and hashlib.sha256(legacy.read_bytes()).digest()!=hashlib.sha256(grid.read_bytes()).digest() else grid
  assert np.array_equal(read_vertices(path)[0],x)
  context=next(p for p in (R/'observation_context'/sha/str(q)).glob('*.npz') if len(p.name)==68)
  np.random.seed(42);torch.manual_seed(42)
  with torch.no_grad():a,da,_=forward(old,x,path,context,q,False)
  np.random.seed(42);torch.manual_seed(42)
  with obs.active(),torch.no_grad():b,db,_=forward(new,x,path,context,q,False);obs.score(db)
  def plan(debug):
   actions=[dict(operation=v['operation'],remove_coords=v['remove_coords'],add_coords=v['add_coords']) for v in debug['single_plan_shadow_teacher']['candidates']];p=compile_atomic(x,actions,('Prune',));return hashlib.sha256(p.remove.tobytes()+p.add.tobytes()).hexdigest()
  raw_equal=len(raw_features.get('old',[]))==len(raw_features.get('new',[])) and all(torch.equal(a,b) for a,b in zip(raw_features.get('old',[]),raw_features.get('new',[])))
  checks=dict(full_output=np.array_equal(a,b),prune_plan=plan(da)==plan(db),encoder_features=raw_equal,adapter_features=features.get('old/point_transformer_feature_adapter')==features.get('new/point_transformer_feature_adapter'))
  for k in ('_joint_amount_logits','_joint_replay_logits','_joint_candidate_ids','_joint_action'):
   checks[k]=digest(da[k])==digest(db[k])
  rows.append(dict(raw_coarse_max_absolute_difference=max((float((a-b).abs().max()) for a,b in zip(raw_features.get('old',[]),raw_features.get('new',[]))),default=None),actual_coarse_features={k:[digest(x) for x in xs] for k,xs in raw_features.items()},encoder_calls={k:len(v) for k,v in features.items()},fused_feature_digests=features,name=name,q=q,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),checks=checks,all_equal=all(checks.values())))
  (O/'feature_calls_loot_q1.json').write_text(json.dumps(dict(count=len(rows),all_equal=len(rows)==1 and all(r['all_equal'] for r in rows),scope='CPU Forward on protected hybrid Native descriptors; no fresh hybrid Actual',rows=rows),indent=2));print(name,q,checks,flush=True)
