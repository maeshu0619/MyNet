"""Read-only observer graph/shape diagnosis; no RD training or Codec calls."""
import sys,json,csv,time,hashlib,resource
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from models.route6.model import configuration,load_model,forward
from experiments.route12.plan import compile_atomic
from utils.bdrate.io import read_vertices
O=Path(__file__).parent;root=Path('/data/maejima/log/independent_experiments/report37_joint_cpu4');sha='af0df96b52e6d082280c981a06ac69de70265f34cd71590cb1d40796bb2a89bd';q=1.75
grid=root/'live_inputs'/sha/str(q)/'grid.ply';ctx=next((root/'observation_context'/sha/str(q)).glob('*.npz'));cp=root/'protected/observations_42.pth'
args=configuration(O/'diagnostic_cache','cpu');args.route6_allow_adjust=True;args._global_train_step=0
m=load_model(cp,args,legacy=True);torch.set_num_threads(2)
# Existing structure inventory reused
layers=[]
for name,mod in m.named_modules():
 ps=list(mod.parameters(recurse=False))
 if ps:layers.append(dict(name=name,type=type(mod).__name__,parameters=sum(p.numel() for p in ps),shapes={n:list(p.shape) for n,p in mod.named_parameters(recurse=False)},structure=str(mod) if not list(mod.children()) else type(mod).__name__))
x=read_vertices(grid)[0];trials=[]
def shape(v):
 if torch.is_tensor(v):return list(v.shape)
 if isinstance(v,(list,tuple)):return [shape(t) for t in v[:4]]
 if isinstance(v,dict):return {k:shape(t) for k,t in v.items() if torch.is_tensor(t)}
 return type(v).__name__
for training,seed in [(True,248)]:
 m.requires_grad_(training);seen=set();calls={};hooks=[]
 def capture(name):
  def hook(mod,inputs,outputs):
   seen.update(id(p) for p in mod.parameters(recurse=False));calls[name]=dict(input=shape(inputs),output=shape(outputs))
  return hook
 for name,mod in m.named_modules():
  if list(mod.parameters(recurse=False)):hooks.append(mod.register_forward_hook(capture(name)))
 torch.manual_seed(seed);np.random.seed(seed);t=time.perf_counter()
 with torch.set_grad_enabled(training):y,d,_=forward(m,x,grid,ctx,q,training)
 secs=time.perf_counter()-t
 for h in hooks:h.remove()
 actions=d['single_plan_shadow_teacher']['candidates'];p=compile_atomic(x,actions,('Prune',));lp=d.get('_joint_policy_log_prob');back=None
 if training and lp is not None and lp.requires_grad:
  t=time.perf_counter();lp.backward();back=time.perf_counter()-t
 grads={}
 for name,mod in m.named_children():
  ps=list(mod.parameters());grads[name]=dict(total=sum(p.numel() for p in ps),forward=sum(p.numel() for p in ps if id(p) in seen),grad_present=sum(p.numel() for p in ps if p.grad is not None),grad_nonzero=sum(int(torch.count_nonzero(p.grad)) for p in ps if p.grad is not None),score_grad_norm=sum(float(p.grad.double().square().sum()) for p in ps if p.grad is not None)**.5)
 leaf_gradients={n:dict(parameters=p.numel(),present=p.grad is not None,nonzero=int(torch.count_nonzero(p.grad)) if p.grad is not None else 0,norm=float(p.grad.double().norm()) if p.grad is not None else None) for n,p in m.named_parameters()}
 trial=dict(leaf_gradients=leaf_gradients,training=training,seed=seed,seconds=secs,backward_seconds=back,input_voxels=len(x),full_output_voxels=len(y),prune_remove=len(p.remove),prune_add=len(p.add),prune_sha=hashlib.sha256(p.remove.tobytes()+p.add.tobytes()).hexdigest(),operation_counts={op:sum(str(a['operation'])==op for a in actions) for op in ('Add','Prune','Adjust')},credit_family=d.get('joint_credit_family'),logp=float(lp.detach()) if lp is not None else None,gradients=grads,calls=calls,amount_indices=d.get('_joint_action',{}).get('amount_indices'),where_count={k:len(v) for k,v in d.get('_joint_action',{}).get('where_prefix_ids',{}).items()},peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 trials.append(trial);(O/'graph_where_trial.json').write_text(json.dumps(trials,indent=2));print(training,secs,trial['operation_counts'],trial['prune_remove'],trial['credit_family'],flush=True)
 m.zero_grad(set_to_none=True)
(O/'where_input_manifest.json').write_text(json.dumps(dict(checkpoint=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),grid=str(grid),context=str(ctx),encoder_0grad=getattr(args,'encoder_0grad',None),note='unit score gradient connectivity only; no optimizer/RD improvement test'),indent=2))
