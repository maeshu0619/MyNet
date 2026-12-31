"""Process-local conditional Prune order adaptation. Other latent distributions frozen."""
import ast,copy,inspect,textwrap,types
import torch
from torch import nn
from models.utils.training.joint_voxel_policy import sample_where_order,where_prefix_log_prob
class PruneWhere(nn.Module):
 def __init__(self,observer):
  super().__init__();a=observer.actuator
  self.actor=copy.deepcopy(a.den6_candidate_actor);self.proposal=copy.deepcopy(a.den6_candidate_proposal)
  # The six direct native/exploration parameters are not adapted.
  for n,p in self.actor.named_parameters():p.requires_grad_(n.startswith(('0.','2.')))
  self.proposal.requires_grad_(True)
  self.reference=(a.den6_candidate_actor,a.den6_candidate_proposal)
  if any(p.requires_grad for m in self.reference for p in m.parameters()):raise ValueError('Reference observer must be frozen')
  self.trace=[];self.stochastic=False;self.rng=torch.Generator().manual_seed(247)
 def order(self,operation,logits,features,*args,**kwargs):
  if operation!='Prune':return sample_where_order(logits,0.,False)
  with torch.enable_grad():
   feature_path=getattr(self,'feature_path',None)
   x=feature_path.actor_features(features) if feature_path is not None else features.detach()
   current=self.actor(x).reshape(-1)+2*torch.nn.functional.softsign((self.proposal(x).reshape(-1)-self.proposal(x).mean())/2)
   with torch.no_grad():
    a,b=self.reference;fixed=features.detach();ref=a(fixed).reshape(-1)+2*torch.nn.functional.softsign((b(fixed).reshape(-1)-b(fixed).mean())/2)
   z=logits.detach()+(current-ref)
   if self.stochastic:
    valid=torch.nonzero(torch.isfinite(z),as_tuple=False).flatten()
    u=torch.rand((len(valid),),generator=self.rng).to(z.device).clamp(1e-7,1-1e-7)
    order=valid[(z[valid]-torch.log(-torch.log(u))).argsort(descending=True)]
   else:order=sample_where_order(z,0.,False)
  self.trace.append((z,order,logits.detach()));return order
 def score(self,debug):
  if not self.trace:
   self.last_attempted=0;self.last_trace=dict(stochastic=self.stochastic,pool_size=0,attempted=0,prefix_ids=[],prefix_indices=[])
   self.kl=next(self.parameters()).sum()*0
   return self.kl
  if len(self.trace)!=1:raise RuntimeError('Expected one Prune pool per observer forward')
  z,order,ref=self.trace[0];n=len(debug['_joint_action']['where_prefix_ids']['Prune']);self.last_attempted=n
  ids=debug['_joint_candidate_ids']['Prune'];actual=debug['_joint_action']['where_prefix_ids']['Prune']
  expected=[ids[i] for i in order[:n].detach().cpu().tolist()]
  if expected!=actual:raise RuntimeError('Prune likelihood prefix differs from executor attempts')
  self.last_trace=dict(stochastic=self.stochastic,pool_size=len(ids),attempted=n,prefix_ids=actual,prefix_indices=order[:n].detach().cpu().tolist())
  with torch.enable_grad():
   if n and len(order):
    l0=torch.log_softmax(ref[order],0);l=torch.log_softmax(z[order],0)
    self.kl=(l0.exp()*(l0-l)).sum()
   else:self.kl=z[torch.isfinite(z)].sum()*0
   return where_prefix_log_prob(z,order,n,1.,self.stochastic,temperature_override=1.)
 def attach(self,observer):
  # Clone only the method in this observer instance. Legacy class/source untouched.
  cls=type(observer.actuator);found=[]
  marker='order_tensor = sample_where_order(policy_logits,'
  for name,method in inspect.getmembers(cls,inspect.isfunction):
   if inspect.isfunction(method):
    source=textwrap.dedent(inspect.getsource(method))
    if marker in source:found.append((name,method,source))
  if len({id(m) for n,m,s in found})!=1:raise RuntimeError('Observer source contract changed')
  name,method,source=found[0]
  source=source.replace(marker,'order_tensor = self._bd_order(operation, policy_logits, candidate_actor_features[operation],')
  namespace=dict(method.__globals__);exec(compile(source,inspect.getsourcefile(method),'exec'),namespace)
  observer.actuator.__dict__['_bd_order']=self.order
  for alias,_,_ in found:
   observer.actuator.__dict__[alias]=types.MethodType(namespace[method.__name__],observer.actuator)
