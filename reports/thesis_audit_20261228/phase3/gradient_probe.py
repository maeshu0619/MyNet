"""CPU-only isolated graph probe; synthetic feature fixtures, NOT RD training."""
import sys,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from models.route9.policy import EditingPolicy
from experiments.route9_joint.value import ValuePolicy
from experiments.route9_precision.learner import Ranker
from experiments.route9_toprefine.model import DeltaHead
from experiments.route9_selector.train import Head
from experiments.route10.proposal import Actor
from experiments.route10.preview import Scorer
from experiments.route12.adaptive_actor import ContextActor
O=Path(__file__).parent;R=Path('/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b')
torch.set_num_threads(2);torch.manual_seed(20261229)
load=lambda s:torch.load(R/'protected'/s,map_location='cpu')
root=EditingPolicy();sd=load('root.pth')['model'];root.load_state_dict({k[5:]:v for k,v in sd.items() if k.startswith('root.')})
prune=ValuePolicy();prune.load_state_dict(load('prune.pth')['value'])
fine=Ranker();fine.load_state_dict(load('fine.pth')['model'])
top=DeltaHead();top.load_state_dict(load('top.pth')['model'])
s=load('selector64.pth');selector=Head(s['spec']);selector.load_state_dict(s['model'])
a=Actor();old=torch.load(R/'route10_initial.pth',map_location='cpu');a.load_state_dict(old['actor']);actor=ContextActor.inherit(a,True)
scorer=Scorer();scorer.load_state_dict(old['scorer'])
c=root.count.mean.detach()+.001*root.count.scale.detach().clamp_min(.05)*torch.randn(68);ac=.001*torch.randn(5,11);ex=root.count.extra_mean.detach()+.001*root.count.extra_scale.detach().clamp_min(1e-4)*torch.randn(5,12);st=.001*torch.randn(5,41)
x24=torch.randn(5,24);x43=torch.randn(5,43);x52=torch.randn(5,52);x72=torch.randn(5,72);x19=torch.randn(5,19)
geo=[{'rate':float(i)*.01,'geometry':[.01,.02,.03,.04]} for i in range(5)]
functions={
'first.root':(root,lambda:root(c,ac,ex,st),False),
'first.prune':(prune,lambda:prune.scores(x24),False),
'first.fine':(fine,lambda:fine.utility(x43),False),
'first.top':(top,lambda:-top(x52).amax(1),False),
'first.selector':(selector,lambda:-selector(x72)[0].amax(1),False),
'second.actor':(actor,lambda:actor.distribution(2,x19),True),
'second.scorer':(scorer,lambda:torch.stack([scorer(g,x) for g,x in zip(geo,x19)]).amin(1),False)}
results={}
for name,(model,forward,isprob) in functions.items():
 model.requires_grad_(True);model.eval();initial={k:p.detach().clone() for k,p in model.named_parameters()};opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0)
 probs=lambda:forward() if isprob else forward().softmax(0)
 before=probs().detach().clone();rows=[]
 for i in range(3):
  opt.zero_grad(set_to_none=True);p=probs();cost=p.new_tensor([.03,-.02,.01,.04,-.01])[:len(p)]
  loss=(p*cost).sum();loss.backward()
  nonzero=sum(int(torch.count_nonzero(v.grad)) for v in model.parameters() if v.grad is not None)
  norm=sum(float(v.grad.double().square().sum()) for v in model.parameters() if v.grad is not None)**.5
  rows.append({'grad_present_elements':sum(v.numel() for v in model.parameters() if v.grad is not None),'grad_nonzero_elements':nonzero,'grad_pre_norm':norm,'none_names':[n for n,v in model.named_parameters() if v.grad is None]})
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 after=probs().detach()
 results[name]={'total':sum(v.numel() for v in model.parameters()),'registered':sum(v.numel() for v in model.parameters() if v.requires_grad),'optimizer':sum(v.numel() for g in opt.param_groups for v in g['params']),'steps':rows,'changed_elements':sum(int(torch.count_nonzero(v.detach()-initial[n])) for n,v in model.named_parameters()),'delta_l2':sum(float((v.detach()-initial[n]).double().square().sum()) for n,v in model.named_parameters())**.5,'fixture_tv':float((after-before).abs().sum()/2),'argmax_before':int(before.argmax()),'argmax_after':int(after.argmax()),'causal_real_inference_parameter_count':None}
(O/'gradient_probe.json').write_text(json.dumps({'scope':'synthetic inputs to original module forwards; no Codec/cloud forward; cost fixture is not measured RD; no claim of learning efficacy','seed':20261229,'results':results,'unprobed':['first.local_actor','observation','external Codec']},indent=2))
print(json.dumps({k:{f:v[f] for f in ('total','changed_elements','fixture_tv')} for k,v in results.items()}))
