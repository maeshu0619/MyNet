import sys,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from models.route6.model import configuration,load_model,forward
from experiments.route12.bd_observer import PruneWhere
from experiments.route12.bd_features import PruneFeatures
from experiments.route12.plan import compile_atomic
from utils.bdrate.io import read_vertices
O=Path(__file__).parent;info=json.loads(Path('reports/report40_route12_observer/input_manifest.json').read_text());torch.set_num_threads(2)
m=load_model(info['checkpoint'],configuration(O/'feature_probe_final_cache','cpu'),legacy=True).requires_grad_(False);m.args.route6_allow_adjust=True
x=read_vertices(info['grid'])[0]
with torch.no_grad():y,d,_=forward(m,x,info['grid'],info['context'],1.75,False)
w=PruneWhere(m);w.feature_path=PruneFeatures(m);w.feature_path.attach();w.attach(m);out=[]
for stage in (2,3,4):
 w.feature_path.set_stage(stage);w.stochastic=False;w.trace=[];tick=time.perf_counter()
 with torch.no_grad():z,e,_=forward(m,x,info['grid'],info['context'],1.75,False)
 w.score(e)
 p=compile_atomic(x,d['single_plan_shadow_teacher']['candidates'],('Prune',));r=compile_atomic(x,e['single_plan_shadow_teacher']['candidates'],('Prune',))
 zero=dict(stage=stage,full_equal=np.array_equal(y,z),prune_equal=np.array_equal(p.remove,r.remove),logits_exact=torch.equal(w.trace[0][0].detach(),w.trace[0][2]),feature_delta_nonzero=int(torch.count_nonzero(w.feature_path.candidate_delta)) if w.feature_path.candidate_delta is not None else None)
 w.stochastic=True;w.trace=[]
 with torch.no_grad():_,e,_=forward(m,x,info['grid'],info['context'],1.75,False)
 lp=w.score(e);lp.backward();zero['probability_gradient']={k:dict(parameters=sum(p.numel() for p in mod.parameters()),nonzero=sum(int(torch.count_nonzero(p.grad)) for p in mod.parameters() if p.grad is not None)) for k,mod in [('where_actor',w.actor),('where_proposal',w.proposal),('adapter',w.feature_path.adapter),('fusion',w.feature_path.fusion)]};zero['seconds']=time.perf_counter()-tick
 w.zero_grad(set_to_none=True);out.append(zero);print(json.dumps(zero),flush=True)
(O/'feature_probe_final.json').write_text(json.dumps(out,indent=2))
