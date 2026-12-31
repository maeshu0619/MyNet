import sys,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from models.route6.model import configuration,load_model,forward
from experiments.route12.bd_observer import PruneWhere
from experiments.route12.plan import compile_atomic
from utils.bdrate.io import read_vertices
O=Path(__file__).parent;info=json.loads(Path('reports/report40_route12_observer/input_manifest.json').read_text());torch.set_num_threads(2)
m=load_model(info['checkpoint'],configuration(O/'policy_probe_cache','cpu'),legacy=True).requires_grad_(False);m.args.route6_allow_adjust=True;m.args._global_train_step=0
w=PruneWhere(m);w.attach(m);x=read_vertices(info['grid'])[0];rows=[]
for label in ('initial','after_v6'):
 if label!='initial':w.load_state_dict(torch.load('/data/maejima/log/independent_experiments/report41_cpu_curve_v6/latest.pth',map_location='cpu')['observer'])
 w.trace=[];w.stochastic=False;torch.manual_seed(42);np.random.seed(42)
 with torch.no_grad():y,d,_=forward(m,x,info['grid'],info['context'],1.75,False)
 w.score(d);z,order,ref=w.trace[0];mask=torch.isfinite(z);p=z[mask].softmax(0);p0=ref[mask].softmax(0);top=z[mask].topk(2).values;plan=compile_atomic(x,d['single_plan_shadow_teacher']['candidates'],('Prune',))
 sorted_scores=z[mask].detach().sort(descending=True).values;n=w.last_attempted
 rows.append(dict(prefix_length=n,prefix_boundary_margin=float(sorted_scores[n-1]-sorted_scores[n]) if 0<n<len(sorted_scores) else None,label=label,tv=float((p-p0).abs().sum()/2),kl=float(w.kl),margin=float(top[0]-top[1]),pool=len(z),removed=len(plan.remove),prune_sha=hashlib.sha256(plan.remove.tobytes()+plan.add.tobytes()).hexdigest()))
result=dict(points=rows,prune_same=rows[0]['prune_sha']==rows[1]['prune_sha'],scope='R40 fixed loot q1.75 descriptor; observer-only diagnosis, no Actual; not formal all-curve equality')
(O/'observer_policy_probe.json').write_text(json.dumps(result,indent=2));print(result)
