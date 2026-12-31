"""Fixed-input Prune boundary / learned ranking diagnosis, no GPU or new Actual."""
import sys,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from scipy.stats import spearmanr
from models.route6.model import configuration,load_model,forward
from experiments.route12.bd_observer import PruneWhere
from experiments.route12.plan import compile_atomic
from utils.bdrate.io import read_vertices
O=Path(__file__).parent;run=Path('/data/maejima/log/independent_experiments/report42_compare_C_8_v2')
while not (run/'curve_000008.json').exists():
 process=O/'comparison_processes_v2.json'
 if process.exists() and any(r['returncode'] for r in json.loads(process.read_text())):raise RuntimeError('Comparison failed')
 time.sleep(5)
while True:
 state=torch.load(run/'latest.pth',map_location='cpu')
 if len(state['records'])==8:break
 time.sleep(1)
info=json.loads(Path('reports/report40_route12_observer/input_manifest.json').read_text());torch.set_num_threads(2)
m=load_model(info['checkpoint'],configuration(O/'boundary_probe_cache','cpu'),legacy=True).requires_grad_(False);m.args.route6_allow_adjust=True
w=PruneWhere(m);raw=w.order;captured=[]
def capture(operation,logits,features,*args,**kwargs):
 if operation=='Prune':captured.append(features.detach().clone())
 return raw(operation,logits,features,*args,**kwargs)
w.order=capture;w.attach(m);x=read_vertices(info['grid'])[0];rows=[];values=[];plans=[]
for label in ('initial','after8'):
 if label=='after8':w.load_state_dict(state['observer'])
 w.trace=[];w.stochastic=False
 with torch.no_grad():_,debug,_=forward(m,x,info['grid'],info['context'],1.75,False)
 w.score(debug);z,order,ref=w.trace[0];z=z.detach().numpy();values.append(z);n=w.last_attempted
 plan=compile_atomic(x,debug['single_plan_shadow_teacher']['candidates'],('Prune',));plans.append(plan.remove)
 ordered=np.sort(z)[::-1]
 rows.append(dict(label=label,pool=len(z),prefix=n,prune=len(plan.remove),boundary_margin=float(ordered[n-1]-ordered[n]),
                  prune_hash=hashlib.sha256(plan.remove.tobytes()).hexdigest(),where_kl=float(w.kl.detach())))
a,b=values;mask=np.isfinite(a)&np.isfinite(b);delta=b[mask]-a[mask];features=captured[0].numpy()
result=dict(points=rows,feature_dimension=features.shape[1],feature_rank=int(np.linalg.matrix_rank(features-features.mean(0))),
            varying_feature_columns=np.where(features.std(0)>1e-8)[0].tolist(),logit_delta_min=float(delta.min()),logit_delta_max=float(delta.max()),
            logit_delta_std=float(delta.std()),spearman=float(spearmanr(a[mask],b[mask]).statistic if hasattr(spearmanr(a[mask],b[mask]),'statistic') else spearmanr(a[mask],b[mask])[0]),
            prune_symmetric_difference=len(set(map(tuple,plans[0]))^set(map(tuple,plans[1]))),scope='training loot q1.75 descriptor only; no new Actual')
(O/'boundary_probe.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
