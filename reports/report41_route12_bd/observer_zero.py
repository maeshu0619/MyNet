import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from models.route6.model import configuration,load_model,forward
from experiments.route12.bd_observer import PruneWhere
from experiments.route12.plan import compile_atomic
from utils.bdrate.io import read_vertices
O=Path(__file__).parent;info=json.loads(Path('reports/report40_route12_observer/input_manifest.json').read_text());torch.set_num_threads(2)
m=load_model(info['checkpoint'],configuration(O/'observer_cache','cpu'),legacy=True).requires_grad_(False);m.args.route6_allow_adjust=True
x=read_vertices(info['grid'])[0];q=1.75
with torch.no_grad():y,d,_=forward(m,x,info['grid'],info['context'],q,False)
w=PruneWhere(m);w.attach(m)
with torch.no_grad():z,e,_=forward(m,x,info['grid'],info['context'],q,False)
p=compile_atomic(x,d['single_plan_shadow_teacher']['candidates'],('Prune',));r=compile_atomic(x,e['single_plan_shadow_teacher']['candidates'],('Prune',))
result=dict(full_voxels_equal=np.array_equal(y,z),prune_equal=np.array_equal(p.remove,r.remove) and np.array_equal(p.add,r.add),training_parameters=sum(p.numel() for p in w.parameters() if p.requires_grad),codec_evaluation=False)
(O/'observer_zero.json').write_text(json.dumps(result,indent=2));print(result)
