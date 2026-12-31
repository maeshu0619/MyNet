import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from models.route6.model import configuration,load_model,forward
from utils.bdrate.io import read_vertices
root=Path('/data/maejima/log/independent_experiments/report37_joint_cpu4');source_hash='af0df96b52e6d082280c981a06ac69de70265f34cd71590cb1d40796bb2a89bd';q=1.75
out=Path('reports/report38_route12');args=configuration(out/'observer_forward','cpu');args.route6_allow_adjust=True;args._global_train_step=0
m=load_model(root/'protected/observations_42.pth',args,legacy=True).requires_grad_(False);seen=set();hooks=[]
for sub in m.modules():
 if list(sub.parameters(recurse=False)):
  hooks.append(sub.register_forward_hook(lambda mod,inp,result:seen.update(id(p) for p in mod.parameters(recurse=False))))
grid=root/'live_inputs'/source_hash/str(q)/'grid.ply';context=next((root/'observation_context'/source_hash/str(q)).glob('*.npz'))
x=read_vertices(grid)[0];torch.set_num_threads(2);t=time.perf_counter()
with torch.no_grad():y,debug,_=forward(m,x,grid,context,q,False)
for h in hooks:h.remove()
result=dict(total=sum(p.numel() for p in m.parameters()),forward_parameter_elements=sum(p.numel() for p in m.parameters() if id(p) in seen),trainable=0,optimizer_elements=0,grad_nonzero=0,changed=0,seconds=time.perf_counter()-t,input=str(grid),context=str(context),note='actual frozen observer full forward; computed parameter use is not causal use by final Prune Plan')
(out/'observer_forward_audit.json').write_text(json.dumps(result,indent=2));print(result)
