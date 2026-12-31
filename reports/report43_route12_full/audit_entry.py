"""Independent, read-only instrumentation of current-parameter reads during a point.

No Tensor/weight is replaced. Module.__getattr__ only records returned Parameter
identities; a read is not proof of causal influence. This covers manual Parameter
reads missed by module Forward hooks. Physical/gradient equality is checked against
an uninstrumented run. Optimizer/RNG are managed by the unchanged full runner.
"""
import sys,json,hashlib
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from experiments.route12 import full_run as run
inventory={};names={};last={}
original_groups=run.parameter_groups;original_point=run._update

def groups(model,observer):
 value=original_groups(model,observer)
 for group,ps in value.items():
  for p in ps:inventory[id(p)]=(group,p.numel())
 for n,p in model.named_parameters():names[id(p)]=n
 if observer is not None:
  for n,p in observer.network.named_parameters():
   names[id(p)]='observer.'+n
   inventory.setdefault(id(p),('observer.fixed_other',p.numel()))
 import time
 data=dict(time=time.time(),observer_stage=observer.stage if observer else None,groups={k:dict(total=sum(p.numel() for p in ps),requires_grad=sum(p.numel() for p in ps if p.requires_grad)) for k,ps in value.items()})
 with (root/'group_inventory.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')
 return value

def point(*args,**kwargs):
 accessed=set();get=torch.nn.Module.__getattr__
 def read(module,name):
  value=get(module,name)
  if isinstance(value,torch.nn.Parameter) and id(value) in inventory:accessed.add(id(value))
  return value
 with patch.object(torch.nn.Module,'__getattr__',read):result=original_point(*args,**kwargs)
 result['forward_parameter_reads']={names[i]:dict(group=inventory[i][0],elements=inventory[i][1]) for i in accessed}
 return result

if __name__=='__main__':
 argv=sys.argv[1:];root=Path(argv[argv.index('--run-root')+1]);root.mkdir(parents=True,exist_ok=True)
 (root/'read_instrumentation.json').write_text(json.dumps(dict(script=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),meaning='Parameter attribute reads during point collector; not a causal guarantee'),indent=2))
 run.parameter_groups=groups;run._update=point;run.main(argv)
