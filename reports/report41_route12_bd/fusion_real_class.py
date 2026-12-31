import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from models.route6.model import configuration,load_model
from experiments.route12.bd_prefix import FusionPrefix
O=Path(__file__).parent;info=json.loads(Path('reports/report40_route12_observer/input_manifest.json').read_text());torch.set_num_threads(2);torch.manual_seed(247)
m=load_model(info['checkpoint'],configuration(O/'fusion_cache','cpu'),legacy=True).requires_grad_(False);e=m.encoder.eval();e.fuse_mlp.requires_grad_(True)
x=torch.randn(1,3,64);f=torch.randn(1,e.stem[0].in_channels,64);cache=FusionPrefix(e)
y=e(x,feat=f)[1];z=cache(x,f);assert torch.equal(y,z)
opt=torch.optim.AdamW(e.fuse_mlp.parameters(),lr=1e-7,weight_decay=0);before={n:p.clone().detach() for n,p in e.fuse_mlp.named_parameters()};z.sum().backward();opt.step()
result=dict(exact_equal=True,gradient_test='unit output sensitivity, not BD/Actual training',suffix_parameters=sum(p.numel() for p in e.fuse_mlp.parameters()),changed=sum(int(torch.count_nonzero(p.detach()-before[n])) for n,p in e.fuse_mlp.named_parameters()),cache_entries=len(cache.cache))
(O/'fusion_real_class.json').write_text(json.dumps(result,indent=2));print(result)
