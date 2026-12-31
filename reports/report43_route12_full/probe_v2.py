import sys,json,time,hashlib,resource
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from models.route6.model import configuration,load_model,forward
from experiments.route12.full_observer import FullObserver
from experiments.route12.plan import compile_atomic
from utils.bdrate.io import read_vertices
O=Path(__file__).parent;info=json.load(open('reports/report40_route12_observer/input_manifest.json'))
torch.set_num_threads(2)
m=load_model(info['checkpoint'],configuration(O/'probe_cache','cpu'),legacy=True).requires_grad_(False);m.args.route6_allow_adjust=True
x=read_vertices(info['grid'])[0]
np.random.seed(42);torch.manual_seed(42)
with torch.no_grad():base,debug,_=forward(m,x,info['grid'],info['context'],1.75,False)
observer=FullObserver(m);observer.set_stage(3)
np.random.seed(42);torch.manual_seed(42)
tick=time.perf_counter()
with observer.active(),torch.enable_grad():out,d,_=forward(m,x,info['grid'],info['context'],1.75,False);lp=observer.score(d)
zero_equal=bool(np.array_equal(base,out))
print('zero',zero_equal,'LP',float(lp),'full_graph',lp.requires_grad,'seconds',time.perf_counter()-tick,flush=True)
observer.capture=False;observer.stochastic=True;observer.rng.manual_seed(247)
np.random.seed(42);torch.manual_seed(42);tick=time.perf_counter()
with observer.active(),torch.enable_grad():out,d,_=forward(m,x,info['grid'],info['context'],1.75,False);lp=observer.score(d)
print('sample',float(lp),'graph',lp.requires_grad,observer.last_trace,flush=True)
lp.backward();missing=[n for n,p in m.named_parameters() if p.requires_grad and p.grad is None];print('missing',missing,flush=True);groups=observer.groups();audit={k:dict(total=sum(p.numel() for p in ps),trainable=sum(p.numel() for p in ps if p.requires_grad),present=sum(p.numel() for p in ps if p.grad is not None),nonzero=sum(int(torch.count_nonzero(p.grad)) for p in ps if p.grad is not None),finite=all(torch.isfinite(p.grad).all().item() for p in ps if p.grad is not None)) for k,ps in groups.items()}
result=dict(zero_equal=zero_equal,sampled_count=len(out),feature_gate_warmup=m._point_transformer_fusion_gate(torch.ones(1))[1],gradient=audit,seconds=time.perf_counter()-tick,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
(O/'probe_v2.json').write_text(json.dumps(result,indent=2));print(audit,flush=True)
