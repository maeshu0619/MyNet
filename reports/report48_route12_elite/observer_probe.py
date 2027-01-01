"""Untrained real-cloud likelihood/replay diagnostic; no measured performance claim."""
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from reports.report47_route12_scratch.initialization import fresh_observer
from reports.report47_route12_scratch.broad_amount import FreshAmountObserver
from models.route6.model import forward
from utils.bdrate.io import read_vertices
from reports.report48_route12_elite.observer_replay import capture,loss


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    original=Path('/data/maejima/log/20270101/MyNet_train/165701')
    entry=json.loads((original/'split.json').read_text())['train']['loot']['entry'];q=4.
    source=original/'live_inputs'/entry['source_sha256']/str(q)/'grid.ply'
    context=json.loads((original/'cpu_observer_context/loot/original_contexts.json').read_text())[str(q)]
    network=fresh_observer(SimpleNamespace(root=out,observer=None),247);owner=FreshAmountObserver(network);owner.set_stage(3)
    grid=read_vertices(source)[0];args=(network,grid,source,context,q,False)
    owner.stochastic=False;network._full_need_grad=False
    with torch.random.fork_rng(devices=[]),owner.active(),torch.no_grad():
        torch.manual_seed(42);np.random.seed(42);initial=forward(*args);owner.score(initial[1])
    owner.capture=False;owner.stochastic=True;owner.temperature=1.;owner.sigma=.04;owner.rng.manual_seed(438)
    network._full_need_grad=True
    tick=time.perf_counter()
    with torch.random.fork_rng(devices=[]),owner.active(),torch.enable_grad():
        torch.manual_seed(42);np.random.seed(42);nr=np.random.get_state();tr=torch.get_rng_state()
        result=forward(*args);owner.score(result[1]);record=capture(owner,args,result,nr,tr)
    torch.save(record,str(out/'self_trajectory.pth'))
    before,probe=loss(owner,record);before.backward()
    gradients={k:dict(nonzero=sum(int(torch.count_nonzero(p.grad))for p in ps if p.grad is not None),
        norm=sum(float(p.grad.double().square().sum())for p in ps if p.grad is not None)**.5)for k,ps in owner.groups().items()}
    opt=torch.optim.AdamW([p for p in network.parameters()if p.requires_grad],lr=1e-5,weight_decay=0.)
    weights={k:p.detach().clone()for k,p in network.named_parameters()if p.requires_grad}
    for ps in owner.groups().values():torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
    opt.step();after,post=loss(owner,record)
    updates=sum(int(torch.count_nonzero(p.detach()-weights[k]))for k,p in network.named_parameters()if k in weights)
    data=dict(before_loss=float(before.detach()),after_loss=float(after.detach()),before=probe,after=post,
        gradients=gradients,updated_elements=updates,seconds=time.perf_counter()-tick,new_actual=0,
        scope='Real training cloud, fresh constructor, forced action likelihood only. No BD teacher or performance assertion.')
    (out/'result.json').write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))


if __name__=='__main__':main()
