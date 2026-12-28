"""No-exploration Actual monitor, independent of the optimization loss."""
import csv,time
from pathlib import Path
import numpy as np
import torch
from experiments.route10.monitor import save_csv
from experiments.route9.run import atomic_json
from .shared_training import update
from .validation_guard import preserve

@preserve
@torch.no_grad()
def measure(model,corpus,preview,cfg,names):
    rows=[];start=time.perf_counter();budget=corpus.budget.used
    config=dict(cfg,exploration=0.,measure_all=True,lock_first_exploration=True)
    for name in sorted(names):
        for seed in (cfg['seed'],cfg['seed']+1):
            rng=torch.Generator().manual_seed(seed)
            v=update(model,{},corpus,preview,name,cfg.get('probe_width',3.),seed,config,rng,{},0)
            rows.append(dict(series=name,seed=seed,measured_rd=v['measured_rd'],d1_cost=v['d1_cost'],d2_cost=v['d2_cost'],
                regret=v['regret'],keep=v['keep'],bits=v['bits'],d1=v['d1_psnr'],d2=v['d2_psnr'],
                chosen=v['chosen'],candidate_mean=float(np.mean([x['actual']['measured_rd'] for x in v['candidate_details']])) if v['candidate_details'] else None))
    def avg(key):
        values=[r[key] for r in rows if r[key] is not None]
        return float(np.mean(values)) if values else None
    return dict(count=len(rows),measured_rd=avg('measured_rd'),d1_cost=avg('d1_cost'),d2_cost=avg('d2_cost'),
        regret=avg('regret'),keep_rate=avg('keep'),candidate_mean=avg('candidate_mean'),
        seconds=time.perf_counter()-start,new_actual=corpus.budget.used-budget,points=rows)

def record(root,model,corpus,preview,cfg,names,step):
    root=Path(root);path=root/'policy_probe.csv'
    history=[]
    if path.exists():
        with path.open() as handle:history=list(csv.DictReader(handle))
    if any(int(v['step'])==step for v in history):
        import json
        return json.loads((root/'policy_probe'/f'{step:08d}.json').read_text())
    # Fixed train-state monitoring is never used as a teacher or called BD-rate.
    result=measure(model,corpus,preview,cfg,names)
    out=root/'policy_probe'/f'{step:08d}.json';out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(out,result)
    row=dict(step=step,**{k:v for k,v in result.items() if k!='points'})
    history.append(row);history.sort(key=lambda v:int(v['step']));save_csv(path,history)
    print(f"FIXED_ACTUAL_PROBE step={step} RD={result['measured_rd']:+.7f} regret={result['regret']} Actual={result['new_actual']}",flush=True)
    return result
