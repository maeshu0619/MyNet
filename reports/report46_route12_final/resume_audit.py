"""Read-only audit of states restored by the real CLI, without another update.

Run only after the experiment has stopped. The Run console is appended by its
normal resume entry; weights and training/validation histories are not rewritten.
This verifies restored state, not an unperformed uninterrupted training trajectory.
"""
import argparse,dataclasses,hashlib,inspect,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return isinstance(b,type(a)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Audit output must be NEW')
    root=a.run_root.resolve();saved=torch.load(root/'latest.pth',map_location='cpu')
    if (root/'initial_evaluation.json').exists():p.error('Do not overwrite an existing initialization report')
    protected={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['initial.pth','latest.pth','best.pth','history.json','validation_history.json']}
    budget_used=lambda:json.loads((root/'actual_budget.json').read_text())['used'] if (root/'actual_budget.json').exists() else 0
    budget_before=budget_used()
    from experiments.route12 import full_run
    original=full_run.atomic_json;receipt={}
    def atomic(path,value):
        result=original(path,value)
        if Path(path).name=='loaded_checkpoint.json':
            frame=inspect.currentframe().f_back
            while frame is not None and not {'model','observer','opts','rng','records','baselines'}<=set(frame.f_locals):frame=frame.f_back
            if frame is None:raise RuntimeError('Restoration audit location not found')
            s=frame.f_locals
            current=dict(model=s['model'].state_dict(),observer=s['observer'].state_dict(),
                optimizer={k:v.state_dict() for k,v in s['opts'].items()},stage=dataclasses.asdict(s['gate']),
                records=s['records'],validations=s['validations'],baselines=s['baselines'],
                optimizer_updates=s['update_count'],observer_reference=s['observer'].refs,
                rng=s['rng'].get_state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                observer_rng=s['observer'].rng.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)
            receipt.update({k:equal(v,saved[k]) for k,v in current.items()})
            if not all(receipt.values()):raise RuntimeError('Restoration state mismatch: '+str(receipt))
        return result
    full_run.atomic_json=atomic
    config=json.loads((root/'config.json').read_text())
    if config.get('scorer_supervision')=='bd-gain-weighted':
        from reports.report46_route12_final.cost_sensitive import main as entry
    elif 'scorer_steps' in config:
        from reports.report46_route12_final.calibrated import main as entry
    else:
        from reports.report46_route12_final.formal import main as entry
    entry(['--run-root',str(root),'--resume','--mode','initialize','--curves',str(len(saved['records']))])
    for name,h in protected.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Resume audit changed '+name)
    a.output.write_text(json.dumps(dict(restored=receipt,all_equal=bool(receipt) and all(receipt.values()),
        protected_training_assets_unchanged=True,additional_training_updates=0,
        new_actual=budget_used()-budget_before,
        trajectory_equivalence='not claimed'),indent=2))
    print('RESTORED_STATE',receipt)

if __name__=='__main__':main()
