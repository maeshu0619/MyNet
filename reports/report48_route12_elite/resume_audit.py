"""Audit actual restored states, including elite bank, without training."""
import argparse,dataclasses,hashlib,inspect,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from reports.report47_route12_scratch.resume_audit import equal as same_cpu_state

def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu(v)for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(cpu(v)for v in value)
    return value

def equal(a,b):
    return same_cpu_state(cpu(a),cpu(b))

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--entry',choices=['final','batched'],default='final');a=p.parse_args()
    if a.output.exists():p.error('Output must be new')
    root=a.run_root.resolve();saved=torch.load(str(root/'latest.pth'),map_location='cpu')
    names=['initial.pth','latest.pth','best.pth','history.json','validation_history.json']
    hashes={n:hashlib.sha256((root/n).read_bytes()).hexdigest()for n in names}
    used=lambda:json.loads((root/'actual_budget.json').read_text())['used']
    before=used();receipt={}
    from experiments.route12 import full_run
    original=full_run.atomic_json
    def atomic(path,value):
        if Path(path).name=='initial_evaluation.json'and Path(path).exists():
            if not equal(json.loads(Path(path).read_text()),value):raise ValueError('Initial evaluation changed')
            return None
        result=original(path,value)
        if Path(path).name=='loaded_checkpoint.json':
            frame=inspect.currentframe().f_back
            while frame is not None and not {'model','observer','opts','rng','records'}<=set(frame.f_locals):frame=frame.f_back
            if frame is None:raise RuntimeError('Restore location absent')
            s=frame.f_locals
            current=dict(model=s['model'].state_dict(),observer=s['observer'].state_dict(),
                optimizer={k:v.state_dict()for k,v in s['opts'].items()},stage=dataclasses.asdict(s['gate']),
                records=s['records'],validations=s['validations'],baselines=s['baselines'],optimizer_updates=s['update_count'],
                observer_reference=s['observer'].refs,rng=s['rng'].get_state(),
                torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                observer_rng=s['observer'].rng.get_state(),cuda_rng=torch.cuda.get_rng_state_all())
            receipt.update({k:equal(v,saved[k])for k,v in current.items()})
            if not all(receipt.values()):raise RuntimeError('Mismatch '+str(receipt))
        return result
    full_run.atomic_json=atomic
    # Replay is constructed immediately AFTER loaded_checkpoint.json. Inspect
    # its real constructor result separately; do not move runner restoration.
    from reports.report48_route12_elite import final_replay,batch_replay
    module=batch_replay if a.entry=='batched'else final_replay
    original_setup=module.setup
    def setup(*args,**kwargs):
        bank=original_setup(*args,**kwargs)
        receipt['elite_replay']=equal(bank.state(),saved['elite_replay'])
        if not receipt['elite_replay']:raise RuntimeError('Replay restore mismatch')
        return bank
    module.setup=setup
    import importlib
    train=importlib.import_module('reports.report48_route12_elite.train_'+a.entry).main
    train(['--run-root',str(root),'--resume','--mode','initialize','--curves',str(len(saved['records']))])
    unchanged=all(hashlib.sha256((root/n).read_bytes()).hexdigest()==h for n,h in hashes.items())
    if not unchanged:raise RuntimeError('Protected training asset changed')
    a.output.write_text(json.dumps(dict(restored=receipt,all_equal=bool(receipt)and all(receipt.values()),
        protected_assets_unchanged=unchanged,new_actual=used()-before,additional_updates=0,
        uninterrupted_trajectory_equivalence='Separate paired experiment required'),indent=2))

if __name__=='__main__':main()
