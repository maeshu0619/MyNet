"""Check completed comparison invariants; no optimizer or inference calls."""
import json,hashlib
from pathlib import Path
import torch
BASE=Path('/data/maejima/log/independent_experiments');OUT=Path(__file__).resolve().parent
def equal_state(a,b,key):return a[key].keys()==b[key].keys() and all(torch.equal(v,b[key][k]) for k,v in a[key].items())
def main():
    checks={};source=None
    for e in [26,45,60]:
        for kind in ['joint','none']:
            root=BASE/f'report44_e{e}_{kind}_cpu';initial=torch.load(root/'initial.pth',map_location='cpu');latest=torch.load(root/'curve_000008.pth',map_location='cpu')
            manifest=json.loads((root/'sources.json').read_text())
            if source is None:source=manifest
            c=dict(source_equal=manifest==source,eight_complete=len(latest['records'])==8,
                scope_consistent=all(r['trainable']==(508102 if kind=='joint' else 0) for r in latest['records']),
                curve_steps=[r['training_step'] for r in latest['records']]==list(range(9,73,9)))
            if kind=='none':
                c.update(model_unchanged=equal_state(initial,latest,'model'),observer_unchanged=equal_state(initial,latest,'observer'),
                    optimizer_empty=all(not x['state'] for x in latest['optimizer'].values()),zero_updates=latest['optimizer_updates']==0)
            else:c['eight_joint_updates']=latest['optimizer_updates']==8
            checks[f'{e}_{kind}']=c
        a=BASE/f'report44_e{e}_joint_cpu';b=BASE/f'report44_e{e}_none_cpu'
        paired=[]
        for i in range(1,9):
            x=json.loads((a/f'curve_{i:06d}.json').read_text());y=json.loads((b/f'curve_{i:06d}.json').read_text())
            paired.append(all(p[k]==q[k] for p,q in zip(x['points'],y['points']) for k in ['q','epsilon','temperature','observer_sampled','first_exploration_branch','proposal_exploration_branch']))
        checks[f'{e}_paired_upstream_coins']=dict(all_equal=all(paired))
    result=dict(checks=checks,all_pass=all(all(v.values()) for v in checks.values()),scope='Does not assert downstream RNG consumption stays identical after learned actions change')
    (OUT/'eight_invariants.json').write_text(json.dumps(result,indent=2));print(result['all_pass']);assert result['all_pass']
if __name__=='__main__':main()
