"""Keep extended trials separate from the equal eight-curve frequency comparison."""
import json,csv,torch
from pathlib import Path
from analyze import summarize
OUT=Path(__file__).resolve().parent;BASE=Path('/data/maejima/log/independent_experiments')
def equal(a,b,k):return a[k].keys()==b[k].keys() and all(torch.equal(v,b[k][name]) for name,v in a[k].items())
def main():
    values={};checks={};pairs=[]
    for kind in ['joint','none']:
        root=BASE/f'report44_e26_{kind}_cpu';values[kind]=summarize(root)
        n=values[kind]['curves'];checkpoint=root/f'curve_{n:06d}.pth'
        initial=torch.load(root/'initial.pth',map_location='cpu');latest=torch.load(checkpoint,map_location='cpu')
        c=dict(scope=all(r['trainable']==(508102 if kind=='joint' else 0) for r in latest['records']),
            steps=[r['training_step'] for r in latest['records']]==list(range(9,n*9+1,9)),
            optimizer_updates=latest['optimizer_updates']==(n if kind=='joint' else 0))
        if kind=='none':c.update(model_unchanged=equal(initial,latest,'model'),observer_unchanged=equal(initial,latest,'observer'),optimizer_empty=all(not o['state'] for o in latest['optimizer'].values()))
        checks[kind]=c
    for a,b in zip(values['joint']['curve_metrics'],values['none']['curve_metrics']):
        assert (a['curve'],a['series'],a['epsilon'],a['temperature'])==(b['curve'],b['series'],b['epsilon'],b['temperature'])
        pairs.append(dict(curve=a['curve'],training_step=a['training_step'],frame=a['series'],epsilon=a['epsilon'],delta_j=a['j_bd']-b['j_bd'],delta_d1=a['d1']-b['d1'],delta_d2=a['d2']-b['d2']))
    rows=[dict(kind=k,**r) for k,v in values.items() for r in v['curve_metrics']]
    with (OUT/'extended_curves.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(values=values,checks=checks,paired=pairs,all_pass=all(all(c.values()) for c in checks.values()))
    (OUT/'extension26_comparison.json').write_text(json.dumps(result,indent=2));assert result['all_pass'];print({k:v['curves'] for k,v in values.items()})
if __name__=='__main__':main()
