"""Reconstruct actual loss subcomponents from saved float32 predictions/BD labels.

This is an audit of measured candidate teachers, not a new loss or imputed BD.
"""
import argparse,json,csv
from pathlib import Path
import torch
from torch.nn import functional as F

def components(record,gain_weighted=False):
    huber=[];sign=[];rank=[]
    for q in record['bd_teachers']:
        if 'invalid_keep' in q:continue
        predictions=[torch.zeros(2)];targets=[torch.zeros(2)]
        for c in q.get('candidates',[]):
            if 'true_gains' not in c:continue
            pred=torch.tensor(c['predicted_gains']);target=torch.tensor(c['true_gains'])
            huber.append(F.smooth_l1_loss(pred,target));active=target.abs()>1e-8
            if bool(active.any()):
                weights=(target[active].abs()/.1).clamp(max=10.) if gain_weighted else torch.ones_like(target[active])
                sign.append(.1*(weights*F.softplus(-target[active].sign()*pred[active]/.1)).mean())
            predictions.append(pred);targets.append(target)
        scores=torch.stack(predictions).min(1).values;truth=torch.stack(targets).min(1).values
        for i in range(len(scores)):
            for j in range(len(scores)):
                if float(truth[i]-truth[j])>1e-8:
                    weight=(truth[i]-truth[j]).clamp(max=1.) if gain_weighted else .1
                    rank.append(weight*F.softplus((scores[j]-scores[i])/.1))
    mean=lambda x:float(torch.stack(x).mean()) if x else 0.
    return mean(huber),mean(sign),mean(rank)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    records=json.loads((a.run_root/'history.json').read_text());rows=[]
    gain_weighted=json.loads((a.run_root/'config.json').read_text()).get('scorer_supervision')=='bd-gain-weighted'
    for r in records:
        h,s,k=components(r,gain_weighted);stored=r['scorer_loss'];delta=abs(stored-(h+.25*s))
        if delta>1e-6 or abs(k-r['ranking_loss'])>1e-6:raise ValueError('Saved subcomponents do not reproduce scorer loss')
        rows.append(dict(curve=r['curve'],training_step=r['training_step'],pg=r['pg_loss'],kl=r['aux_loss'],
                         huber=h,sign=s,rank=k,weighted_sign=.15*.25*s,
                         reconstructed_scorer=h+.25*s,reconstruction_error=delta))
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'Loss_components_detailed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(10,4))
    for key in ['kl','huber','sign','rank']:ax.plot([r['training_step'] for r in rows],[r[key] for r in rows],'.-',label=key)
    ax.set_xlabel('Cumulative Training Step');ax.set_ylabel('Actual raw auxiliary components');ax.legend();fig.tight_layout()
    fig.savefig(a.output/'Loss_components_detailed.png');plt.close(fig)
    print('Exact saved subcomponent reconstructions',len(rows))

if __name__=='__main__':main()
