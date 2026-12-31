"""Counterfactual whole-curve BD teachers and a small ranking auxiliary."""
import torch
from .bd_objective import measured,WIDTHS

def scorer_losses(scorer,base,selected,points):
    zero=next(scorer.parameters()).sum()*0.;huber=[];ranking=[];audit=[]
    for i,(anchor,options) in enumerate(points):
        keep=list(selected);keep[i]=dict(anchor,voxel_size=WIDTHS[i])
        try:k=measured(base,keep)
        except ValueError as e:
            audit.append(dict(q=WIDTHS[i],invalid_keep=str(e)));continue
        predictions=[zero.new_zeros(2)];targets=[zero.new_zeros(2)];entries=[]
        for option,row in options:
            trial=list(selected);trial[i]=dict(row,voxel_size=WIDTHS[i])
            try:v=measured(base,trial)
            except ValueError as e:
                entries.append(dict(id=option['id'],invalid=str(e)));continue
            pred=scorer(option['features'],option['x']);target=pred.new_tensor([k['d1']-v['d1'],k['d2']-v['d2']])
            huber.append(torch.nn.functional.smooth_l1_loss(pred,target));predictions.append(pred);targets.append(target)
            entries.append(dict(id=option['id'],d1=v['d1'],d2=v['d2'],j_bd=v['j_bd'],true_gains=target.tolist(),predicted_gains=pred.detach().tolist(),both_improve=bool((target>0).all())))
        scores=torch.stack(predictions).min(1).values;truth=torch.stack(targets).min(1).values
        for a in range(len(scores)):
            for b in range(len(scores)):
                if float(truth[a]-truth[b])>1e-8:
                    ranking.append((truth[a]-truth[b]).clamp(max=1.)*torch.nn.functional.softplus(scores[b]-scores[a]))
        audit.append(dict(q=WIDTHS[i],keep_bd={s:k[s] for s in ('d1','d2','j_bd')},candidates=entries))
    return (torch.stack(huber).mean() if huber else zero,
            torch.stack(ranking).mean() if ranking else zero,audit)
