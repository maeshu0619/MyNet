"""On-policy quantization-conditional credit; all teachers are physical nine-point BD."""
import torch
from .bd_objective import measured,WIDTHS

def replacement_credit(base,selected,reference,anchors,previous):
    """Assumes independent per-q random streams and no policy update inside the curve.
    Fixed reference q is independent of all q actions. Anchor q depends on first
    actions: it is a baseline ONLY for the additional actor, not for observation/basic.
    Invalid counterfactuals fall back to a PREVIOUS action-independent scalar.
    """
    actual=measured(base,selected)['j_bd'];first=[];second=[];audit=[]
    for i,q in enumerate(WIDTHS):
        row={};values=[]
        for label,replacement in [('fixed',reference[i]),('anchor',anchors[i])]:
            trial=list(selected);trial[i]=dict(replacement,voxel_size=q)
            try:counter=measured(base,trial)['j_bd'];reason=None
            except ValueError as error:counter=previous;reason=str(error)
            values.append(actual-counter);row[label]=dict(counterfactual_bd=counter if reason is None else None,fallback_previous=reason is not None,reason=reason)
        first.append(values[0]);second.append(values[1]);audit.append(dict(q=q,**row))
    return first,second,audit


def policy_loss(first_logps,second_logps,first_advantages,second_advantages):
    # Do not divide the sum by 9: this estimates the gradient of the whole curve.
    return torch.stack([a*x+b*y for a,b,x,y in zip(first_advantages,second_advantages,first_logps,second_logps)]).sum()


def conditional_actor_credit(base,selected,teachers,details,sampled):
    """Integrate the ACTUAL epsilon-greedy selection coin, not the proposals.

    Other eight points remain sampled. Each conditional curve uses physical RD
    rows. This Rao--Blackwell score estimator avoids zero proposal credit merely
    because Keep happened to be selected. No synthetic averaged RD point is used.
    """
    values=[];audit=[]
    for i,((anchor,options),detail) in enumerate(zip(teachers,details)):
        epsilon=detail['epsilon'];n=len(options)+1;exploit=detail['selection']['exploit_index']
        probabilities=[epsilon/n+(1-epsilon if j==exploit else 0.) for j in range(n)]
        if abs(sum(probabilities)-1)>1e-12:raise ValueError('Invalid selection probabilities')
        costs=[];reason=None
        try:
            for row in [anchor]+[row for _,row in options]:
                trial=list(selected);trial[i]=dict(row,voxel_size=WIDTHS[i])
                costs.append(measured(base,trial)['j_bd'])
        except ValueError as error:reason=str(error)
        if reason is None:
            conditional=sum(p*c for p,c in zip(probabilities,costs))
            advantage=conditional-costs[0]
        else:conditional=None;advantage=sampled[i]
        values.append(advantage);audit.append(dict(q=WIDTHS[i],probabilities=probabilities,
            measured_counterfactual_costs=costs,conditional_expected_cost=conditional,
            advantage=advantage,fallback_sampled=reason is not None,reason=reason))
    return values,audit
