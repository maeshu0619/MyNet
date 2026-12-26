"""Fixed-seed, zero-exploration comparison through the shared full algorithm."""
import copy
import numpy as np
import torch
from experiments.route9.run import atomic_json
from .shared_training import update
from experiments.route11.inherited_training import outcome


@torch.no_grad()
def compare(model,initial_weights,corpus,preview,names,widths,seeds,path,cfg):
    trained={k:v.clone() for k,v in model.state_dict().items()};details=[]
    old_actor=copy.deepcopy(model.second['actor']);new_actor=copy.deepcopy(old_actor)
    old_actor.load_state_dict({k[len('second.actor.'):]:v for k,v in initial_weights.items() if k.startswith('second.actor.')})
    config=dict(cfg,exploration=0.,measure_all=True)
    try:
        for label,weights in (('initial',initial_weights),('updated',trained)):
            model.load_state_dict(weights,strict=True)
            if 'observation' in model.first:corpus.refresh_observer()
            for name in names:
                for q in widths:
                    if q not in corpus.records[name]['entry']['voxels']:continue
                    for seed in seeds:
                        rng=torch.Generator().manual_seed(seed)
                        val=update(model,{},corpus,preview,name,q,seed,config,rng,{},0)
                        margins=[]
                        for draw in corpus.last_decisions:
                            for head,x,index in draw.trace:
                                p=old_actor.distribution(head,x);p1=new_actor.distribution(head,x)
                                values=p.sort(descending=True).values
                                margins.append(dict(head=head,choices=len(p),initial_log_margin=float((values[0].log()-values[1].log())) if len(p)>1 else None,
                                    greedy_changed=int(p.argmax())!=int(p1.argmax()),tv=float((p-p1).abs().sum()/2),
                                    kl=float((p*(p.clamp_min(1e-30).log()-p1.clamp_min(1e-30).log())).sum())))
                        val['actor_fixed_feature_diagnostics']=margins
                        anchor=outcome(corpus.last_state,corpus.last_state.anchor)
                        val.update(first_d1_cost=anchor['d1_cost'],first_d2_cost=anchor['d2_cost'])
                        details.append(dict(model=label,series=name,q=q,seed=seed,**val))
                        atomic_json(path.with_name('probe_points.json'),details)
        summary={}
        for label in ('initial','updated'):
            rows=[r for r in details if r['model']==label]
            candidates=[(r,c) for r in rows for c in r['candidate_details']]
            summary[label]=dict(count=len(rows),mean_rd=float(np.mean([r['measured_rd'] for r in rows])),
                mean_regret=float(np.mean([r['regret'] for r in rows if r['regret'] is not None])),
                candidates=len(candidates),both_improving_candidates=sum(max(c['actual'][k]-r['first_'+k] for k in ('d1_cost','d2_cost'))<0 for r,c in candidates),
                keep=sum(r['keep'] for r in rows))
        atomic_json(path,dict(summary=summary,points=details,diagnostic='fixed inference, two proposals; not BD-rate'))
    finally:
        model.load_state_dict(trained,strict=True)
        if 'observation' in model.first:corpus.refresh_observer()
