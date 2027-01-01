"""Current-iterate line search for exact elite likelihood, never an old best.

Low-temperature PL likelihood can overshoot even with a correct gradient.
Auxiliary observer steps use a current-gradient sign preconditioner and reject
non-descent proposals. PG/AdamW, measured rewards and formal model selection
are unchanged. Every rejected trial and accepted step size is recorded.
"""
import time
import torch
from .elite import EliteReplay,norm
from . import exact_likelihood,observer_replay


class GuardedReplay(EliteReplay):
    def state(self):
        value=super().state();value['observer_aux_optimizer']='current-gradient sign SGD, 12-step backtracking on exact behavior likelihood'
        return value

    def step(self,kind,event,opts,groups):
        if kind!='observer':return super().step(kind,event,opts,groups)
        start=time.perf_counter();selected={k:ps for k,ps in groups.items()if k.startswith('observer.')}
        before={id(p):p.detach().clone()for ps in selected.values()for p in ps}
        for opt in opts.values():opt.zero_grad(set_to_none=True)
        value,probe=exact_likelihood.loss(self.observer,event['observer'],self.args.elite_aux_temperature)
        loss=self.args.elite_weight*value;objective=float(loss.detach())
        loss.backward();raw={k:norm(ps)for k,ps in selected.items()}
        nonzero={k:sum(int(torch.count_nonzero(p.grad))for p in ps if p.grad is not None)for k,ps in selected.items()}
        for ps in selected.values():torch.nn.utils.clip_grad_norm_(ps,self.args.clip,error_if_nonfinite=True)
        post={k:norm(ps)for k,ps in selected.items()}
        lr={id(p):g['lr']*self.args.elite_observer_lr_scale for g in opts['observer'].param_groups for p in g['params']}
        direction={id(p):p.grad.detach()/(p.grad.detach().abs()+1e-12)for ps in selected.values()for p in ps if p.grad is not None}
        del loss,value
        trials=[];accepted=None;after=probe
        def restore():
            with torch.no_grad():
                for ps in selected.values():
                    for p in ps:p.copy_(before[id(p)])
        for attempt in range(12):
            scale=.5**attempt
            with torch.no_grad():
                for ps in selected.values():
                    for p in ps:
                        p.copy_(before[id(p)])
                        if id(p)in direction:p.add_(direction[id(p)],alpha=-scale*lr[id(p)])
            try:
                candidate,details=exact_likelihood.loss(self.observer,event['observer'],self.args.elite_aux_temperature)
                score=float(candidate.detach());del candidate
                ok=(score<probe['imitation_nll']-1e-8 and
                    details['imitation_log_probability']>probe['imitation_log_probability']+1e-8)
                trials.append(dict(scale=scale,nll=score,accepted=ok))
                if ok:accepted=scale;after=details;break
            except observer_replay.ReplayMismatch as error:trials.append(dict(scale=scale,accepted=False,reason=str(error)))
        if accepted is None:restore()
        changes={k:sum(int(torch.count_nonzero(p.detach()-before[id(p)]))for p in ps)for k,ps in selected.items()}
        relative={k:(sum(float((p.detach()-before[id(p)]).double().square().sum())for p in ps)/
                    max(sum(float(before[id(p)].double().square().sum())for p in ps),1e-30))**.5 for k,ps in selected.items()}
        return dict(kind=kind,q=event['q'],source_curve=event['curve'],updated=accepted is not None and any(changes.values()),
            before=probe,after=after,optimizer_loss=objective,after_loss=after['imitation_nll'],
            raw_gradient=raw,post_clip_gradient=post,nonzero_gradient=nonzero,updates=changes,relative_updates=relative,
            accepted_scale=accepted,trials=trials,learning_rates=sorted(set(lr.values())),
            optimizer='current-gradient sign SGD; backtracking against THIS pre-step iterate only',
            seconds=time.perf_counter()-start,new_actual=0)


def setup(root,source_root,model,observer,args,state=None):
    from . import elite
    if args.mode in ('evaluate','infer'):state=None
    elite.CURRENT=GuardedReplay(root,source_root,model,observer,args,state)
    return elite.CURRENT
