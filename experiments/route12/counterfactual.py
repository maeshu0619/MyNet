"""Measured conditional RD risk on legal one-decision interventions.

The old grammar, features and inference are unchanged. Only training constructs
counterfactual continuations. The finite-subset conditional objective is not an
unbiased estimate of the full policy's global expected RD.
"""
import copy,time
import numpy as np
import torch
from torch.nn import functional as F
from experiments.route10.proposal import HEADS
from experiments.route11.inherited_training import outcome
from .shared_training import update as shared_update
from .half_schedule import schedule


class Intervention:
    def __init__(self,actor,trace,node,index):
        self.actor,self.original,self.node,self.index=actor,trace,node,index
        self.trace=[];self.reached=False

    def pick(self,head,features):
        h=HEADS.index(head);j=len(self.trace)
        if j<=self.node:
            oh,ox,oi=self.original[j]
            if oh!=h or not np.array_equal(np.asarray(ox),np.asarray(features)):
                raise RuntimeError('Counterfactual prefix changed before intervention')
            i=self.index if j==self.node else oi
        else:
            with torch.no_grad():i=int(self.actor.distribution(h,features).argmax())
        self.trace.append((h,[list(x) for x in features],i))
        if j==self.node:self.reached=True
        return i


def conditional_risk(actor,reference,head,features,indices,costs,temperature=1.,kl_weight=.02):
    """Differentiable conditional risk on actually measured branches only."""
    p=actor.distribution(head,features,0.,temperature)[indices].double()
    p=p/p.sum()
    with torch.no_grad():
        p0=reference.distribution(head,features,0.,temperature)[indices].double();p0=p0/p0.sum()
    c=p.new_tensor(costs)
    # Literal measured expected RD: no cosmetic shift in the logged objective.
    # Double precision normalization avoids cancellation of common cost terms.
    risk=100*(p*c).sum()
    kl=(p0*(p0.clamp_min(1e-12).log()-p.clamp_min(1e-12).log())).sum()
    return risk+kl_weight*kl,risk,kl,p


def teacher_trace(state,actor,draws,greedy=False):
    """No preview/Actual here; use only the current state's legal generator.

    This is a conditional measured-risk teacher, not a probability assigned to
    the separately sampled behavior action. It never selects the final output.
    """
    if not greedy:
        return draws[0].trace if draws else []
    from experiments.route10.proposal import Decision
    draw=Decision(actor,None,0.,1.,greedy=True)
    with torch.no_grad():value=state.actions().propose(draw,banned=[],allow_keep=False)
    return draw.trace if value is not None else []


def behavior_policy_loss(actor,draws,event):
    """Score-function term for the actually sampled latent proposal sequence.

    The stage coin and terminal selection coin do not depend on actor weights.
    Greedy branches carry no score-function gradient. Retain every sampled
    trajectory, including duplicate proposals, exactly as in the sampler.
    """
    zero=next(actor.parameters()).new_zeros(())
    if not event.get('proposal_exploration_branch'):return zero,None
    logs=[]
    for draw in draws:
        if len(draw.trace)!=len(draw.logp):
            raise RuntimeError('Behavior PG trace/log probability length mismatch')
        for (head,x,index),sampled in zip(draw.trace,draw.logp):
            p=actor.distribution(head,x,0.,event['temperature'])
            logp=p[index].clamp_min(1e-12).log()
            if not torch.allclose(logp.detach(),sampled.detach(),rtol=1e-5,atol=1e-6):
                raise RuntimeError('Behavior PG probability differs from actual sampler')
            logs.append(logp)
    if not logs:return zero,None
    lp=torch.stack(logs).sum()
    return event['advantage_second']*lp,float(lp.detach())


def update(model,opts,corpus,preview,name,q,seed,cfg,rng,bank,step):
    started=time.perf_counter();before_budget=corpus.budget.used
    native_started=corpus.worker.profile_seconds;requests_started=corpus.worker.profile_requests
    # First-stage PG is inherited unchanged, when explicitly enabled.
    first_opts={k:v for k,v in opts.items() if k=='first'}
    event=shared_update(model,first_opts,corpus,preview,name,q,seed,cfg,rng,bank,step)
    state=corpus.last_state;draws=corpus.last_decisions
    env=corpus.envs.get(corpus.records[name]);reuse_started=env.reused_calls
    trace=teacher_trace(state,model.second['actor'],draws,cfg.get('cf_greedy_teacher',False))
    event['cf_teacher_mode']='greedy' if cfg.get('cf_greedy_teacher') else 'behavior'
    event['cf_teacher_differs_from_behavior']=bool(draws and trace!=draws[0].trace)
    if not trace:
        event.update(cf_status='no-proposal',cf_candidates=0,cf_loss=None)
        return event
    actor,scorer=model.second['actor'],model.second['scorer']
    if not hasattr(model,'_cf_reference'):
        # Bypass nn.Module registration: immutable reference is a loss-only tool.
        object.__setattr__(model,'_cf_reference',copy.deepcopy(actor).requires_grad_(False))
        # Always use protected initialization on resume, never reset to latest.
        reference=model._cf_reference
        initial=getattr(corpus,'cf_initial_actor',None)
        if initial is not None:reference.load_state_dict(initial,strict=True)
    preferred=('source','destination','amount','placement','scale','family')
    available=[(j,t) for j,t in enumerate(trace) if len(t[1])>1]
    target=None
    for offset in range(len(preferred)):
        head=HEADS.index(preferred[(step+offset)%len(preferred)])
        target=next(((j,t) for j,t in available if t[0]==head),None)
        if target:break
    if target is None:
        event.update(cf_status='no-branch',cf_candidates=0,cf_loss=None)
        return event
    node,(head,features,original)=target
    with torch.no_grad():
        p=actor.distribution(head,features)
        order=list(map(int,p.argsort(descending=True)))
    indices=[original]
    for index in order:
        if index not in indices:indices.append(index)
        if len(indices)>=cfg.get('cf_branches',3):break
    # One branch explores outside the top-logit neighborhood, without GT labels.
    if len(p)>len(indices) and len(indices)>2:
        unseen=[i for i in range(len(p)) if i not in indices]
        if cfg.get('schedule_profile')=='half':
            _,eps,_,_=schedule(step,cfg)
            broad=min(1.,max(.1,eps/max(cfg['exploration'],1e-12)))
            if float(torch.rand((),generator=rng))>=broad:
                dims={'source':[2,5,6,7],'destination':[3,8,9,10],
                      'amount':[4],'scale':[0],'family':[1],'placement':[15]}[HEADS[head]]
                x=np.asarray(features);distance=np.square(x[unseen][:,dims]-x[original,dims]).sum(1)
                indices[-1]=unseen[int(distance.argmin())]
            else:indices[-1]=unseen[int(torch.randint(len(unseen),(),generator=rng))]
        else:indices[-1]=unseen[int(torch.randint(len(unseen),(),generator=rng))]
    measured=[];feature_seconds=0.;actual_seconds=0.
    for index in indices:
        decision=Intervention(actor,trace,node,index)
        with torch.no_grad():value=state.actions().propose(decision,banned=[],allow_keep=False)
        if value is None or not decision.reached:continue
        points,plan,x=value;identity=corpus.space_digest(state,points)
        tick=time.perf_counter();f=preview.features(state,points,identity);feature_seconds+=time.perf_counter()-tick
        tick=time.perf_counter();row,_,_=corpus.measure(state,points,f);actual_seconds+=time.perf_counter()-tick
        result=outcome(state,row)
        measured.append(dict(index=index,id=identity,plan=plan,x=x,features=f,actual=result,trace=decision.trace,
            physical={k:row.get(k) for k in ('bits','bpp','d1_psnr','d2_psnr','n0','n1','grid','native_contract','quality_contract')}))
    event.update(cf_status='measured',cf_head=HEADS[head],cf_node=node,cf_candidates=len(measured),
                 cf_costs=[v['actual']['measured_rd'] for v in measured],cf_ids=[v['id'] for v in measured],
                 cf_mean_rd=float(np.mean([v['actual']['measured_rd'] for v in measured])) if measured else None,
                 cf_best_rd=min((v['actual']['measured_rd'] for v in measured),default=None),
                 cf_details=measured,cf_features_seconds=feature_seconds,cf_actual_seconds=actual_seconds)
    active='second' in opts and len(measured)>1
    if active:
        opt=opts['second'];opt.zero_grad(set_to_none=True)
        if cfg.get('schedule_profile')=='half':
            _,_,_,scale=schedule(step,cfg)
            for group in opt.param_groups:group['lr']=cfg['second_lr']*scale*group.get('lr_scale',1.)
        with torch.no_grad():
            full_before=actor.distribution(head,features).clone()
        total,risk,kl,p=conditional_risk(actor,model._cf_reference,head,features,
            [v['index'] for v in measured],[v['actual']['measured_rd'] for v in measured],
            cfg.get('cf_temperature',1.),cfg.get('cf_kl',.02))
        if cfg.get('cf_estimator','expected')=='sampled':
            # Independent gradient RNG keeps the candidate-exploration RNG
            # unchanged in this variance-control experiment.
            gradient_rng=torch.Generator().manual_seed(seed+100003*step)
            selected=int(torch.multinomial(p.detach().float(),1,generator=gradient_rng))
            costs=p.new_tensor([v['actual']['measured_rd'] for v in measured])
            total=100*(costs[selected]-costs.mean())*p[selected].log()+cfg.get('cf_kl',.02)*kl
            event['cf_pg_index']=selected
        predictions=torch.stack([scorer(v['features'],v['x']) for v in measured])
        base=outcome(state,state.anchor)
        labels=predictions.new_tensor([[-100*(v['actual'][k]-base[k]) for k in ('d1_cost','d2_cost')] for v in measured])
        fit=F.smooth_l1_loss(predictions,labels)
        mode=cfg.get('cf_learn','joint')
        loss=(total if mode!='scorer' else total.detach()*0)+(.15*fit if mode!='actor' else fit.detach()*0)
        behavior=loss.new_zeros(());behavior_logp=None
        if cfg.get('behavior_pg',0.) and mode!='scorer':
            behavior,behavior_logp=behavior_policy_loss(actor,draws,event)
            loss=loss+cfg['behavior_pg']*behavior
        before={k:v.detach().clone() for k,v in model.second.named_parameters()}
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite counterfactual objective')
        tick=time.perf_counter();loss.backward();backward=time.perf_counter()-tick
        tick=time.perf_counter();norms={};post={};rms={};largest={};meanabs={}
        for key,part in model.second.items():
            params=[v for v in part.parameters() if v.grad is not None]
            norms[key]=sum(float(v.grad.double().square().sum()) for v in params)**.5
            count=sum(v.numel() for v in params)
            rms[key]=norms[key]/count**.5 if count else None
            largest[key]=max((float(v.grad.abs().max()) for v in params),default=None)
            meanabs[key]=sum(float(v.grad.abs().sum()) for v in params)/count if count else None
            if params:torch.nn.utils.clip_grad_norm_(params,cfg['clip'],error_if_nonfinite=True)
            post[key]=sum(float(v.grad.double().square().sum()) for v in params)**.5
        opt.step();optimizer_time=time.perf_counter()-tick
        with torch.no_grad():
            full_after=actor.distribution(head,features)
            best=min(measured,key=lambda v:v['actual']['measured_rd'])['index']
        delta={key:sum(float((v.detach()-before[n]).double().square().sum()) for n,v in model.second.named_parameters() if n.startswith(key+'.'))**.5 for key in model.second}
        event.update(cf_loss=float(loss.detach()),cf_risk=float(risk.detach()),cf_kl=float(kl.detach()),
            behavior_pg_loss=float(behavior.detach()),behavior_pg_logp=behavior_logp,behavior_pg_weight=cfg.get('behavior_pg',0.),
            cf_fit=float(fit.detach()),cf_probability=p.detach().tolist(),cf_grad=norms,cf_update=delta,
            cf_estimator=cfg.get('cf_estimator','expected'),
            cf_backward_seconds=backward,cf_optimizer_seconds=optimizer_time,cf_telemetry_version=2,
            cf_full_greedy_before=int(full_before.argmax()),
            cf_full_greedy_after=int(full_after.argmax()),
            cf_best_probability_before=float(full_before[best]),cf_best_probability_after=float(full_after[best]))
        event['loss']+=float(loss.detach());event['optimizer_step_calls']+=1
        event['module_update'].update({'second_'+k:v for k,v in delta.items()})
        event['module_grad'].update({'second_'+k:v for k,v in norms.items()})
        event['module_grad_post'].update({'second_'+k:v for k,v in post.items()})
        event['module_grad_rms'].update({'second_'+k:v for k,v in rms.items()})
        event['module_grad_max'].update({'second_'+k:v for k,v in largest.items()})
        event['module_grad_mean_abs'].update({'second_'+k:v for k,v in meanabs.items()})
        for key in model.second:
            weight_norm=sum(float(before[n].double().square().sum()) for n,v in model.second.named_parameters() if n.startswith(key+'.') and v.requires_grad)**.5
            event['module_relative_update']['second_'+key]=delta[key]/weight_norm if weight_norm else None
        event['clip']=event['clip'] or any(v>cfg['clip'] for v in norms.values())
        event['grad_second']=sum(v*v for v in norms.values())**.5
        event['grad']=max(event.get('grad_first') or 0,event['grad_second'])
        event['update_second']=sum(v*v for v in delta.values())**.5
        event['backward_seconds']+=backward
        event['optimizer_seconds']+=backward+optimizer_time
        event['cf_scorer_weight']=.15 if mode!='actor' else 0.
        event['lr_second']=opt.param_groups[0]['lr']
    else:event.update(cf_loss=None,cf_risk=None,cf_kl=None,cf_fit=None)
    event['new_actual']=corpus.budget.used-before_budget
    event['cf_reused']=env.reused_calls-reuse_started
    event['reused']+=event['cf_reused']
    event['native_seconds']=corpus.worker.profile_seconds-native_started
    event['native_requests']=corpus.worker.profile_requests-requests_started
    event['entropy_semantics']='conditional softmax confidence; not greedy behavior entropy'
    event['greedy_output_behavior_entropy']=0. if cfg['exploration']==0 else None
    event['cf_total_seconds']=time.perf_counter()-started
    return event
