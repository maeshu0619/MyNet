"""Actual two-proposal training, separate RD objective and auxiliary value fit."""
import hashlib,time
import numpy as np
import torch
from torch.nn import functional as F
from .joint_trace import JointDraw as Decisions
from experiments.route11.inherited_training import outcome,utility
from experiments.route10.learning import curriculum
from experiments.route9_rd_explore.run import get_grid
from experiments.route9.array_ops import unique_rows
from .integrated_training import install_reuse
from .shared_policy import proposals,select,completed_plan
from .half_schedule import schedule


def _update(model,opts,corpus,preview,name,q,seed,cfg,rng,bank,step):
    begin=time.perf_counter();budget=corpus.budget.used;native_start=corpus.worker.profile_seconds;requests_start=corpus.worker.profile_requests
    env=corpus.environment(name)
    from experiments.route9_online.foundation import PRIOR
    from experiments.route9_toprefine import plan as top_plan
    if hasattr(env,"caches"):env.caches=tuple(dict.fromkeys((*env.caches,PRIOR,top_plan.PREVIOUS)))
    install_reuse(env)
    setup_seconds=time.perf_counter()-begin;cache=env.reused_calls
    phase,epsilon,temp,scale=schedule(step,cfg)
    train_first='first' in opts;train_second='second' in opts
    explore=epsilon>0
    staged=cfg.get('exploration_mode','conditional')=='stage'
    first_explore=explore and (not staged or float(torch.rand((),generator=rng))<epsilon)
    if cfg.get('lock_first_exploration'):first_explore=False
    proposal_explore=explore and (not staged or float(torch.rand((),generator=rng))<epsilon)
    if cfg.get('cf_greedy_prefix'):proposal_explore=False
    draw=Decisions(rng,0. if staged else epsilon,temp,first_explore)
    draw.anchor=train_first and cfg['root_anchor']>0
    sampled=bool(first_explore and cfg['observer_every'] and (step+1)%cfg['observer_every']==0)
    env.observer_logp=None
    if sampled:
        corpus.observer_draw=(int(torch.randint(2**31,(),generator=rng)),step)
        env.inputs_ready.pop(q,None)
    env.last_observation_profile={}
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
        stage='first' if opt is opts.get('first') else 'second'
        for group in opt.param_groups:group['lr']=cfg[stage+'_lr']*scale*group.get('lr_scale',1.)
    old_quality=env.quality
    env.deferred_quality=True;env.quality=False
    try:
        with torch.set_grad_enabled(train_first or sampled):root,anchor,first=model.first_forward(env,q,draw)
    finally:
        env.deferred_quality=False;env.quality=old_quality;corpus.observer_draw=None
        if sampled:env.inputs_ready.pop(q,None)
    if env.observer_logp is not None and train_first and not cfg.get('freeze_observer'):draw.logp.append(env.observer_logp)
    anchor=env.ensure_quality(anchor)
    first_seconds=time.perf_counter()-begin
    state=corpus.state_from(name,q,seed,root,anchor)
    tick=time.perf_counter()
    # Same generator, count, Native previews and features as deterministic inference.
    with torch.set_grad_enabled(train_second):
        options,decisions=proposals(corpus,preview,state,model.second['actor'],rng,0. if staged else epsilon,
                                     temp if proposal_explore else 1.,stochastic=proposal_explore if staged else None)
    corpus.last_decisions=decisions
    feature_seconds=time.perf_counter()-tick
    with torch.no_grad():choice,selection=select(options,model.second['scorer'],rng,epsilon,record_branch=staged)
    tick=time.perf_counter()
    rows=[anchor];outcomes=[outcome(state,anchor)]
    for i,option in enumerate(options,1):
        if not opts and not cfg.get('measure_all') and cfg.get('native_backend')!='cpu-diagnostic' and i!=selection['index']:
            rows.append(None);outcomes.append(None)
            continue
        row,_,_=corpus.measure(state,option['points'],option['features'])
        rows.append(row);outcomes.append(outcome(state,row))
    actual_seconds=time.perf_counter()-tick
    index=selection['index'];final=outcomes[index];base=outcomes[0]
    weight=cfg['basic_weight']
    all_measured=all(v is not None for v in outcomes)
    expected=sum(p*v['measured_rd'] for p,v in zip(selection['selection_distribution'],outcomes)) if all_measured else None
    terminal=expected if cfg.get('credit_estimator','sampled')=='expected' and expected is not None else final['measured_rd']
    terminal_variance=sum(p*(v['measured_rd']-expected)**2 for p,v in zip(selection['selection_distribution'],outcomes)) if all_measured else None
    baseline_row=next(v for v in state.gt if v['voxel_size']==q)
    baseline_rd=outcome(state,baseline_row)['measured_rd']
    signal=weight*base['measured_rd']+(1-weight)*terminal-baseline_rd
    # Baselines are state-dependent PREVIOUS experience, independent of this action.
    b1=bank.get('first_ema',0.);b2=bank.get('second_ema',0.)
    second_credit=terminal-base['measured_rd'] if cfg.get('second_baseline','state')=='anchor' else terminal
    adv1=signal-b1;adv2=second_credit-b2
    zero=next(model.parameters()).new_zeros(())
    policy1=adv1*torch.stack(draw.logp).sum() if train_first and draw.logp else zero
    lp2=[p for d in decisions for p in d.logp]
    policy2=adv2*torch.stack(lp2).sum() if train_second and lp2 and proposal_explore else zero
    scorer=zero;rank=zero
    if train_second and options:
        predictions=torch.stack([model.second['scorer'](o['features'],o['x']) for o in options])
        labels=predictions.new_tensor([[-100*(v[k]-base[k]) for k in ('d1_cost','d2_cost')] for v in outcomes[1:]])
        scorer=F.smooth_l1_loss(predictions,labels)
        targets=labels.min(1).values
        # Keep has exactly zero true and predicted relative gain.
        scores=torch.cat((predictions.new_zeros(1),predictions.min(1).values))
        true=torch.cat((predictions.new_zeros(1),targets))
        pairs=[(i,j) for i in range(len(true)) for j in range(len(true)) if true[i]>true[j]+1e-6]
        if pairs:rank=torch.stack([(true[i]-true[j]).clamp(max=2)*F.softplus(scores[j]-scores[i]) for i,j in pairs]).mean()
    with torch.no_grad():
        candidate_details=[dict(id=o['id'],plan=o['plan'],proposal_probability=o['probability'],predicted_gain=model.second['scorer'](o['features'],o['x']).tolist(),
             actual=outcomes[i+1]) for i,o in enumerate(options)]
    rootkl=model.root_kl if model.root_kl is not None else zero
    firstkl=torch.stack(draw.kls).mean() if draw.kls else zero
    secondkls=[]
    for d in decisions:
        for h,x,i in d.trace:
            p=model.second['actor'].distribution(h,x,0. if staged else epsilon,temp if proposal_explore else 1.)
            with torch.no_grad():p0=model.second['actor']._joint_reference[0].distribution(h,x,0. if staged else epsilon,temp if proposal_explore else 1.)
            secondkls.append((p0*(p0.clamp_min(1e-30).log()-p.clamp_min(1e-30).log())).sum())
    secondkl=torch.stack(secondkls).mean() if secondkls else zero
    loss=policy1+policy2+.15*scorer+cfg['replay']*rank+cfg['root_anchor']*(rootkl+firstkl)+cfg['joint_second_kl']*secondkl
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite shared objective')
    monitor_epsilon=0. if staged else epsilon
    monitor_temperature=temp if proposal_explore else 1.
    actor_probabilities=[(h,x,model.second['actor'].distribution(h,x,monitor_epsilon,monitor_temperature).detach()) for d in decisions for h,x,i in d.trace]
    model._joint_last_audit=dict(first_kl=float((firstkl+rootkl).detach()),second_kl=float(secondkl.detach()),decisions=draw.audit,probabilities=draw.audit_probs)
    before={k:p.detach().clone() for k,p in model.named_parameters() if p.requires_grad}
    tick=time.perf_counter()
    if opts and loss.requires_grad:loss.backward()
    backward=time.perf_counter()-tick
    model._joint_grad_counts={k:dict(present=sum(p.numel() for p in mod.parameters() if p.grad is not None),nonzero=sum(int(torch.count_nonzero(p.grad)) for p in mod.parameters() if p.grad is not None)) for stage in ('first','second') for name,mod in getattr(model,stage).items() for k in [stage+'.'+name]}
    module_grad={};post={};delta={};relative={};grads={};clip=False;grad_rms={};grad_max={};grad_mean={}
    tick=time.perf_counter()
    optimizer_calls=0
    for stage,opt in opts.items():
        allparams=[p for g in opt.param_groups for p in g['params']]
        norms=[]
        for name,mod in getattr(model,stage).items():
            params=[p for p in mod.parameters() if p.requires_grad and p.grad is not None]
            norm=sum(float(p.grad.detach().double().square().sum()) for p in params)**.5
            key=stage+'_'+name;module_grad[key]=norm;norms.append(norm)
            count=sum(p.numel() for p in params)
            grad_rms[key]=norm/count**.5 if count else None
            grad_max[key]=max((float(p.grad.detach().abs().max()) for p in params),default=None)
            grad_mean[key]=sum(float(p.grad.detach().abs().sum()) for p in params)/count if count else None
            if cfg['clip_mode']=='module' and params:torch.nn.utils.clip_grad_norm_(params,cfg['clip'],error_if_nonfinite=True)
        grads[stage]=sum(v*v for v in norms)**.5
        if cfg['clip_mode']=='stage':torch.nn.utils.clip_grad_norm_(allparams,cfg['clip'],error_if_nonfinite=True)
        clip=clip or (grads[stage]>cfg['clip'] if cfg['clip_mode']=='stage' else any(v>cfg['clip'] for v in norms))
        for name,mod in getattr(model,stage).items():
            post[stage+'_'+name]=sum(float(p.grad.detach().double().square().sum()) for p in mod.parameters() if p.grad is not None)**.5
        if any(p.grad is not None for p in allparams):
            opt.step();optimizer_calls+=1
    for stage in ('first','second'):
        for name,mod in getattr(model,stage).items():
            pairs=[(k,p) for k,p in model.named_parameters() if k.startswith(stage+'.'+name+'.') and k in before]
            ds=sum(float((p.detach()-before[k]).double().square().sum()) for k,p in pairs)**.5
            ws=sum(float(before[k].double().square().sum()) for k,p in pairs)**.5
            delta[stage+'_'+name]=ds;relative[stage+'_'+name]=ds/ws if ws else None
    model._joint_changes={stage+'.'+name:sum(int(torch.count_nonzero(p.detach()-before[k])) for k,p in model.named_parameters() if k.startswith(stage+'.'+name+'.') and k in before) for stage in ('first','second') for name in getattr(model,stage)}
    opt_seconds=time.perf_counter()-tick+backward
    with torch.no_grad():
        actor_kl=[float((p*(p.clamp_min(1e-30).log()-model.second['actor'].distribution(h,x,monitor_epsilon,monitor_temperature).clamp_min(1e-30).log())).sum()) for h,x,p in actor_probabilities]
    if sampled:corpus.refresh_observer()
    bank['first_ema']=.9*b1+.1*signal;bank['second_ema']=.9*b2+.1*second_credit
    seen=bank.setdefault('seen',set())
    novel=[o['id'] not in seen for o in options]
    seen.update(o['id'] for o in options)
    all_measured=all(v is not None for v in outcomes)
    both=[max(v[k]-base[k] for k in ('d1_cost','d2_cost'))<0 if v is not None else None for v in outcomes[1:]]
    # Store absolute outcome with anchor identity. Never reuse these as stale PG.
    bank.setdefault('experiences',[]).append(dict(anchor=hashlib.sha256(get_grid(anchor).tobytes()).hexdigest(),
                  choices=[o['id'] for o in options],outcomes=outcomes,selected=index))
    bank['experiences']=bank['experiences'][-32:]
    plan=completed_plan(state,choice);output=plan.apply(state.original)
    if not np.array_equal(output,get_grid(rows[index])):raise RuntimeError('Final Plan differs from measured input')
    costs=[v['measured_rd'] for v in outcomes if v is not None]
    second_plan=choice['plan'] if choice else None
    return dict(**final,first_rd=base['measured_rd'],first_d1_cost=base['d1_cost'],first_d2_cost=base['d2_cost'],root_bits=root['bits'],first_bits=anchor['bits'],bits=rows[index]['bits'],
        d1_psnr=rows[index]['d1_psnr'],d2_psnr=rows[index]['d2_psnr'],loss=float(loss.detach()),
        pg=float((policy1+policy2).detach()),policy_first=float(policy1.detach()),policy_second=float(policy2.detach()),
        scorer=float(scorer.detach()),rank=float(rank.detach()),root_kl=float(rootkl.detach()),anchor_loss=float(rootkl.detach())*cfg['root_anchor'],
        second_credit=second_credit,second_baseline=cfg.get('second_baseline','state'),
        expected_selection_rd=expected,terminal_cost_variance=terminal_variance,credit_estimator=cfg.get('credit_estimator','sampled'),
        first_exploration_branch=first_explore if staged else None,proposal_exploration_branch=proposal_explore if staged else None,
        exploration_mode=cfg.get('exploration_mode','conditional'),
        advantage_first=adv1,advantage_second=adv2,reward=baseline_rd-final['measured_rd'],gain_basic=baseline_rd-base['measured_rd'],gain_additional=base['measured_rd']-final['measured_rd'],gain_total=baseline_rd-final['measured_rd'],epsilon=epsilon,temperature=temp,phase=phase,
        entropy=float(torch.stack([v for d in decisions for v in d.entropy]).mean()) if decisions else None,
        grad_first=grads.get('first'),grad_second=grads.get('second'),grad=max(grads.values()) if grads else None,clip=clip,
        module_grad=module_grad,module_grad_post=post,module_update=delta,module_relative_update=relative,
        module_grad_rms=grad_rms,module_grad_max=grad_max,module_grad_mean_abs=grad_mean,
        actor_conditional_kl=float(np.mean(actor_kl)) if actor_kl else None,
        update_first=sum(v*v for k,v in delta.items() if k.startswith('first'))**.5,
        update_second=sum(v*v for k,v in delta.items() if k.startswith('second'))**.5,
        first_seconds=first_seconds,candidate_features_seconds=feature_seconds,candidate_actual_seconds=actual_seconds,
        setup_seconds=setup_seconds,native_seconds=corpus.worker.profile_seconds-native_start,native_requests=corpus.worker.profile_requests-requests_start,
        backward_seconds=backward,optimizer_seconds=opt_seconds,optimizer_step_calls=optimizer_calls,
        first_action={k:first['selected'][k] for k in ('family','variant','scope') if k in first['selected']},root_action=first['root'],
        family=second_plan['family'] if second_plan else 'Keep',second_plan=second_plan,second_selected=choice is not None,
        candidate_count=len(options),legal_candidates=len(options),candidate_details=candidate_details,selection=selection,keep=int(choice is None),
        chosen=choice['id'] if choice else 'Keep',regret=final['measured_rd']-min(costs) if all(v is not None for v in outcomes) else None,
        new_plans=sum(novel),new_success=sum(n and b for n,b in zip(novel,both)) if all_measured else None,
        candidate_both_count=sum(both) if all_measured else None,
        selected_both_improve=max(final[k]-base[k] for k in ('d1_cost','d2_cost'))<0,
        false_accept=choice is not None and max(final[k]-base[k] for k in ('d1_cost','d2_cost'))>0,
        accept_threshold=0.,proposal_log_probability=float(torch.stack(lp2).sum().detach()) if lp2 else None,
        first_log_probability=float(torch.stack(draw.logp).sum().detach()) if draw.logp else None,
        improved=int(final['measured_rd']<base['measured_rd']),new_actual=corpus.budget.used-budget,reused=env.reused_calls-cache,
        final_plan_remove=len(plan.remove),final_plan_add=len(plan.add),
        actual_grid=rows[index].get('grid'),decoded_path=rows[index].get('actual',{}).get('decoded_path'),
        baseline_bits=next(v['bits'] for v in state.gt if v['voxel_size']==q) if hasattr(state,'gt') else None,
        first_n0=state.sig['counts'][0] if hasattr(state,'sig') else None,first_n1=state.sig['counts'][1] if hasattr(state,'sig') else None,
        n0=len(output),n1=len(unique_rows(output//2)),input_n0=len(state.original),input_n1=len(unique_rows(state.original//2)),
        lr_first=opts['first'].param_groups[0]['lr'] if train_first else None,lr_second=opts['second'].param_groups[0]['lr'] if train_second else None,
        observer_credit=env.observer_credit if sampled else None,output_plan_applications=1,
        final_plan_sha256=hashlib.sha256(plan.remove.tobytes()+plan.add.tobytes()).hexdigest(),
        **getattr(env,'last_observation_profile',{}))


def update(model,opts,corpus,preview,name,q,seed,cfg,rng,bank,step):
    wall_start=time.perf_counter();cpu_start=time.process_time()
    horizon=max(1,cfg['horizon']);fraction=step/horizon
    stage=1 if fraction<cfg['joint_boundaries'][0] else 2 if fraction<cfg['joint_boundaries'][1] else 3
    permitted=cfg['learn']
    for n,p in model.named_parameters():
        first=n.startswith('first.')
        active=(permitted in ('joint','first') and stage>=2 and (stage==3 or n.startswith(('first.root.','first.selector.')))) if first else permitted in ('joint','second')
        if n.startswith(('first.root.decision.','first.root.count.dual.')):active=False
        if n.startswith('second.actor.') and fraction<cfg['joint_core_after'] and '.delta' not in n:active=False
        p.requires_grad_(active)
    activeopts={k:v for k,v in opts.items() if k!='first' or stage>=2}
    coverage={};hooks=[];module_seconds={};starts={}
    for st in ('first','second'):
        for n,m in getattr(model,st).items():
            key=st+'.'+n;coverage[key]=set()
            def begin(mod,inp,key=key):starts[id(mod)]=time.perf_counter()
            def capture(mod,inp,out,key=key):
                coverage[key].update(id(p) for p in mod.parameters(recurse=False))
                module_seconds[key]=module_seconds.get(key,0.)+time.perf_counter()-starts[id(mod)]
            for sub in m.modules():
                if list(sub.parameters(recurse=False)):
                    hooks.append(sub.register_forward_pre_hook(begin));hooks.append(sub.register_forward_hook(capture))
    actor=model.second['actor'];original_distribution=actor.distribution;visited_heads=set()
    def traced_distribution(head,*args,**kwargs):
        visited_heads.add(head)
        return original_distribution(head,*args,**kwargs)
    actor.distribution=traced_distribution
    try:result=_update(model,activeopts,corpus,preview,name,q,seed,cfg,rng,bank,step)
    finally:
        actor.distribution=original_distribution
        for h in hooks:h.remove()
    if hasattr(actor,'delta'):
        for head in visited_heads:coverage['second.actor'].add(id(actor.delta[head]))
    audit={}
    for st in ('first','second'):
        for n,m in getattr(model,st).items():
            key=st+'.'+n;ps=list(m.parameters());audit[key]=dict(total=sum(p.numel() for p in ps),trainable=sum(p.numel() for p in ps if p.requires_grad),forward_elements=sum(p.numel() for p in ps if id(p) in coverage[key]),forward_module_visited=bool(coverage[key]),changed_elements=model._joint_changes.get(key),optimizer_elements=sum(p.numel() for g in opts.get(st, type('O',(),{'param_groups':[]})()).param_groups for p in g['params'] if any(p is q for q in ps)),**model._joint_grad_counts.get(key,{}))
    from .joint_control import adjust
    auditkl=model._joint_last_audit
    adjustment=adjust(activeopts,{'first':auditkl['first_kl'],'second':auditkl['second_kl']},step)
    import resource
    result.update(profile_cpu_seconds=time.process_time()-cpu_start,profile_wall_seconds=time.perf_counter()-wall_start,profile_module_seconds=module_seconds,main_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,joint_adjustment=adjustment,joint_stage=stage,joint_audit=audit,joint_policy_audit=auditkl)
    return result
