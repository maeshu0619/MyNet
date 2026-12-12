"""Rootを一度sampleし、同じ状態から後続を独立sampleする。"""
import copy
import time
import torch
from experiments.route9.sampling import choose as original_choose
from experiments.route8.selfplay.environment import reward
from .learning import objective


def follow_objective(info, root, config):
    if config.get('follow_reward') == 'relative_pareto':
        return -max(info['metrics'][m]['log_rate_cost']-root['metrics'][m]['log_rate_cost'] for m in ('d1','d2'))
    return objective(info, config['reward_mode'])


def choose(model,env,phase,config,settings,budget,greedy):
    if config.get('candidate_mode','legacy') == 'legacy' or phase == 0:
        return original_choose(model,env,phase,config,settings,budget,greedy)
    if config['candidate_mode'] in ('amount', 'coverage'):
        from .coverage import choose_follow
        return choose_follow(model,env,phase,config,settings,budget,greedy)
    from .selection import choose_follow
    return choose_follow(model,env,phase,config,settings,budget,greedy)


def transition(model,env,phase,config,settings,used,greedy,selection=None):
    a,t,audit=(selection if selection is not None else
               choose(model,env,phase,config,settings,config['structural_budget']-used,greedy))
    before=env.current
    row,done=env.transition(a,root=phase==0)
    r,info=reward(env.frame.base,row)
    if env.invalid:
        if config.get('candidate_mode') not in ('amount','coverage'):
            raise RuntimeError('合法候補の実現に失敗。成功値へ置換しない')
        # 実現不能なCountは以前の合法状態で終了する。誤ったstreamを作らない。
        r=env.before_audit_reward-.1
        info=dict(info,metrics={m:dict(v,log_rate_cost=v['log_rate_cost']+.1) for m,v in info['metrics'].items()})
    ops=env.last_operations
    if a['family'] in ('Add','Prune','Swap','FineAdd','FinePrune'):
        used+=ops.get('Add',0)+ops.get('Prune',0)
    if used>config['structural_budget']:raise RuntimeError('編集予算超過')
    audit.update(phase=phase,reward=r,gain=r-env.before_audit_reward,prefix=env.before_audit_reward,
                 invalid=env.invalid,outside_support=info['outside_support'],reward_details=info,
                 bits=row['bits'],delta_bits=row['bits']-before['bits'],d1_psnr=row['d1_psnr'],d2_psnr=row['d2_psnr'],
                 delta_D1=row['d1_psnr']-before['d1_psnr'],delta_D2=row['d2_psnr']-before['d2_psnr'],
                 operations=ops,log_probability=float(t['logp'].detach()),
                 Actual_compression_percent=100*(row['bits']/env.initial['baseline']['bits']-1))
    env.before_audit_reward=r
    return t,audit,row,done,used,info


def rollout(model,env,v,config,settings,greedy=False,reference_model=None):
    env.prepare(v);env.before_audit_reward=0.
    reference=None
    if not greedy and config.get('root_reward')=='relative_pareto':
        if reference_model is None:raise ValueError('訓練時の初期Root参照が必要')
        with torch.no_grad():
            a,_,_=original_choose(reference_model,env,0,config,dict(temperature=2.,epsilon=.1,count_width=.02),config['structural_budget'],True)
        row,_=env.transition(a,root=True)
        if env.invalid:raise RuntimeError('初期Rootの参照実現に失敗')
        _,reference=reward(env.frame.base,row)
        reference=dict(reference,action=a,row=row)
        env.prepare(v);env.before_audit_reward=0.
    probe=(env.inp,env.entry,copy.deepcopy(settings))
    fixed_root = config.get('greedy_frozen_root', False)
    root_settings = dict(temperature=2.,epsilon=.1,count_width=.02) if fixed_root else settings
    rt,ra,root,done,used,info=transition(model,env,0,config,root_settings,0,greedy or fixed_root)
    if fixed_root:
        ra['root_action_is_deterministic']=True
        ra['log_probability']=0.
        rt['logp']=rt['logp']*0
    if reference is not None:
        info=dict(info,reference_metrics=reference['metrics'])
        ra['training_reference']=reference
    snapshot={k:getattr(env,k) for k in ('points','current','inp','native','invalid','before_audit_reward')}
    selections=[None]*(1 if greedy else config['branches'])
    if not greedy and not done and config.get('stratified_dispersion'):
        from .coverage import sample_strata
        selections=sample_strata(model,env,config,settings,config['structural_budget']-used)
    result=[]
    for selection in selections:
        for key,value in snapshot.items():setattr(env,key,value)
        tokens=[];audits=[ra];row=root;prefix=follow_objective(info,info,config);branch_used=used
        if not done:
            for phase in range(1,config['max_decisions']):
                t,a,row,end,branch_used,detail=transition(model,env,phase,config,settings,branch_used,greedy,selection)
                t['prefix_objective']=prefix;tokens.append(t);audits.append(a)
                prefix=follow_objective(detail,info,config)
                a['follow_objective']=prefix
                if end:break
        record=dict(final_reward=audits[-1]['reward'],root_reward=ra['reward'],root_result=root,final=row,
                    actions=audits,source=env.entry['source'],dataset=env.entry['dataset'],voxel=v)
        result.append(dict(tokens=tokens,objective=prefix,record=record))
    return rt,info,result,probe
