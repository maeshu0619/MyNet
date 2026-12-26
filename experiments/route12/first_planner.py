"""Inherited first-stage decisions emit Plans before any Codec preview.

Temporary preview arrays are explicit. No Environment.transition is called and
the quantized source is never replaced. Legacy SparseState still consumes one
root preview array; this remaining full-array dependency is not hidden.
"""
import numpy as np
import torch
from experiments.route9.sampling import choose as root_choice,root_distribution
from experiments.route9_joint.common import SETTINGS
from experiments.route9_selector.candidates import SUPPORTED
from experiments.route9_precision.study import snapshot
from experiments.route11.inherited_policy import group_pool,top_decision,select_first
from experiments.route9.fast_environment import canonical
from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route8.realize import repair_increase
from experiments.route8.selfplay.environment import reward
from .plan import Plan


def count_plan(original,current,base,target0,target1):
    corrected=correct_counts(current,target0,target1,0,fit_count_budget=True)
    if corrected is None:corrected=repair_increase(current,target0,target1,0)
    if corrected is None:return None,None
    temporary=canonical(corrected[0])
    return base.then(Plan.difference(current,temporary),original),temporary


def first_forward(model,env,q,draw):
    ref=model.foundation
    env.prepare(q)
    original=env.grid
    empty=Plan([],[])
    settings=dict(SETTINGS,temperature=SETTINGS['temperature']*draw.temperature,
                  epsilon=draw.epsilon) if draw.learn else SETTINGS
    action,info,audit=root_choice(ref.root,env,0,ref.config,settings,
                                  ref.config['structural_budget'],not draw.learn)
    model.root_kl=None
    if draw.learn:
        draw.logp.append(info['logp'])
        if getattr(draw,'anchor',False):
            current=root_distribution(ref.root,env.inp,env.entry,settings)[5]
            with torch.no_grad():
                initial=root_distribution(model.reference_root[0],env.inp,env.entry,settings)[5]
            model.root_kl=(initial*(initial.clamp_min(1e-30).log()-current.clamp_min(1e-30).log())).sum()
    root_info=dict(root=audit['action'],root_family_probability=audit['family_probability'],
                   root_probability=float(info['logp'].detach().exp()))
    family=action['family'];done=family=='Stop'
    root_plan=empty;root=env.current;temporary=original
    if family=='StartGT':root=env.gt_state()
    elif family in ('StartPrune','Count'):
        if not hasattr(env,'observation_plans') or q not in env.observation_plans:
            raise RuntimeError('Live observation Plan was not produced')
        root_plan=env.observation_plans[q]
        temporary=env.pruned
        if family=='StartPrune':root=env.initial['prune']
        else:
            root_plan,temporary=count_plan(original,env.pruned,root_plan,action['n0'],action['n1'])
            if root_plan is None:
                env.invalid=True;root_plan=empty;temporary=original;done=True
            else:
                # A virtual Codec preview, after the Root Plan is already fixed.
                root=env.encode(temporary)
    elif family!='Stop':raise ValueError('Unexpected inherited Root Family '+family)
    model.root_plan=root_plan;model.first_plan=root_plan
    env.root_plan=root_plan;env.completed_plan=root_plan
    if done:
        return root,root,dict(**root_info,shortlist=[],selected={'family':'Stop'})
    # Root view for legacy first-stage structural features. This is not an output edit.
    env.points=temporary;env.current=root
    env.last_operations=dict(Add=len(root_plan.add),Prune=len(root_plan.remove))
    if env.quality:env.before_reward,env.reward_info=reward(env.frame.base,root)
    env.refresh()
    if q<1.25:return root,root,dict(**root_info,shortlist=[],selected={'family':'Stop'})
    pool=group_pool(env,model,draw)
    selected=top_decision(pool,ref.top,ref.trial[3:],draw) if q<=1.75 else pool.anchor
    shortlist=[]
    if q in SUPPORTED:selected,shortlist=select_first(pool,selected,model.selector,draw)
    if selected['family']=='Stop':anchor=root
    elif selected['family']=='Count':
        full,temporary=count_plan(original,env.points,root_plan,selected['n0'],selected['n1'])
        if full is None:raise ValueError('Inherited selected Count is illegal')
        model.first_plan=full
        anchor=env.encode(temporary)
    else:
        extra=Plan(selected.get('remove',[]),selected.get('add',[]))
        model.first_plan=root_plan.then(extra,original)
        # Whole X0 is realized only for this explicitly retained Codec preview.
        anchor=env.encode(model.first_plan.apply(original))
    env.completed_plan=model.first_plan
    return root,anchor,dict(**root_info,shortlist=shortlist,selected=selected)
