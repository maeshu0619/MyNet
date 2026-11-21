"""Condition-local RD costs. Actual rate and measured quality stay unmodified.

Only training GT baselines may fit slopes or dual variables. Validation is a
read-only query. Missing slopes use an explicit quality-constrained warmup;
missing D2 is an error, never a fabricated plane distortion.
"""
from collections import OrderedDict
import math
import numpy as np


def enabled(args):
    return bool(getattr(args, 'multi_condition_training', False)) and getattr(args, 'conditional_rd_mode', 'legacy') != 'legacy'


def training_scale(args):
    if getattr(args,'conditional_rd_mode','legacy')=='rate_aux':return 1.
    return max(100. * float(args.w_com) * math.log(10.), 1.)


class ConditionalRDObjective:
    def __init__(self):
        self.baselines = OrderedDict()
        self.dual = np.ones((6, 2), dtype=float)
        self.cost_ema = [None] * 6
        self.updates = [0] * 6

    @staticmethod
    def slopes(points, index):
        result = []
        for metric in ('d1', 'd2'):
            if index not in points or len(points) < 3:
                result.append(None); continue
            q = points[index][metric]
            low = sorted((v for v in points.values() if v[metric] < q-1e-6), key=lambda v:v[metric])
            high = sorted((v for v in points.values() if v[metric] > q+1e-6), key=lambda v:v[metric])
            center = points[index]
            left = low[-1] if low else center
            right = high[0] if high else center
            width = right[metric]-left[metric]
            slope = (right['log_rate']-left['log_rate'])/width if width > 1e-6 else float('nan')
            result.append(slope if math.isfinite(slope) and slope > 0 else None)
        return result

    def evaluate(self, args, baseline, mine, geometry, training=False):
        if getattr(args,'conditional_rd_mode','legacy')=='rate_aux':
            return self.evaluate_rate_aux(args,baseline,mine,geometry,training)
        from models.modules.conditional_plan_value import condition_index
        c=condition_index(args)
        fields=('sparsepcgc_decoded_d1_mse','sparsepcgc_decoded_d2_mse')
        b=np.asarray([float(baseline[k]) for k in fields]);m=np.asarray([float(mine[k]) for k in fields])
        if not np.isfinite(np.r_[b,m]).all() or (b<=0).any() or (m<0).any():
            raise ValueError('RD training requires finite measured D1/D2 and positive baseline MSE')
        ratio=float(mine.get('file_size',mine.get('bit')))/float(baseline['bit'])
        if not math.isfinite(ratio) or ratio<=0:raise ValueError('Invalid measured bit ratio')
        # Native metric PSNR has the same peak on both sides, so the ratio
        # gives its exact quality change without text-output subtraction.
        delta_q=-10*np.log10(np.maximum(m/b,1e-30))
        violation=m/b-1.-float(getattr(args,'conditional_rd_quality_tolerance',0.))
        identity=(str(args._current_input_file),float(args.sparsepcgc_voxel_size))
        if training:
            entry=self.baselines.setdefault(identity,{})
            peak=3.*float(args.sparsepcgc_psnr_resolution)**2
            entry[c]=dict(d1=10*math.log10(peak/b[0]),d2=10*math.log10(peak/b[1]),log_rate=math.log10(float(baseline['bit'])))
            self.baselines.move_to_end(identity)
            while len(self.baselines)>128:self.baselines.popitem(last=False)
        own=self.slopes(self.baselines.get(identity,{}),c)
        used=[];sources=[]
        for j in range(2):
            others=[self.slopes(v,c)[j] for v in self.baselines.values()]
            others=[v for v in others if v is not None]
            used.append(own[j] if own[j] is not None else (float(np.median(others)) if others else 0.))
            sources.append('same_training_GT' if own[j] is not None else 'training_GT_median' if others else 'quality_warmup_no_slope')
        raw_rd=math.log10(ratio)-float(np.mean(np.asarray(used)*delta_q))
        mode=getattr(args,'conditional_rd_mode','rd')
        rd=raw_rd if mode=='rd' else math.log10(ratio)
        # Preserve the local Geometry/rate tradeoff of 3*C + 150*G near B=B0,
        # expressed in log10-rate units; this is not gradient norm balancing.
        geom=float(args.cp_lambda_geom)*max(float(geometry)-float(getattr(args,'cp_tau_geom',0.)),0.)/training_scale(args)
        dual=self.dual[c].copy()
        cost=rd+geom+float(np.dot(dual,np.maximum(violation,0.)))
        old=self.cost_ema[c]
        result=dict(mode=mode,cost=float(cost),rd_loss=float(rd),raw_rd_loss=float(raw_rd),
            log_rate_ratio=math.log10(ratio),geometry_cost=geom,quality_violation=violation.tolist(),
            quality_ok=bool((violation<=0).all()),delta_psnr=delta_q.tolist(),slopes=used,
            slope_sources=sources,dual=dual.tolist(),baseline_cost=0. if old is None else old)
        if training:
            # This observation's cost/baseline use PRE-update coefficients.
            self.dual[c]=np.clip(dual+float(getattr(args,'conditional_rd_dual_lr',.01))*violation,0.,100.)
            self.cost_ema[c]=cost if old is None else .95*old+.05*cost
            self.updates[c]+=1
        return result

    def evaluate_rate_aux(self,args,baseline,mine,geometry,training=False):
        from .training_rd_curves import TrainingRDCurves
        from models.modules.conditional_plan_value import condition_index
        if not hasattr(self,'curve_bank'):self.curve_bank=TrainingRDCurves(getattr(args,'conditional_rd_curve_root',''))
        if training:self.curve_bank.observe_training(args,baseline)
        c=condition_index(args)
        ratio=float(mine.get('file_size',mine.get('bit')))/float(baseline['bit'])
        if not np.isfinite(ratio) or ratio<=0:raise ValueError('Invalid measured bit ratio')
        raw=100.*(ratio-1.)
        decoded=self.curve_bank.evaluate(args,mine)
        rd=float(np.mean(list(decoded['values'].values()))) if decoded['available'] else 0.
        violation=[float(mine['sparsepcgc_decoded_'+k+'_mse'])/float(baseline['sparsepcgc_decoded_'+k+'_mse'])-1. for k in ('d1','d2')]
        g=float(args.cp_lambda_geom)*max(float(geometry)-float(getattr(args,'cp_tau_geom',0.)),0.)
        cost=float(args.w_com)*raw+g+float(args.conditional_rd_aux_weight)*rd
        known=dict(getattr(args,'_conditional_known_reference',dict(cost=0.,geometry=0.,rd_loss=0.)))
        # No same-setting PSNR hinge and no minimum edit reward.
        result=dict(mode='rate_aux',cost=cost,rd_loss=rd,raw_rd_loss=rd,actual_compression_percent=raw,
            log_rate_ratio=math.log10(ratio),geometry_cost=g,quality_violation=violation,
            quality_ok=bool((np.asarray(violation)<=0).all()),delta_psnr=(-10*np.log10(np.maximum(1+np.asarray(violation),1e-30))).tolist(),
            slopes=[0.,0.],slope_sources=['explicit_training_GT_RD_curve']*2,dual=[0.,0.],
            rd_reference=decoded,rd_aux_weight=float(args.conditional_rd_aux_weight),
            known_no_edit_reference=known,reference_relative_cost=cost-float(known['cost']),
            reference_relative_rd=rd-float(known['rd_loss']),
            baseline_cost=0. if self.cost_ema[c] is None else self.cost_ema[c])
        if training:
            self.cost_ema[c]=cost if self.cost_ema[c] is None else .95*self.cost_ema[c]+.05*cost
            self.updates[c]+=1
        return result


def objective(args, baseline, mine, geometry, training=False):
    from .conditional_progress import progress
    tracker=progress(args)
    if not hasattr(tracker,'rd_objective'):tracker.rd_objective=ConditionalRDObjective()
    return tracker.rd_objective.evaluate(args,baseline,mine,geometry,training)


def predicted_cost(args,prediction):
    """Fixed-Q model cost in the SAME units as the measured RD objective."""
    from .conditional_progress import progress
    from models.modules.conditional_plan_value import condition_index
    value=np.asarray(prediction,dtype=float);ratio=1.+value[:3].sum()/100.
    if len(value)<6 or not np.isfinite(value).all() or ratio<=0:return None
    if args.conditional_rd_mode=='rate_aux':
        from .training_rd_curves import TrainingRDCurves
        baseline=getattr(args,'_conditional_q_gt_baseline',None)
        if baseline is None or (value[[4,5]]<=-100.).any():return None
        mine=dict(file_size=float(baseline['bit'])*ratio)
        for i,k in ((4,'d1'),(5,'d2')):
            mine['sparsepcgc_decoded_'+k+'_mse']=baseline['sparsepcgc_decoded_'+k+'_mse']*(1+value[i]/100.)
        state=getattr(progress(args),'rd_objective',None)
        bank=getattr(state,'curve_bank',None) or TrainingRDCurves(getattr(args,'conditional_rd_curve_root',''))
        decoded=bank.evaluate(args,mine)
        rd=float(np.mean(list(decoded['values'].values()))) if decoded['available'] else 0.
        return float(args.w_com)*float(value[:3].sum())+float(args.cp_lambda_geom)*max(value[3]/150.-float(getattr(args,'cp_tau_geom',0.)),0.)+float(args.conditional_rd_aux_weight)*rd
    state=getattr(progress(args),'rd_objective',None)
    c=condition_index(args);dual=np.ones(2) if state is None else state.dual[c]
    slopes=[]
    for j in range(2):
        candidates=[] if state is None else [state.slopes(v,c)[j] for v in state.baselines.values()]
        candidates=[v for v in candidates if v is not None]
        slopes.append(float(np.median(candidates)) if candidates else 0.)
    quality=value[[4,5]]/100.
    if (quality<=-1.).any():return None
    result=math.log10(ratio)
    if args.conditional_rd_mode=='rd':result+=float(np.mean(np.asarray(slopes)*10*np.log10(1.+quality)))
    result+=float(args.cp_lambda_geom)*max(value[3]/150.-float(getattr(args,'cp_tau_geom',0.)),0.)/training_scale(args)
    result+=float(np.dot(dual,np.maximum(quality-float(args.conditional_rd_quality_tolerance),0.)))
    return result


def policy_loss(model, compression, geometry):
    """Complete measured RD score loss, captured once before main backward."""
    args=model.args;debug=model.last_actuator_voxel_state['ana_den6_exact_residual_plan_debug']
    rd=dict(args._conditional_rd_result)
    lp=debug['_joint_policy_log_prob'];zero=lp*0.
    if 'conditional_rd_state_baseline' in debug:
        rd['baseline_cost']=float(debug['conditional_rd_state_baseline'])+float(rd.get('known_no_edit_reference',{}).get('cost',0.))
    scale=max(float(getattr(args,'heuristic_guidance_online_policy_backward_scale',1.)),1.)
    weight=max(float(getattr(args,'heuristic_guidance_online_policy_weight',1.)),0.)
    measured=float(compression.detach().float().mean())
    if not math.isclose(measured,100.*(10.**rd['log_rate_ratio']-1.),abs_tol=1e-4,rel_tol=1e-5):
        raise ValueError('RD teacher does not match this Actual policy Plan')
    rate_cost=float(args.w_com)*measured if rd.get('mode')=='rate_aux' else rd['log_rate_ratio']
    rate=weight*rate_cost*lp/scale
    other=weight*(rd['cost']-rate_cost-rd['baseline_cost'])*lp/scale
    decoded=weight*sum(max(v,0.)*w for v,w in zip(rd['quality_violation'],rd['dual']))*lp/scale
    entropy=-float(getattr(args,'heuristic_guidance_online_entropy_weight',.001))*float(debug['exploration_multiplier'])*debug['_joint_entropy']/scale/training_scale(args)
    correction=weight*debug.get('_conditional_cv_loss',zero)/scale
    total=rate+other+entropy+correction
    model._den6_policy_source_losses=dict(actual_compression_policy=rate,geometry=other,
        decoded_quality=decoded,entropy=entropy,q_control_variate=correction,proxy=zero,
        efficiency=zero,actual_joint_replay=zero)
    model.last_discrete_policy_debug=dict(joint_policy=True,actual_group_pair_available=False,
        joint_frame_baseline_available=True,objective_baseline_source='pre_actual_RD_state_value',
        objective_baseline_factorized_group='all',current_compression_value=measured,
        current_geometry_value=float(geometry.detach().float().mean()),actor_rd_target=rd['cost'],
        baseline=rd['baseline_cost'],advantage=rd['baseline_cost']-rd['cost'],
        policy_loss=float(total.detach()),actual_teacher_scope='complete_joint_plan_RD_cost',
        actual_plan_replay=dict(used=False,reason='RD_complete_plan_regression_only'),
        actual_plan_replay_bytes=0,actual_plan_replay_loss=0.,
        where_control_variate=dict(enabled=False,source='action_independent_RD_state'),
        efficiency_guard_passed=False,rd_objective=rd)
    return total.to(compression.dtype)


def corrected_control_variate(actual, actual_q, actual_log_prob, sampled_q, sampled_log_probs, alpha):
    """Unbiased pre-clip score estimator when Q/alpha are fixed before sampling.

    Independent fresh policy samples only; replay actions are NOT legal here.
    With inaccurate Q the variance can increase, so alpha is off by default.
    """
    if not 0.<=float(alpha)<=1.:raise ValueError('Invalid control-variate coefficient')
    if sampled_q.numel()!=sampled_log_probs.numel() or not sampled_q.numel():
        raise ValueError('Independent model samples are required for the correction')
    return (actual.detach()-float(alpha)*actual_q.detach())*actual_log_prob + float(alpha)*(sampled_q.detach()*sampled_log_probs).mean()


def plot_trace(args,episode):
    """Separate measured Actual-C and RD panels; never relabel one as the other."""
    import json
    from pathlib import Path
    root=Path(args.out_path);source=root/'compression_conditions.jsonl'
    if not source.is_file():return
    rows=[json.loads(v) for v in source.read_text().splitlines()]
    if not rows or 'rd_objective' not in rows[-1]:return
    folder=root/'rd_plots';folder.mkdir(exist_ok=True)
    output=folder/('rd_epi_%04d.png'%(episode+1))
    if output.exists():return
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(9,9),sharex=True)
    for condition in sorted(set((r['condition']['scale_ae'],r['condition']['scale_sr'],r['condition']['voxel_size']) for r in rows)):
        groups={}
        for row in rows:
            c=row['condition']
            if (c['scale_ae'],c['scale_sr'],c['voxel_size'])!=condition or 'rd_objective' not in row:continue
            ep=row['step']//max(int(args._fixed_episode_steps),1)+1
            groups.setdefault(ep,[]).append((row['actual_percent'],row['rd_objective']['rd_loss'],row['rd_objective']['cost']))
        x=sorted(groups)
        for j,ax in enumerate(axes):ax.plot(x,[np.mean(groups[k],axis=0)[j] for k in x],label=str(condition))
    rd_label='RD auxiliary [% equivalent GT rate]' if getattr(args,'conditional_rd_mode','legacy')=='rate_aux' else 'RD loss [log10 rate]'
    for ax,label in zip(axes,('Measured Actual C [%]',rd_label,'Training objective')):
        ax.set_ylabel(label);ax.grid();ax.legend(fontsize=7)
    axes[-1].set_xlabel('Episode');fig.tight_layout();fig.savefig(output);plt.close(fig)
