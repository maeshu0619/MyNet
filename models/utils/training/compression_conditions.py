"""Explicit RD conditions for the experimental shared SparsePCGC policy.

The public test_route switch selects this experiment; autonomous_route selects
the unchanged autonomous editing algorithm in both main and experimental runs.
"""
import json
import math
from pathlib import Path

SPARSE_CONDITIONS = ((1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 3))


def enabled(args):
    return bool(getattr(args, 'multi_condition_training', False))


def condition(args):
    return dict(voxel_size=float(args.sparsepcgc_voxel_size),
                scale_ae=int(args.sparsepcgc_scale_ae), scale_sr=int(args.sparsepcgc_scale_sr))


def set_condition(args, point):
    if any(isinstance(point[k], bool) or int(point[k]) != point[k] for k in ('scale_ae','scale_sr')):
        raise ValueError('AE/SR must be integers')
    v, ae, sr = float(point.get('voxel_size', 1.)), int(point['scale_ae']), int(point['scale_sr'])
    depth = int(args.sparsepcgc_native_bit_depth)
    if not math.isfinite(v) or v <= 0 or ae not in (0, 1) or sr < 0 or ae+sr >= depth:
        raise ValueError('Invalid compression condition')
    args.sparsepcgc_voxel_size = v
    # Geometry/context builders consult this derived value before quantizing.
    # Leaving the parse-time value here silently retained the v=1 coordinate
    # frame after a later condition switch.
    args.sparsepcgc_effective_qs=v*int(getattr(args,'sparsepcgc_pos_quantscale',1))
    args.sparsepcgc_scale_ae, args.sparsepcgc_scale_sr = ae, sr
    args.sparsepcgc_scale_m = depth-ae-sr
    args.sparsepcgc_dense_scale_ae_list = [ae]
    args.sparsepcgc_dense_scale_sr_list = [sr]
    args._autonomous_native_context_path = ''
    args._conditional_quality_penalty = None
    return condition(args)


def select_training_condition(args, step):
    """Rotate conditions per frame as well as per step (100 is not /6).

    A naive global_step%6 would expose a fixed frame to only three settings.
    This offset exposes it to all six settings over six fixed-frame episodes.
    """
    length = max(int(getattr(args, '_fixed_episode_steps', 100)), 1)
    episode, position = divmod(int(step), length)
    ae, sr = SPARSE_CONDITIONS[(position+episode) % len(SPARSE_CONDITIONS)]
    probability=1./6
    if bool(getattr(args,'conditional_adaptive_sampling',False)) and int(step)>=600:
        from .conditional_progress import progress
        import numpy as np
        probabilities=progress(args).distribution()
        seed=(int(getattr(args,'seed',0))+int(step)*104729)&0x7fffffff
        index=int(np.random.RandomState(seed).choice(6,p=probabilities))
        ae,sr=SPARSE_CONDITIONS[index];probability=float(probabilities[index])
    voxel=1.
    if getattr(args,'conditional_design','previous')=='recovered':
        from .conditional_progress import progress
        tracker=progress(args)
        warm=max(int(args.conditional_voxel_expand_updates),1)
        sizes=list(args.conditional_voxel_sizes)
        # Each AE/SR first receives warm updates at the representative grid.
        # Expansion follows the least-exposed AE/SR, not the wall-clock episode.
        available=min(1+min(tracker.optimizer_updates)//warm,len(sizes))
        index=SPARSE_CONDITIONS.index((ae,sr))
        voxel=sizes[tracker.counts[index]%available]
    result=set_condition(args, dict(voxel_size=voxel, scale_ae=ae, scale_sr=sr))
    args._conditional_selection_probability=probability
    args._conditional_importance_weight=(1./6)/probability
    return result


def condition_features(args, like):
    return like.new_tensor([math.log2(float(args.sparsepcgc_voxel_size)),
                            float(args.sparsepcgc_scale_ae), float(args.sparsepcgc_scale_sr)])


def prepare_quality_credit(args, loss, cache_key):
    """Compare final decoded MINE and decoded Baseline against the SAME raw GT.

    Measurements originate in the actual encode/decode worker. No predicted
    distortion or tolerance is substituted for a missing measurement.
    """
    baseline = loss._get_cached_actual_gt(cache_key)
    mine = getattr(args, '_conditional_last_measurement', None)
    if not baseline or not mine or 'sparsepcgc_decoded_d1_mse' not in baseline:
        raise RuntimeError('Missing condition-matched decoded geometry measurements')
    b, m = float(baseline['sparsepcgc_decoded_d1_mse']), float(mine['sparsepcgc_decoded_d1_mse'])
    if not math.isfinite(b+m) or b <= 0:
        raise ValueError('Decoded D1 MSE must be finite; zero baseline needs an explicit absolute-distortion protocol')
    penalty = max(100.*(m/b-1.), 0.)
    args._conditional_quality_penalty = penalty
    args._conditional_last_baseline = baseline
    return baseline, mine, penalty


def compact_joint_audit(audit):
    """Log exact transaction totals without repeating every point edit.

    Full action primitives remain in the policy state and paired Q features.
    This is a detached logging projection, never an action/gradient change.
    """
    result=dict(audit);decisions=result.pop('decisions',[]);groups={}
    for d in decisions:
        key=(d['kind'],d.get('level'))
        group=groups.setdefault(key,dict(kind=key[0],level=key[1],transactions=0,counts=dict(Add=0,Prune=0,Adjust=0)))
        group['transactions']+=1
        for op,value in d['counts'].items():group['counts'][op]+=int(value)
    result['accepted_transactions']=len(decisions)
    result['decision_summaries']=list(groups.values())
    return result


def record_step(args, model, loss, cache_key, geometry, writer):
    baseline, mine, penalty = prepare_quality_credit(args, loss, cache_key)
    from .conditional_rd_objective import enabled as rd_enabled, objective
    if rd_enabled(args):
        args._conditional_rd_result=objective(args,baseline,mine,float(geometry.detach()),training=True)
        writer.write('ConditionalRDObjective: '+json.dumps(args._conditional_rd_result))
    debug = (model.last_actuator_voxel_state or {}).get('ana_den6_exact_residual_plan_debug', {})
    counts = debug.get('selected_counts', {})
    if hasattr(loss, 'conditional_value_trainer'):
        trainer = loss.conditional_value_trainer
        features = model.actuator._conditional_pair_features
        train_loss = trainer.observe(features, baseline, mine, float(geometry.detach()), args)
        loss._surrogate_step = int(trainer.model.regression_updates)
        loss.last_compression_debug['surrogate_train_loss'] = train_loss
        writer.write('ConditionalValueLearning: '+json.dumps(dict(step=int(args._global_train_step),
            regression_loss=train_loss,gradient_l2=trainer.last_grad,update_l2=trainer.last_update,
            updated_this_step=trainer.last_did_update,regression_updates=int(trainer.model.regression_updates),
            gradient_l2_after_clip=trainer.last_post_grad,gradient_rms_after_clip=trainer.last_grad_rms,
            relative_update=trainer.last_relative_update,
            metrics=trainer.metrics())))
        from .conditional_progress import progress
        progress(args).observe(args,debug,100.*(mine['file_size']/baseline['bit']-1.),
            float(geometry.detach()),penalty)
    result = dict(step=int(args._global_train_step), frame=str(args._current_input_file),
                  condition=condition(args), baseline_bits=baseline['bit'], mine_bits=mine['file_size'],
                  actual_percent=100.*(mine['file_size']/baseline['bit']-1.),
                  precodec_geometry=float(geometry.detach()), decoded_quality_penalty_percent=penalty,
                  baseline_d1_mse=baseline['sparsepcgc_decoded_d1_mse'],
                  mine_d1_mse=mine['sparsepcgc_decoded_d1_mse'],
                  baseline_d1_psnr=baseline['sparsepcgc_decoded_d1_psnr'],
                  mine_d1_psnr=mine['sparsepcgc_decoded_d1_psnr'],
                  decoded_chamfer=mine['sparsepcgc_decoded_chamfer'],
                  decoded_max_distance=mine['sparsepcgc_decoded_max_distance'],
                  sopa_main_bits=mine['sparsepcgc_sopa_main_bits'],
                  slne_side_bits=mine['sparsepcgc_slne_bits'],
                  wrapper_bits=mine['sparsepcgc_wrapper_bits'],
                  counts=counts,
                  ratios={k:float(v)/baseline['point_count'] for k,v in counts.items()},
                  surrogate_step=int(loss._surrogate_step),
                  gradient_quality_source='Actual decoded D1, score-function joint policy')
    prediction=loss.last_compression_debug.get('surrogate_pred_raw_percent')
    result['surrogate_pred_percent']=prediction
    result['surrogate_prediction_timing']='before_current_Actual_regression_update'
    result['surrogate_signed_error_percent']=None if prediction is None else float(prediction)-result['actual_percent']
    result['condition_probability']=float(getattr(args,'_conditional_selection_probability',1./6))
    if rd_enabled(args):
        result['rd_objective']=dict(args._conditional_rd_result)
        result['baseline_d2_mse']=baseline['sparsepcgc_decoded_d2_mse']
        result['mine_d2_mse']=mine['sparsepcgc_decoded_d2_mse']
    if 'conditional_joint' in debug:
        result['joint_actor']=(compact_joint_audit(debug['conditional_joint'])
            if getattr(args,'conditional_design','previous')=='recovered' else debug['conditional_joint'])
    result['objective_importance_weight']=float(getattr(args,'_conditional_importance_weight',1.))
    if enabled(args):
        from .conditional_progress import progress
        from models.modules.conditional_plan_value import condition_index
        tracker=progress(args);c=condition_index(args)
        result['condition_observations']=tracker.counts[c]
        result['condition_updates_before_optimizer']=tracker.optimizer_updates[c]
        result['profitable_quality_preserving_fraction']=tracker.discoveries[c]/max(tracker.counts[c],1)
    writer.write('CompressionConditionStep: '+json.dumps(result, ensure_ascii=False))
    path = Path(args.out_path)/'compression_conditions.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(result, ensure_ascii=False)+'\n')
    return result


def validate_all_conditions(validation, **kwargs):
    """Use the same fixed held-out frames and greedy policy for every setting."""
    args, writer = kwargs['args'], kwargs['writer']
    episode=int(kwargs.get('episode',0))
    interval=max(int(getattr(args,'conditional_validation_interval',5)),1)
    if episode>0 and (episode+1)%interval:
        args._autonomous_validation_measurements=[]
        return dict(value=None,geometry_value=None,fixed_objective=None,count=0,
            validation_skipped=True,reason='conditional_validation_interval')
    previous = condition(args)
    results, measurements = [], []
    args._inside_condition_validation = True
    try:
        panel=(getattr(args,'conditional_validation_voxel_panel',[1.,1.25,1.5,2.,3.,4.])
               if getattr(args,'conditional_design','previous')=='recovered' else [1.]*6)
        for index,(ae,sr) in enumerate(SPARSE_CONDITIONS):
            point = set_condition(args, dict(scale_ae=ae,scale_sr=sr,voxel_size=panel[index]))
            result = validation(**kwargs)
            result['condition'] = point
            results.append(result)
            measurements.extend(getattr(args,'_autonomous_validation_measurements',[]))
            from .conditional_progress import progress
            progress(args).validation_update(SPARSE_CONDITIONS.index((ae,sr)),result,args)
            writer.write('CompressionConditionValidation: '+json.dumps(result))
        fields = ('value','geometry_value','fixed_objective')
        if getattr(args,'conditional_rd_mode','legacy')=='rate_aux':fields+=('relative_fixed_objective',)
        aggregate = {k:(sum(float(r[k]) for r in results)/len(results)
                        if all(r.get(k) is not None for r in results) else None) for k in fields}
        aggregate.update(count=sum(r['count'] for r in results), conditions=results,
                         sample_names=[n for r in results for n in r['sample_names']],
                         sample_signature=results[0].get('sample_signature',''),diagnostic_policy='conditional_network')
        aggregate['fixed_condition_panel']=[r['condition'] for r in results]
        aggregate['decoded_quality_ok']=bool(measurements) and all(
            r.get('decoded_d1_mse',float('inf'))<=r.get('baseline_decoded_d1_mse',float('-inf'))
            for r in measurements)
        if getattr(args,'conditional_rd_mode','legacy')!='legacy':
            aggregate['decoded_quality_ok']=aggregate['decoded_quality_ok'] and all(
                r.get('decoded_d2_mse',float('inf'))<=r.get('baseline_decoded_d2_mse',float('-inf'))
                for r in measurements)
        if getattr(args,'conditional_rd_mode','legacy')=='rate_aux':
            # Rate+edit Geometry objective, not a same-setting hard PSNR gate.
            # Keep the independent quality diagnostic visible to the caller.
            aggregate['checkpoint_objective_eligible']=all(r.get('fixed_objective') is not None for r in results)
        return aggregate
    finally:
        set_condition(args,previous)
        args._autonomous_validation_measurements = measurements
        args._inside_condition_validation = False
        if getattr(args,'conditional_rd_mode','legacy')!='legacy':
            from .conditional_rd_objective import plot_trace
            plot_trace(args,episode)
