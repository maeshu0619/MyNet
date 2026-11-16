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
    return set_condition(args, dict(voxel_size=1., scale_ae=ae, scale_sr=sr))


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
    return baseline, mine, penalty


def record_step(args, model, loss, cache_key, geometry, writer):
    baseline, mine, penalty = prepare_quality_credit(args, loss, cache_key)
    debug = (model.last_actuator_voxel_state or {}).get('ana_den6_exact_residual_plan_debug', {})
    counts = debug.get('selected_counts', {})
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
    writer.write('CompressionConditionStep: '+json.dumps(result, ensure_ascii=False))
    path = Path(args.out_path)/'compression_conditions.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(result, ensure_ascii=False)+'\n')
    return result


def validate_all_conditions(validation, **kwargs):
    """Use the same fixed held-out frames and greedy policy for every setting."""
    args, writer = kwargs['args'], kwargs['writer']
    previous = condition(args)
    results, measurements = [], []
    args._inside_condition_validation = True
    try:
        for ae,sr in SPARSE_CONDITIONS:
            point = set_condition(args, dict(scale_ae=ae,scale_sr=sr,voxel_size=1.))
            result = validation(**kwargs)
            result['condition'] = point
            results.append(result)
            measurements.extend(getattr(args,'_autonomous_validation_measurements',[]))
            writer.write('CompressionConditionValidation: '+json.dumps(result))
        fields = ('value','geometry_value','fixed_objective')
        aggregate = {k:(sum(float(r[k]) for r in results)/len(results)
                        if all(r.get(k) is not None for r in results) else None) for k in fields}
        aggregate.update(count=sum(r['count'] for r in results), conditions=results,
                         sample_names=[n for r in results for n in r['sample_names']],
                         sample_signature=results[0].get('sample_signature',''),diagnostic_policy='conditional_network')
        return aggregate
    finally:
        set_condition(args,previous)
        args._autonomous_validation_measurements = measurements
        args._inside_condition_validation = False
