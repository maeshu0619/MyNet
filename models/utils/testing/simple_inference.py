"""Route 3 deterministic inference, shared with test.py and BD-rate worker."""
import csv
from pathlib import Path
import time
import torch


POLICY_FIELDS = ('simple_hidden_dim', 'simple_candidate_limit', 'simple_candidate_layout','test_route_max_operation_ratio',
                 'seed', 'simple_initial_where_std', 'simple_initial_amount_std',
                 'simple_min_std', 'simple_broad_updates', 'simple_refine_updates', 'simple_amount_correlation',
                 'simple_amount_mode','simple_amount_bins','simple_amount_exploration','simple_amount_exploration_floor','simple_where_transform','simple_where_prior','simple_quality_features','simple_where_mode','simple_amount_conditioned_where')

LEGACY_POLICY_DEFAULTS=dict(simple_amount_conditioned_where=False,simple_where_mode='coefficients',simple_candidate_layout='uniform',simple_amount_mode='gaussian',
    simple_amount_bins=[0.,.00005,.0001,.0002,.0005,.001,.002,.003,.004,.006,.01,.02,.03],
    simple_amount_exploration=.15,simple_amount_exploration_floor=.005,simple_where_transform='tanh',simple_where_prior='neutral',simple_quality_features='none')


def load_simple_model(args, writer=None):
    from models.network import build_network
    payload = torch.load(args.ckpt, map_location='cpu')
    if payload.get('schema') != 'simple_conditional_voxel_policy_v1':
        raise ValueError('Route 3 needs a route-3 checkpoint; route-1/2 weights have a different architecture')
    for name in POLICY_FIELDS:
        if name in LEGACY_POLICY_DEFAULTS:
            setattr(args,name,payload['args'].get(name,LEGACY_POLICY_DEFAULTS[name]))
            continue
        # Earlier experimental exports used independent Amount exploration.
        setattr(args, name, payload['args'].get(name, 0.) if name=='simple_amount_correlation' else payload['args'][name])
    model = build_network(args, writer)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    if torch.cuda.is_available() and not args.cpu:
        model = model.cuda()
    model.eval()
    return model


def run_simple_inference(model, args, writer, save_output):
    from ..data.dataset import PlyDirDataset
    from ..cache.original_geometry_cache import OriginalGeometryCache
    from ..training.simple_codec_context import SimpleCodecContext
    args.trainORtest = 'test'
    model.eval()
    data = PlyDirDataset(args, args.input_dir_test)
    count = min(len(data.files), args.max_test_samples) if args.max_test_samples>0 else len(data.files)
    output = Path(args.output_log)
    output.parent.mkdir(parents=True, exist_ok=True)
    codec = SimpleCodecContext(args, writer)
    point_cache = OriginalGeometryCache(args.simple_cache_dir)
    fields = ('sample_id', 'step', 'input_path', 'output_path', 'inference_mode', 'input_points', 'input_voxels',
        'output_points', 'add_points', 'delete_points', 'adjust_points', 'model_forward_total_time',
        'native_context_seconds', 'total_inference_time')
    try:
        with output.open('x', newline='') as handle:
            table = csv.DictWriter(handle, fields)
            table.writeheader()
            for i, file in enumerate(data.files[:count]):
                started = time.perf_counter()
                frame = str(Path(file).resolve())
                raw = point_cache.get(frame, loader=args.ply_loader)
                xyz = torch.from_numpy(raw.T.copy()).unsqueeze(0)
                codec.prepare(xyz, frame)
                prepared = time.perf_counter()
                with torch.inference_mode():
                    edited = model(xyz, float(codec.current_baseline['bit']))
                forward = time.perf_counter()
                path = save_output(args, i, frame, edited)
                audit = model.last_action['audit']
                row = dict(sample_id=i, step=i+1, input_path=frame, output_path=str(path),
                    inference_mode='simple_full_cloud', input_points=len(raw), input_voxels=len(model.last_action['input_rows']),
                    output_points=int(edited.shape[-1]), add_points=audit['executed_counts']['Add'],
                    delete_points=audit['executed_counts']['Prune'], adjust_points=audit['executed_counts']['Adjust'],
                    model_forward_total_time=forward-prepared, native_context_seconds=prepared-started,
                    total_inference_time=time.perf_counter()-started)
                table.writerow(row); handle.flush()
                writer.write('SimpleInference: '+str(row))
                print('Route 3 inference %d/%d: %.3fs, saved=%s'%(i+1, count, row['total_inference_time'], path), flush=True)
    finally:
        codec.close()
