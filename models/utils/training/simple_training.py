"""Independent route-3 training loop. Routes 1/2 never enter this module."""
import csv
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np
import torch

from ..data.dataset import PlyDirDataset, collect_seq_dirs2
from .episode_frames import configure_fixed_episode_frames
from .compression_conditions import SPARSE_CONDITIONS, set_condition, condition
from .simple_codec_context import SimpleCodecContext
from .simple_policy_learning import SimplePolicyLearning
from .conditional_rd_objective import objective
from .quantization_reference import prepare_reference
from ..loss.exact_geometry_reference import GeometryReferenceCache
from ..cache.original_geometry_cache import OriginalGeometryCache

LEGACY_TRAINING_REVISION = 'joint_gaussian_fixed_score_unit_v3'
TRAINING_REVISION = 'categorical_quality_matched_rd_v4'
LOCAL_TRAINING_REVISION = 'local_stopped_ranking_v5'


def training_revision(model):
    if getattr(model,'local_policy',False):return LOCAL_TRAINING_REVISION
    if getattr(model,'amount_conditioned_where',False):return 'amount_conditioned_where_v6'
    return TRAINING_REVISION if model.categorical else LEGACY_TRAINING_REVISION


def reserved_evaluation_frame(path):
    """Published comparison frames are never training/model-selection data."""
    sequence = Path(path).parent.name.lower()
    numbers = re.findall(r'\d+', Path(path).stem)
    held = dict(longdress=1300, loot=1200, redandblack=1550, soldier=690,
                andrew=0, david=0, phil=139, sarah=23)
    return sequence in held and bool(numbers) and int(numbers[-1])==held[sequence]


def training_manifest(args):
    from .train_runtime import _limit_training_seq_dirs
    datasets = args.train_all_dataset_names if args.train_all_datasets else [args.dataname]
    splits, validation, excluded = [], [], []
    for name in datasets:
        directories = _limit_training_seq_dirs(collect_seq_dirs2(args.input_dir, name), args, dataset_name=name)
        for directory in directories:
            data = PlyDirDataset(args, directory)
            boundary = int(args.train_frames_per_sequence)
            if boundary<=0:
                raise ValueError('Route 3 requires an explicit positive train_frames_per_sequence split')
            excluded.extend(p for p in data.all_files if reserved_evaluation_frame(p))
            train = [p for p in data.all_files[:boundary] if not reserved_evaluation_frame(p)]
            valid = [p for p in data.all_files[boundary:] if not reserved_evaluation_frame(p)]
            view = SimpleNamespace(all_files=train, files=train, training_dataset_name=name)
            if train:
                splits.append((directory, view))
            validation.append(valid)
    if int(args.train_fixed_episode_frames)>0:
        splits, manifest = configure_fixed_episode_frames(splits, args)
    else:
        for _, view in splits:
            view.files = view.files[:max(int(args.max_files), 1)]
        manifest = dict(diagnostic=True, sequences=[dict(sequence=s, files=v.files) for s,v in splits])
    frames = [(epoch+1, position+1, str(Path(p).resolve())) for epoch,(_,view) in enumerate(splits)
              for position,p in enumerate(view.files)]
    if not frames:
        raise ValueError('No route 3 training frames')
    count = max(int(args.train_full_cloud_val_frames), 0)
    held = []
    for depth in range(max([len(g) for g in validation]+[0])):
        for group in validation:
            if depth<len(group) and len(held)<count:
                held.append(str(Path(group[depth]).resolve()))
        if len(held)>=count:
            break
    if len(held)!=count:
        raise ValueError('Insufficient disjoint route 3 validation frames')
    train_paths = {f[2] for f in frames}
    if train_paths.intersection(held):
        raise ValueError('Route 3 validation leakage')
    return frames, held, dict(training=manifest, validation=held, reserved_paper_frames_excluded=excluded)


def public_args(args):
    kinds = (str, int, float, bool, list, tuple, type(None))
    return {k:v for k,v in vars(args).items() if not k.startswith('_') and isinstance(v, kinds)}


def save_checkpoint(path, model, learner, step, manifest, best_bd):
    from .conditional_progress import progress
    rd_state = getattr(progress(model.args), 'rd_objective', None)
    payload = dict(schema='simple_conditional_voxel_policy_v1', training_route=3,
        training_revision=training_revision(model),
        model_state_dict=model.state_dict(), args=public_args(model.args),
        training_state=learner.state_dict(), next_step=step, manifest=manifest, best_validation_bd=best_bd,
        rd_logging_state=None if rd_state is None else dict(cost_ema=rd_state.cost_ema, updates=rd_state.updates),
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    with Path(path).open('xb') as handle:
        torch.save(payload, handle)
    # Explicit inference artifact: no replay, optimizer, frame manifest or
    # training RNG is even deserialized by the evaluation process.
    from ..testing.simple_inference import POLICY_FIELDS,LEGACY_POLICY_DEFAULTS
    fields = (*POLICY_FIELDS, 'training_route', 'multi_condition_training', 'conditional_design',
              'conditional_validation_voxel_panel', 'conditional_voxel_sizes',
              'sparsepcgc_ckptdir', 'sparsepcgc_ckptdir_ae', 'sparsepcgc_ckptdir_sr')
    inference = dict(schema=payload['schema'], training_route=3, inference_only=True,
        args={name:getattr(model.args,name,LEGACY_POLICY_DEFAULTS[name]) if name in LEGACY_POLICY_DEFAULTS else getattr(model.args,name)
              for name in fields}, model_state_dict=model.state_dict())
    with Path(path).with_name('inference_'+Path(path).name).open('xb') as handle:
        torch.save(inference, handle)


def _append(path, record):
    from utils.bdrate.io import json_safe
    with Path(path).open('a') as handle:
        handle.write(json.dumps(json_safe(record), allow_nan=False)+'\n')


def _episode_summary(root, episode, rows, validation):
    record = dict(episode=episode, steps=len(rows),
        actual=float(np.mean([r['actual_percent'] for r in rows])),
        geometry=float(np.mean([r['geometry'] for r in rows])),
        objective=float(np.mean([r['objective']['cost'] for r in rows])),
        rd=float(np.mean([r['objective']['rd_loss'] for r in rows])),
        step_seconds=float(np.mean([r['seconds']['total'] for r in rows])),
        **{op:float(np.mean([r['action']['executed_counts'][op]/r['input_voxels']*100. for r in rows]))
           for op in ('Add', 'Prune', 'Adjust')})
    conditions = {}
    for row in rows:
        c = row['condition']
        key = 'v%s_ae%d_sr%d'%(c['voxel_size'],c['scale_ae'],c['scale_sr'])
        conditions.setdefault(key, []).append(row)
    by_condition = {key:dict(steps=len(group),
        actual=float(np.mean([r['actual_percent'] for r in group])),
        geometry=float(np.mean([r['geometry'] for r in group])),
        rd=float(np.mean([r['objective']['rd_loss'] for r in group])),
        profitable_steps=sum(r['gradients']['profitable'] for r in group),
        actor_clip_rate=float(np.mean([r['gradients']['actor_clipped'] for r in group])),
        **{op:float(np.mean([r['action']['executed_counts'][op]/r['input_voxels']*100. for r in group]))
           for op in ('Add','Prune','Adjust')}) for key,group in conditions.items()}
    _append(root/'episodes.jsonl', dict(record, validation=validation, by_condition=by_condition))
    table = root/'episodes.csv'
    new = not table.exists()
    with table.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, list(record))
        if new:
            writer.writeheader()
        writer.writerow(record)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    all_rows = [json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
    for name, fields in [('compression', ['actual']), ('geometry', ['geometry']),
                         ('rd', ['rd']), ('point_edits', ['Add', 'Prune', 'Adjust'])]:
        fig, ax = plt.subplots(figsize=(8, 4))
        for field in fields:
            ax.plot([r['episode'] for r in all_rows], [r[field] for r in all_rows], label=field)
        ax.set_xlabel('Episode'); ax.set_ylabel('percent' if name in ('compression','point_edits') else name)
        ax.grid(); ax.legend(); fig.tight_layout(); fig.savefig(root/('epi_'+name+'.png')); plt.close(fig)


def run_simple_training(args, writer):
    from models.network import build_network
    from .simple_validation import validate
    root = Path(args.out_path)/'simple_route_v1'
    root.mkdir(parents=True, exist_ok=False)
    frames, validation, manifest = training_manifest(args)
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
    if not (args.simple_resume or args.more_training):
        from .simple_rd_learning import seed_training_references
        seed_training_references(args,[f[2] for f in frames],root)
    model = build_network(args, writer)
    if torch.cuda.is_available() and not args.cpu:
        model = model.cuda()
    learner = SimplePolicyLearning(model, args)
    start, best = 0, float('inf')
    resume = args.simple_resume or (args.ckpt if args.more_training else '')
    if resume:
        payload = torch.load(resume, map_location='cpu')
        if (payload.get('schema')!='simple_conditional_voxel_policy_v1' or payload.get('manifest')!=manifest
                or 'training_state' not in payload):
            raise ValueError('Resume requires a route 3 checkpoint with the same frame manifest')
        if payload.get('training_revision') != training_revision(model):
            raise ValueError('Resume training revision differs; earlier route-3 prototypes require a fresh training run')
        from ..testing.simple_inference import LEGACY_POLICY_DEFAULTS
        for name,default in LEGACY_POLICY_DEFAULTS.items():
            if payload['args'].get(name,default)!=getattr(args,name,default):
                raise ValueError('Resume policy configuration mismatch: '+name)
        if payload['args'].get('simple_objective','rate_aux')!=getattr(args,'simple_objective','rate_aux'):
            raise ValueError('Resume objective mismatch')
        for name in ('simple_hidden_dim', 'simple_candidate_limit', 'test_route_max_operation_ratio', 'seed',
                     'simple_amount_correlation', 'simple_initial_where_std', 'simple_initial_amount_std',
                     'simple_min_std', 'simple_broad_updates', 'simple_refine_updates',
                     'w_com', 'cp_lambda_geom', 'cp_tau_geom', 'conditional_rd_aux_weight', 'simple_score_unit'):
            if payload['args'].get(name, 0.)!=getattr(args, name):
                raise ValueError('Resume policy configuration mismatch: '+name)
        old_bank = Path(payload['args']['conditional_rd_curve_root'])
        new_bank = Path(args.conditional_rd_curve_root)
        if getattr(args, '_conditional_collect_training_curves', False) and old_bank.is_dir() and old_bank!=new_bank:
            import shutil
            shutil.copytree(old_bank, new_bank)
        model.load_state_dict(payload['model_state_dict'], strict=True)
        learner.load_state_dict(payload['training_state'])
        if payload.get('rd_logging_state'):
            from .conditional_progress import progress
            from .conditional_rd_objective import ConditionalRDObjective
            tracker = progress(args)
            tracker.rd_objective = ConditionalRDObjective()
            tracker.rd_objective.cost_ema = list(payload['rd_logging_state']['cost_ema'])
            tracker.rd_objective.updates = list(payload['rd_logging_state']['updates'])
        start, best = int(payload['next_step']), float(payload['best_validation_bd'])
        for pool in learner.replay:
            for row in pool:
                if row['curve'] and str(row['curve']).startswith(str(old_bank)):
                    from .simple_policy_learning import curve_stamp
                    fresh = curve_stamp(row['curve'])==row['stamp']
                    row['curve'] = str(new_bank/Path(row['curve']).name)
                    if fresh:
                        row['stamp'] = curve_stamp(row['curve'])
                    else:
                        row['invalidated_on_resume'] = True
        torch.set_rng_state(payload['torch_rng'])
        if payload['cuda_rng'] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload['cuda_rng'])
    (root/'effective_args.json').write_text(json.dumps(public_args(args), indent=2))
    writer.write('TrainingRoute: route=3, model='+type(model).__name__+', Actual=one condition/one executed Plan per Step')
    writer.write('SimpleNetwork: '+str(sum(p.numel() for p in model.parameters()))+' parameters; no legacy Network instantiated')
    if getattr(args,'simple_objective','rate_aux')=='matched_rd':
        writer.write('SimpleObjective: measured same-quality RD rate is primary; G penalty retained; unsupported RD ranges use explicitly logged quality-constrained fallback; raw Actual C is unchanged')
    else:
        writer.write('SimpleObjective: J=%g*C + %g*max(G-%g,0) + %g*RD; C=100*(B_MINE/B_GT-1); '
            'Actual score + profitable-training-action replay; Actor score unit=%g; no Surrogate instantiated' %
            (args.w_com,args.cp_lambda_geom,args.cp_tau_geom,args.conditional_rd_aux_weight,learner.score_unit))
    print('Route 3 outputs: '+str(root), flush=True)
    codec = SimpleCodecContext(args, writer)
    point_cache = OriginalGeometryCache(args.simple_cache_dir)
    references = GeometryReferenceCache(max_bytes=128*1024**2, max_entries=2)
    stop = int(args.episodes)*len(frames)
    if int(args.max_train_steps)>0:
        stop = min(stop, start+int(args.max_train_steps))
    episode_rows = []
    try:
        for step in range(start, stop):
            started = time.perf_counter()
            epoch, position, frame = frames[step % len(frames)]
            episode = step//len(frames)+1
            args._global_train_step = step
            c = (step % len(frames)+step//len(frames)) % 6
            sizes = args.conditional_voxel_sizes
            available = min(1+min(learner.updates)//args.conditional_voxel_expand_updates, len(sizes))
            voxel = sizes[learner.updates[c] % available]
            ae, sr = SPARSE_CONDITIONS[c]
            set_condition(args, dict(scale_ae=ae, scale_sr=sr, voxel_size=voxel))
            raw = point_cache.get(frame, loader=args.ply_loader)
            xyz = torch.from_numpy(raw.T.copy()).unsqueeze(0)
            loaded = time.perf_counter()
            codec.prepare(xyz, frame)
            baseline = codec.current_baseline
            observed = time.perf_counter()
            model.train()
            if next(model.parameters()).is_cuda:
                torch.cuda.reset_peak_memory_stats()
            edited = model(xyz, float(baseline['bit']), learner.updates[c])
            proposed = time.perf_counter()
            action = model.last_action
            # This reference uses the UNEDITED grid, not the edited output.
            input_grid = action['input_rows']
            prepare_reference(args, codec, raw, input_grid, baseline, training=True)
            reference = references.get(frame, lambda:raw)
            geometry = float(reference.measure(edited[0].T.numpy(), workers=2)['chamfer'])
            shaped = time.perf_counter()
            mine = codec.encode_edited(edited[0])
            encoded = time.perf_counter()
            actual = 100.*(float(mine['bit'])/float(baseline['bit'])-1.)
            if getattr(args,'simple_objective','rate_aux')=='matched_rd':
                from .simple_rd_learning import ensure_lower_reference,policy_objective
                preview=objective(args,baseline,mine,geometry,training=False)
                if ensure_lower_reference(args,codec,xyz,baseline,preview):
                    prepare_reference(args,codec,raw,input_grid,baseline,training=True)
                rd=policy_objective(args,objective(args,baseline,mine,geometry,training=True),baseline,mine)
            else:rd = objective(args, baseline, mine, geometry, training=True)
            gradients = learner.update(action, rd, actual, mine, baseline, frame)
            finished = time.perf_counter()
            row = dict(step=step, episode=episode, epoch=epoch, position=position, frame=frame,
                condition=condition(args), baseline_bits=float(baseline['bit']), mine_bits=float(mine['bit']),
                actual_percent=actual, geometry=geometry, objective=rd, input_points=len(raw), input_voxels=len(input_grid),
                baseline_stream_bits={k:baseline['sparsepcgc_'+k+'_bits'] for k in ('sopa_main','slne','wrapper')},
                mine_stream_bits={k:mine['sparsepcgc_'+k+'_bits'] for k in ('sopa_main','slne','wrapper')},
                mine_points=int(edited.shape[-1]), action=action['audit'],
                baseline_d1_mse=baseline['sparsepcgc_decoded_d1_mse'], mine_d1_mse=mine['sparsepcgc_decoded_d1_mse'],
                baseline_d2_mse=baseline['sparsepcgc_decoded_d2_mse'], mine_d2_mse=mine['sparsepcgc_decoded_d2_mse'],
                latent_mean=action['mean'].cpu().tolist(), latent_std=action['std'].cpu().tolist(),
                amount_mode=getattr(args,'simple_amount_mode','gaussian'),
                latent_semantics=('sampled Amount indices; Where location conditional on those Amounts' if getattr(model,'amount_conditioned_where',False)
                    else 'Amount indices; local Where ranking likelihood recorded separately' if getattr(model,'local_policy',False)
                    else 'Amount indices / Where coefficients' if model.categorical else 'Gaussian latent logits / Where coefficients'),
                gradients=gradients, condition_updates=list(learner.updates),
                codec_worker_launches=int(codec.encoder._worker_launch_count),
                seconds=dict(load=loaded-started, gt_native=observed-loaded, network=proposed-observed,
                    edit_geometry=shaped-proposed, actual=encoded-shaped, learning=finished-encoded, total=finished-started),
                gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20 if next(model.parameters()).is_cuda else 0.)
            _append(root/'steps.jsonl', row)
            episode_rows.append(row)
            text = 'Epi%d/Epo%d/Step%d:%.4fs | route=3 Actual=%+.6f%% G=%.6f' % (episode, epoch, position, finished-started, actual, geometry)
            writer.write(text); writer.flush(); print(text, flush=True)
            if (step+1) % len(frames)==0:
                result = None
                if validation and episode % args.conditional_validation_interval==0:
                    result = validate(model, args, codec, validation, root, episode, writer)
                    if result['mean_bd'] is not None and result['mean_bd']<best:
                        best = result['mean_bd']
                        save_checkpoint(root/('best_validation_epi_%04d.pth'%episode), model, learner, step+1, manifest, best)
                _episode_summary(root, episode, episode_rows, result)
                save_checkpoint(root/('episode_%04d.pth'%episode), model, learner, step+1, manifest, best)
                episode_rows = []
        save_checkpoint(root/('step_%08d.pth'%stop), model, learner, stop, manifest, best)
        (root/'completed.json').write_text(json.dumps(dict(next_step=stop, requested_steps=stop-start,
            long_term_performance_verified=False)))
        return best
    finally:
        codec.close()
