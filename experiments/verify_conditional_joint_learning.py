"""Isolated production training, source gradients and fixed codec validation.

Outputs and caches must be new. Snapshot import permits a genuine pre-edit
control without restoring or editing live source files. Gradient probes do
not update parameters; the normal production optimizer performs every update.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import faulthandler,signal
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1)
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--validate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--seed-cache", type=Path)
    parser.add_argument("--main-route", action="store_true")
    parser.add_argument(
        "--warm-start", type=Path, help="Read-only model-only warm start; optimizer is fresh"
    )
    parser.add_argument(
        "--episode-steps",
        type=int,
        default=0,
        help="Explicit short-episode lifecycle test; default keeps real 100-frame episodes",
    )
    parser.add_argument('--validation-only',action='store_true')
    parser.add_argument('--disable-patch',action='store_true')
    parser.add_argument('--fixed-frame-audit',action='store_true',
                        help='Same GT and reset model weights/RNG each step; gradient audit, not training')
    parser.add_argument('--rd-mode',choices=['legacy','constrained','rd','rate_aux'])
    parser.add_argument('--design',choices=['previous','recovered'])
    parser.add_argument('--curve-root',type=Path)
    parser.add_argument('--rd-aux-weight',type=float)
    parser.add_argument('--voxel-expand-updates',type=int)
    parser.add_argument('--condition-points-json',type=Path,help='Isolated fixed-condition gradient audit; does not alter the production curriculum')
    parser.add_argument('--split-rd-sources',action='store_true',help='Read-only gradient probes for edit Geometry and RD auxiliary separately')
    parser.add_argument('--joint-actor',action='store_true')
    parser.add_argument('--cv-alpha',type=float,default=0.)
    parser.add_argument('--save-step-state',action='store_true')
    parser.add_argument('--audit-frame-count',type=int,default=1)
    parser.add_argument('--trace-codec-inputs',action='store_true')
    parser.add_argument('--deterministic',action='store_true')
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=False)
    if options.source_root:
        from experiments.profile_conditional_speed import install_sources

        install_sources(options.source_root)
    if options.seed_cache:
        import shutil

        shutil.copytree(options.seed_cache, options.out / "cache")
    import torch
    import train as training
    from models.utils.training import optim_amp
    if options.trace_codec_inputs:
        import hashlib
        import numpy as np
        from models.utils.loss.actual_encoder import _SparsePCGCActualEncoder
        original_encode=_SparsePCGCActualEncoder.encode_bits
        def traced_encode(encoder,points):
            array=points.detach().float().cpu().numpy().reshape(3,-1).T.copy()
            canonical=np.unique(array,axis=0)
            record=dict(step=int(getattr(encoder.args,'_global_train_step',-1)),points=len(array),
                raw_sha=hashlib.sha256(array.tobytes()).hexdigest(),canonical_sha=hashlib.sha256(canonical.tobytes()).hexdigest(),
                codec=encoder._codec_cache_fingerprint())
            result=original_encode(encoder,points);record['bit']=result['bit']
            with (options.out/'codec_inputs.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            return result
        _SparsePCGCActualEncoder.encode_bits=traced_encode

    original_parse = training.parse_pugan_args

    def parse_with_integer_seed(*a, **kw):
        config = original_parse(*a, **kw)
        # The legacy CLI declares --seed as float. Keep the requested integer
        # seed in this experiment without changing the ordinary training route.
        config.seed = int(options.seed)
        if options.rd_mode is not None:config.conditional_rd_mode=options.rd_mode
        if options.joint_actor:config.conditional_joint_actor=True
        config.conditional_cv_alpha=options.cv_alpha
        return config

    training.parse_pugan_args = parse_with_integer_seed
    if options.condition_points_json:
        from models.utils.training import compression_conditions
        points=json.loads(options.condition_points_json.read_text())
        def audit_condition(args,step):
            result=compression_conditions.set_condition(args,points[int(step)%len(points)])
            args._conditional_selection_probability=1.
            args._conditional_importance_weight=1.
            return result
        compression_conditions.select_training_condition=audit_condition
    original_train = training.train
    original_adam = torch.optim.Adam.step
    roles = dict(
        condition=("compression_condition_adapter.",),
        add_where=("actuator.add_head.", "actuator.add_voxel_head."),
        prune_where=("actuator.drop_head.",),
        adjust_where=("actuator.move_voxel_head.",),
        add_amount=("actuator.add_amount_head.",),
        prune_amount=("actuator.drop_amount_head.",),
        adjust_amount=("actuator.move_amount_head.",),
        coarse_amount=("actuator.algorithmic_amount_selector_head.",),
        actor=("actuator.den6_candidate_actor.",),
        proposal=("actuator.den6_candidate_proposal.",),
        candidate_critic=("actuator.den6_candidate_critic.",),
        plan_critic=("actuator.den6_plan_critic.",),
        patch_encoder=("actuator.conditional_patch_policy.encoder.",),
        patch_where=("actuator.conditional_patch_policy.where.",),
        patch_amount=(
            "actuator.conditional_patch_policy.amount.",
            "actuator.conditional_patch_policy.region_amount.",
        ),
        patch_occupancy=("actuator.conditional_patch_policy.occupancy.",),
        joint_actor=("actuator.conditional_joint_actor.",),
        joint_region_encoder=("actuator.conditional_joint_actor.region_encoder.",),
        joint_where=("actuator.conditional_joint_actor.region_where.","actuator.conditional_joint_actor.region_state.","actuator.conditional_joint_actor.site_where."),
        joint_amount=("actuator.conditional_joint_actor.amount.","actuator.conditional_joint_actor.single_amount."),
        joint_type=("actuator.conditional_joint_actor.arbitration.","actuator.conditional_joint_actor.direction."),
        joint_allocation=("actuator.conditional_joint_actor.allocation.",),
        joint_reference=("actuator.conditional_joint_actor.reference_level.",),
        condition_where=("actuator.conditional_where_adapter.",),
        condition_amount=("actuator.conditional_amount_adapter.",),
        feature_adapter=("point_transformer_feature_adapter.",),
    )

    def norm(parameters):
        squared = sum(
            float(p.grad.detach().double().square().sum()) for p in parameters if p.grad is not None
        )
        count = sum(p.numel() for p in parameters)
        return dict(l2=math.sqrt(squared), rms=math.sqrt(squared / max(count, 1)), parameters=count)

    def run(model, args, loss, writer, plot, notifier=None):
        if options.warm_start:
            import hashlib

            payload = torch.load(options.warm_start, map_location="cpu")
            saved = payload.get("model_state_dict", payload)
            current = model.state_dict()
            incompatible = [
                key
                for key, value in saved.items()
                if key not in current or current[key].shape != value.shape
            ]
            allowed = (
                "conditional_plan_value.",
                "actuator.conditional_",
                "actuator.den6_candidate_actor.conditional_exploration_offset_",
            )
            missing = [key for key in current if key not in saved and not key.startswith(allowed)]
            if incompatible or missing:
                raise ValueError("Warm start incompatible: " + repr((incompatible, missing)))
            model.load_state_dict(saved, strict=False)
            (options.out / "warm_start_audit.json").write_text(
                json.dumps(
                    dict(
                        path=str(options.warm_start),
                        sha256=hashlib.sha256(options.warm_start.read_bytes()).hexdigest(),
                        unchanged_original=True,
                        loaded_keys=len(saved),
                        new_keys=[k for k in current if k not in saved],
                        optimizer_resume=False,
                    ),
                    indent=2,
                )
            )
        frozen_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()} if options.fixed_frame_audit else None
        if options.fixed_frame_audit:
            window=training.apply_epoch_file_window
            def repeat_frame(*a,**kw):
                dataset=window(*a,**kw)
                original=list(dataset.files)
                dataset.files=[original[min((i//6)%max(options.audit_frame_count,1),len(original)-1)] for i in range(len(original))]
                return dataset
            training.apply_epoch_file_window=repeat_frame
            forward=model.forward
            def fixed_forward(*a,**kw):
                torch.manual_seed(options.seed)
                current=int(args._global_train_step);args._global_train_step=0
                try:return forward(*a,**kw)
                finally:args._global_train_step=current
            model.forward=fixed_forward
        selected = {
            role: [
                p for n, p in model.named_parameters() if n.startswith(prefixes) and p.requires_grad
            ]
            for role, prefixes in roles.items()
        }
        if options.fixed_frame_audit:
            selected['actor_shared']=[p for n,p in model.named_parameters()
                if n.startswith('actuator.den6_candidate_actor.')
                and 'conditional_exploration_offset_' not in n and p.requires_grad]
        sources, stages, vectors = {}, {}, {}
        policy = model.discrete_policy_loss

        def observe_policy(*a, **kw):
            result = policy(*a, **kw)
            source_losses=dict(getattr(model, "_den6_policy_source_losses", {}))
            rd=getattr(args,'_conditional_rd_result',None)
            if options.split_rd_sources and rd and rd['mode']=='rate_aux':
                lp=model.last_actuator_voxel_state['ana_den6_exact_residual_plan_debug']['_joint_policy_log_prob']
                coefficient=max(float(args.heuristic_guidance_online_policy_weight),0.)/max(float(args.heuristic_guidance_online_policy_backward_scale),1.)
                source_losses['edit_geometry_only']=coefficient*rd['geometry_cost']*lp
                source_losses['rd_auxiliary']=coefficient*float(args.conditional_rd_aux_weight)*rd['rd_loss']*lp
            for source, objective in source_losses.items():
                if not torch.is_tensor(objective) or not objective.requires_grad:
                    continue
                model.zero_grad(set_to_none=True)
                objective.backward(retain_graph=True)
                sources[source] = {role: norm(params) for role, params in selected.items()}
                vectors[source] = {
                    role: torch.cat(
                        [
                            (p.grad.detach() if p.grad is not None else torch.zeros_like(p))
                            .flatten()
                            .cpu()
                            for p in params
                        ]
                    )
                    if params
                    else torch.empty(0)
                    for role, params in selected.items()
                }
                model.zero_grad(set_to_none=True)
            if options.fixed_frame_audit:
                torch.save(vectors,options.out/('source_vectors_%02d.pth'%int(args._global_train_step)))
            return result

        model.discrete_policy_loss = observe_policy
        original_capture = training.capture_joint_policy_gradients
        original_restore = training.restore_joint_policy_gradients
        original_clip = training.clip_model_gradients

        def capture(*a, **kw):
            result = original_capture(*a, **kw)
            # Production clears .grad before returning its saved snapshot.
            # Measure that snapshot, never the cleared Parameter.grad fields.
            saved = {id(p): g for p, g in result}
            stages["captured_actual"] = {}
            for role, params in selected.items():
                square = sum(
                    float(saved[id(p)].double().square().sum())
                    for p in params
                    if saved.get(id(p)) is not None
                )
                count = sum(p.numel() for p in params)
                stages["captured_actual"][role] = dict(
                    l2=math.sqrt(square), rms=math.sqrt(square / max(count, 1)), parameters=count
                )
            return result

        def restore(*a, **kw):
            stages["backward_before_replacement"] = {
                role: norm(params) for role, params in selected.items()
            }
            result = original_restore(*a, **kw)
            stages["after_replacement"] = {role: norm(params) for role, params in selected.items()}
            return result

        def clip(*a, **kw):
            stages["before_clip"] = {role: norm(params) for role, params in selected.items()}
            result = original_clip(*a, **kw)
            stages["clip_report"] = result
            return result

        training.capture_joint_policy_gradients = capture
        training.restore_joint_policy_gradients = restore
        training.clip_model_gradients = clip
        ids = {id(p) for values in selected.values() for p in values}

        def step(optimizer, *a, **kw):
            if not any(id(p) in ids for group in optimizer.param_groups for p in group["params"]):
                return original_adam(optimizer, *a, **kw)
            before = {
                role: [p.detach().clone() for p in params] for role, params in selected.items()
            }
            record = dict(
                step=int(args._global_train_step),
                actual_sources=dict(sources),
                stages=dict(stages),
                modules={},
            )
            record["source_cosines"] = {}
            compression = vectors.get("actual_compression_policy", {})
            for source, values in vectors.items():
                if source == "actual_compression_policy":
                    continue
                cosines = {}
                for role, vector in values.items():
                    reference = compression.get(role, torch.empty(0))
                    denominator = vector.norm() * reference.norm()
                    cosines[role] = (
                        float(torch.dot(vector, reference) / denominator)
                        if denominator > 0
                        else None
                    )
                record["source_cosines"][source] = cosines
            for role, params in selected.items():
                record["modules"][role] = dict(clipped=norm(params))
            result = original_adam(optimizer, *a, **kw)
            if options.save_step_state:
                torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    gradients={k:p.grad.detach().cpu() for k,p in model.named_parameters() if p.grad is not None},
                    optimizer=optimizer.state_dict()),options.out/('step_%04d.pth'%int(args._global_train_step)))
            for role, params in selected.items():
                change = math.sqrt(
                    sum(
                        float((p.detach() - q).double().square().sum())
                        for p, q in zip(params, before[role])
                    )
                )
                size = math.sqrt(sum(float(q.double().square().sum()) for q in before[role]))
                record["modules"][role].update(
                    update_l2=change, relative_update=change / size if size else None
                )
            state = model.last_actuator_voxel_state or {}
            debug = state.get("ana_den6_exact_residual_plan_debug", {})
            record["patch"] = debug.get("conditional_patch", debug.get("conditional_patch_policy"))
            record["selected_counts"] = debug.get("selected_counts")
            record["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
            with (options.out / "gradients.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            if frozen_weights is not None:
                model.load_state_dict(frozen_weights,strict=True)
            return result

        torch.optim.Adam.step = step
        started = time.perf_counter()
        try:
            if options.validation_only:
                if hasattr(loss,'bind_conditional_value') and args.multi_condition_training:
                    loss.bind_conditional_value(model)
                args._fixed_episode_steps=int(args.train_fixed_episode_frames)
                result=None
            else:
                result = original_train(model, args, loss, writer, plot, notifier=notifier)
            # Use the established evaluation checkpoint format, with isolated
            # runtime and regression sidecars; no original checkpoint is touched.
            checkpoint = options.out / "experimental_model.pth"
            torch.save(dict(model_state_dict=model.state_dict(), args=vars(args)), checkpoint)
            torch.save(
                model.actor_critic_runtime_state_dict(),
                str(checkpoint) + ".actor_critic_runtime.pth",
            )
            if hasattr(loss, "conditional_value_trainer"):
                trainer = loss.conditional_value_trainer
                torch.save(
                    dict(
                        model=trainer.model.state_dict(),
                        optimizer=trainer.optimizer.state_dict(),
                        trainer=trainer.state_dict(),
                    ),
                    options.out / "value_regression.pth",
                )
                (options.out / "value_metrics.json").write_text(
                    json.dumps(trainer.metrics(), indent=2)
                )
            restored = torch.load(checkpoint, map_location="cpu")
            model.load_state_dict(restored["model_state_dict"], strict=True)
            if options.validate:
                from models.utils.training import train_runtime as runtime

                args.train_full_cloud_val_frames = options.validate
                directories = runtime._limit_training_seq_dirs(
                    runtime.collect_seq_dirs2(args.input_dir, dataset_name=args.dataname), args
                )
                datasets = [(d, runtime.PlyDirDataset(args, d)) for d in directories]
                # Exactly the same sequence-balanced files for both versions.
                boundary = int(args.train_frames_per_sequence)
                groups = [
                    [(dataset, str(Path(p).resolve())) for p in dataset.all_files[boundary:]]
                    for _, dataset in datasets
                ]
                records = [
                    group[depth]
                    for depth in range(options.validate)
                    for group in groups
                    if depth < len(group)
                ][: options.validate]
                args._fixed_full_cloud_validation_records = tuple(records)
                args._fixed_full_cloud_validation_train_paths = tuple(
                    str(Path(p).resolve())
                    for _, dataset in datasets
                    for p in dataset.all_files[:boundary]
                )
                validation = runtime.run_episode_full_cloud_validation(
                    model=model,
                    args=args,
                    loss=loss,
                    writer=writer,
                    seq_datasets=datasets,
                    episode=0,
                    global_step=options.steps,
                    use_cuda=not args.cpu,
                    use_amp=False,
                    amp_dtype=torch.float16,
                )
                (options.out / "fixed_validation.json").write_text(json.dumps(validation, indent=2))
                (options.out / "validation_measurements.json").write_text(
                    json.dumps(getattr(args, "_autonomous_validation_measurements", []), indent=2)
                )
            (options.out / "completed.json").write_text(
                json.dumps(
                    dict(
                        steps=(len((options.out / "gradients.jsonl").read_text().splitlines())
                               if (options.out/'gradients.jsonl').exists() else 0),
                        requested_step_limit=options.steps,
                        elapsed_seconds=time.perf_counter() - started,
                        seed=options.seed,
                        frozen_frame_and_weights=bool(options.fixed_frame_audit),
                        source_root=str(options.source_root),
                        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                    )
                )
            )
            return result
        finally:
            torch.optim.Adam.step = original_adam
            training.capture_joint_policy_gradients = original_capture
            training.restore_joint_policy_gradients = original_restore
            training.clip_model_gradients = original_clip

    training.train = run
    argv = [
        "train.py",
        "--test_route",
        str(not options.main_route),
        "--dataname",
        "8i",
        "--seed",
        str(options.seed),
        "--max_train_steps",
        str(options.steps),
        "--log_root",
        str(options.out / "log"),
        "--out_path",
        str(options.out / "checkpoints"),
        "--surrogate_pretrained_root",
        str(options.out / "surrogate_registry"),
        "--mail_notify",
        "false",
    ]
    if options.disable_patch:argv += ['--conditional_patch_enabled','false']
    if options.deterministic:argv+=['--deterministic','true','--use_tf32','false']
    if not options.source_root:
        if options.design is not None:argv+=['--conditional_design',options.design]
        if options.curve_root is not None:argv+=['--conditional_rd_curve_root',str(options.curve_root)]
        if options.rd_aux_weight is not None:argv+=['--conditional_rd_aux_weight',str(options.rd_aux_weight)]
        if options.voxel_expand_updates is not None:argv+=['--conditional_voxel_expand_updates',str(options.voxel_expand_updates)]
        if options.rd_mode is not None:argv+=['--conditional_rd_mode',options.rd_mode]
        if options.joint_actor:argv+=['--conditional_joint_actor','true']
        if options.cv_alpha:argv+=['--conditional_cv_alpha',str(options.cv_alpha)]
    if options.episode_steps:
        argv += [
            "--train_fixed_episode_frames",
            str(options.episode_steps),
            "--episodes",
            "1",
            "--train_until_converged",
            "false",
            "--train_full_cloud_val_frames",
            "4",
        ]
    for flag, folder in [
        ("point_transformer_feature_disk_cache_dir", "features"),
        ("sparsepcgc_actual_gt_disk_cache_dir", "actual_gt"),
        ("exact_teacher_cache_root", "exact"),
        ("heuristic_guidance_online_cache_dir", "online"),
        ("heuristic_guidance_tensor_disk_cache_dir", "tensors"),
        ("structure_fixed_disk_cache_dir", "structure"),
        ("surrogate_pretrain_cache_dir", "surrogate"),
        ("sparsepcgc_tmp_dir", "tmp"),
    ]:
        argv += ["--" + flag, str(options.out / "cache" / folder)]
    (options.out / "command.json").write_text(json.dumps(argv, indent=2))
    sys.argv = argv
    os.chdir(ROOT)
    training.main()


if __name__ == "__main__":
    main()
