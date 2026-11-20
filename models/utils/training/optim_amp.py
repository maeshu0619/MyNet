# models/utils/training/optim_amp.py

import torch
import torch.optim as optim

from models.utils.data.dataset import clear_ply_cache
from models.utils.training.utils import (
    resolve_amp_dtype,
    use_memory_safe_loader_workers,
)


def split_trainable_params(model, args):
    # 通常はencoderを固定する。Single-Plan Stage 1だけは明示設定に従って含める。
    exclude_encoder = bool(getattr(args, "encoder_0grad", True))
    if args.deform:
        deform_params = [
            p for n, p in model.named_parameters()
            if (("disp_module" in n) or ("actuator" in n)) and p.requires_grad
        ]
        other_params = [
            p for n, p in model.named_parameters()
            if ("disp_module" not in n)
            and ("actuator" not in n)
            and (("encoder" not in n) or not exclude_encoder)
            and p.requires_grad
        ]
    else:
        deform_params = []
        other_params = [
            p for n, p in model.named_parameters()
            if (("encoder" not in n) or not exclude_encoder) and p.requires_grad
        ]

    return other_params, deform_params


def build_optimizer_and_scheduler(model, args, writer):
    other_params, deform_params = split_trainable_params(model, args)

    # K-policyは巨大な離散空間を探索するActorと、毎StepのActualへ素早く
    # 追従すべきCriticで適切な学習速度が異なるため、LR groupを分離する。
    named_trainable = {
        name: parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    k_critic_names = {
        name for name in named_trainable
        if "network_k_proposal_policy." in name
        and any(token in name for token in (
            ".critic.", ".critic_gain_head.", ".critic_geometry_head.",
            ".critic_interaction_head.", ".critic_uncertainty_head.",
        ))
    }
    k_actor_names = {
        name for name in named_trainable
        if "network_k_proposal_policy." in name and name not in k_critic_names
    }
    k_actor_params = [named_trainable[name] for name in sorted(k_actor_names)]
    k_critic_params = [named_trainable[name] for name in sorted(k_critic_names)]
    k_param_ids = {id(parameter) for parameter in (*k_actor_params, *k_critic_params)}
    other_params = [parameter for parameter in other_params if id(parameter) not in k_param_ids]
    deform_params = [parameter for parameter in deform_params if id(parameter) not in k_param_ids]

    # Exact-online hard decision heads were previously in the 1e-3 main
    # group.  One optimizer step expanded Add raw-score std 0.129->0.696 and
    # the legacy Amount selector eventually grew 4.85->98.7 in norm.  Use
    # constant (non-Episode-scheduled) LR groups; Amount receives the smaller
    # rate because its measured pre-clip gradient was orders of magnitude
    # larger than candidate Where.
    online_mode = (
        str(getattr(args, "heuristic_guidance_mode", "")).strip().lower()
        == "ana_den6_online"
    )
    online_amount_tokens = (
        "actuator.drop_amount_head.",
        "actuator.add_amount_head.",
        "actuator.move_amount_head.",
        "actuator.algorithmic_amount_selector_head.",
        "actuator.algorithmic_amount_residual_head.",
    )
    online_decision_tokens = (
        "actuator.drop_head.",
        "actuator.add_head.",
        "actuator.add_voxel_head.",
        "actuator.subtree_move_source_head.",
        "actuator.move_voxel_head.",
        "actuator.operation_gate_head.",
        "actuator.den6_candidate_actor.",
        "actuator.den6_candidate_proposal.",
    )
    online_critic_tokens = (
        "actuator.den6_candidate_critic.",
        "actuator.den6_candidate_proxy_critic.",
        "actuator.den6_plan_critic.",
    )
    if bool(getattr(args,'multi_condition_training',False)):
        online_decision_tokens+=('actuator.conditional_patch_policy.','actuator.conditional_where_adapter.')
        online_decision_tokens+=('actuator.conditional_joint_actor.',)
        online_amount_tokens+=('actuator.conditional_amount_adapter.',)
    from models.utils.pointcloud.geometry_octree import is_geometry_octree
    if is_geometry_octree(args) and getattr(args, 'geometry_octree_joint_policy', True):
        online_decision_tokens += ('actuator.geometry_joint_context.',)
    online_amount_names = {
        name for name in named_trainable
        if online_mode and any(token in name for token in online_amount_tokens)
    }
    online_decision_names = {
        name for name in named_trainable
        if online_mode and any(token in name for token in online_decision_tokens)
    }
    online_critic_names = {
        name for name in named_trainable
        if online_mode and any(token in name for token in online_critic_tokens)
    }
    online_amount_params = [
        named_trainable[name] for name in sorted(online_amount_names)
    ]
    online_decision_params = [
        named_trainable[name] for name in sorted(online_decision_names)
    ]
    online_critic_params = [
        named_trainable[name] for name in sorted(online_critic_names)
    ]
    online_param_ids = {
        id(parameter)
        for parameter in (
            *online_amount_params, *online_decision_params, *online_critic_params
        )
    }
    other_params = [
        parameter for parameter in other_params
        if id(parameter) not in online_param_ids
    ]
    deform_params = [
        parameter for parameter in deform_params
        if id(parameter) not in online_param_ids
    ]

    point_feature_names = {
        name for name in named_trainable
        if name.startswith("point_transformer_feature_adapter.")
        or name == "point_transformer_feature_gate"
    }
    point_feature_params = [
        named_trainable[name] for name in sorted(point_feature_names)
    ]
    point_feature_param_ids = {id(parameter) for parameter in point_feature_params}
    other_params = [
        parameter for parameter in other_params
        if id(parameter) not in point_feature_param_ids
    ]
    deform_params = [
        parameter for parameter in deform_params
        if id(parameter) not in point_feature_param_ids
    ]

    single_names = {
        name for name in named_trainable
        if "single_plan_student." in name
    }
    single_params = [named_trainable[name] for name in sorted(single_names)]
    single_param_ids = {id(parameter) for parameter in single_params}
    other_params = [parameter for parameter in other_params if id(parameter) not in single_param_ids]
    deform_params = [parameter for parameter in deform_params if id(parameter) not in single_param_ids]
    separate_emulator = (
        str(getattr(args, "heuristic_guidance_mode", "")).strip().lower()
        == "ana_den6_online"
        and bool(getattr(args, "single_plan_shadow_distillation", True))
    )

    num_enc_trainable = sum(p.requires_grad for p in model.encoder.parameters())
    writer.write(
        f"Trainable encoder params: {num_enc_trainable} "
        f"(expected={'0' if bool(getattr(args, 'encoder_0grad', True)) else '>0'})"
    )
    adapter = getattr(model, "point_transformer_feature_adapter", None)
    adapter_params = (
        sum(parameter.numel() for parameter in adapter.parameters() if parameter.requires_grad)
        if adapter is not None else 0
    )
    gate = getattr(model, "point_transformer_feature_gate", None)
    gate_params = int(gate.numel()) if gate is not None and gate.requires_grad else 0
    writer.write(
        "PointTransformerFeatureLearning: frozen_encoder_params={}, "
        "trainable_adapter_params={}, trainable_gate_params={}".format(
            int(num_enc_trainable), int(adapter_params), int(gate_params)
        )
    )

    assert args.optim in ["adam", "sgd"]

    conditional_groups=[]
    if bool(getattr(args,'multi_condition_training',False)):
        base=model.module if hasattr(model,'module') else model
        for role,scale in (('where',.1),('amount',.01)):
            for c,p in enumerate(getattr(base.actuator,'conditional_'+role+'_adapter')):
                conditional_groups.append(dict(params=[p],name=f'conditional_{role}_c{c}',lr=float(args.lr)*scale))
        excluded={id(p) for g in conditional_groups for p in g['params']}
        other_params=[p for p in other_params if id(p) not in excluded]
        online_decision_params=[p for p in online_decision_params if id(p) not in excluded]
        online_amount_params=[p for p in online_amount_params if id(p) not in excluded]
    if args.optim == "adam":
        groups = [
            {"params": other_params, "name": "main"},
            {"params": deform_params, "lr": args.lr * 0.1, "name": "deform"},
        ]
        if k_actor_params:
            groups.append({
                "params": k_actor_params,
                "lr": args.lr * float(getattr(args, "network_k_actor_lr_scale", 0.1)),
                "name": "network_k_actor",
            })
        if k_critic_params:
            groups.append({
                "params": k_critic_params,
                "lr": args.lr * float(getattr(args, "network_k_critic_lr_scale", 1.0)),
                "name": "network_k_critic",
            })
        if single_params and not separate_emulator:
            groups.append({
                "params": single_params,
                "lr": args.lr * float(getattr(args, "single_plan_student_lr_scale", 1.0)),
                "name": "single_plan_student",
            })
        if point_feature_params:
            groups.append({
                "params": point_feature_params,
                "lr": args.lr * float(getattr(args, "point_transformer_feature_lr_scale", 0.1)),
                "name": "point_transformer_feature",
            })
        if online_decision_params:
            groups.append({
                "params": online_decision_params,
                "lr": args.lr * float(getattr(
                    args, "heuristic_guidance_online_decision_lr_scale", 0.1
                )),
                "name": "den6_online_decision",
            })
        if online_amount_params:
            groups.append({
                "params": online_amount_params,
                "lr": args.lr * float(getattr(
                    args, "heuristic_guidance_online_amount_lr_scale", 0.01
                )),
                "name": "den6_online_amount",
            })
        if online_critic_params:
            groups.append({
                "params": online_critic_params,
                "lr": args.lr * float(getattr(
                    args, "heuristic_guidance_online_critic_lr_scale", 0.10
                )),
                "name": "den6_online_critic",
            })
        optimizer = optim.Adam(groups, lr=args.lr, weight_decay=args.weight_decay)
    else:
        args.lr = args.lr * 100
        groups = [
            {"params": other_params, "name": "main"},
            {"params": deform_params, "lr": args.lr * 0.1, "name": "deform"},
        ]
        if k_actor_params:
            groups.append({
                "params": k_actor_params,
                "lr": args.lr * float(getattr(args, "network_k_actor_lr_scale", 0.1)),
                "name": "network_k_actor",
            })
        if k_critic_params:
            groups.append({
                "params": k_critic_params,
                "lr": args.lr * float(getattr(args, "network_k_critic_lr_scale", 1.0)),
                "name": "network_k_critic",
            })
        if single_params and not separate_emulator:
            groups.append({
                "params": single_params,
                "lr": args.lr * float(getattr(args, "single_plan_student_lr_scale", 1.0)),
                "name": "single_plan_student",
            })
        if point_feature_params:
            groups.append({
                "params": point_feature_params,
                "lr": args.lr * float(getattr(args, "point_transformer_feature_lr_scale", 0.1)),
                "name": "point_transformer_feature",
            })
        if online_decision_params:
            groups.append({
                "params": online_decision_params,
                "lr": args.lr * float(getattr(
                    args, "heuristic_guidance_online_decision_lr_scale", 0.1
                )),
                "name": "den6_online_decision",
            })
        if online_amount_params:
            groups.append({
                "params": online_amount_params,
                "lr": args.lr * float(getattr(
                    args, "heuristic_guidance_online_amount_lr_scale", 0.01
                )),
                "name": "den6_online_amount",
            })
        if online_critic_params:
            groups.append({
                "params": online_critic_params,
                "lr": args.lr * float(getattr(
                    args, "heuristic_guidance_online_critic_lr_scale", 0.10
                )),
                "name": "den6_online_critic",
            })
        optimizer = optim.SGD(
            groups,
            lr=args.lr,
        )

    for group in conditional_groups:optimizer.add_param_group(group)
    if str(getattr(args, "lr_scheduler_mode", "step")).strip().lower() == "plateau":
        scheduler_steplr = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(args.gamma),
            patience=max(int(getattr(args, "lr_plateau_patience", 60)) - 1, 0),
            threshold=max(float(getattr(args, "lr_plateau_min_delta", 0.02)), 0.0),
            threshold_mode="abs",
            cooldown=max(int(getattr(args, "lr_plateau_cooldown", 15)), 0),
            min_lr=float(getattr(args, "min_main_lr", 1e-5)),
        )
    else:
        scheduler_steplr = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_decay_step,
            gamma=args.gamma,
        )

    writer.write(
        "OptimizerGroups: "
        + ", ".join(
            f"{group.get('name', 'unnamed')}[lr={float(group['lr']):.6g},params={len(group['params'])}]"
            for group in optimizer.param_groups
        )
    )

    return optimizer, scheduler_steplr


def build_emulator_optimizer_and_scheduler(model, args, writer):
    """Exact主経路と共有しないEmulator専用optimizerを作る。"""
    mode = str(getattr(args, "heuristic_guidance_mode", "")).strip().lower()
    if mode != "ana_den6_online" or not bool(
        getattr(args, "single_plan_shadow_distillation", True)
    ):
        return None, None
    base_model = model.module if hasattr(model, "module") else model
    emulator = getattr(base_model, "single_plan_student", None)
    if emulator is None:
        raise RuntimeError("Fast Heuristic Emulatorが初期化されていない")
    parameters = [parameter for parameter in emulator.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("Fast Heuristic Emulatorに学習可能parameterがない")
    lr = float(args.lr) * float(getattr(args, "single_plan_student_lr_scale", 1.0))
    if str(args.optim).strip().lower() == "adam":
        optimizer = optim.Adam(parameters, lr=lr, weight_decay=float(args.weight_decay))
    else:
        optimizer = optim.SGD(parameters, lr=lr)
    if str(getattr(args, "lr_scheduler_mode", "step")).strip().lower() == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(args.gamma),
            patience=max(int(getattr(args, "lr_plateau_patience", 60)) - 1, 0),
            threshold=max(float(getattr(args, "lr_plateau_min_delta", 0.02)), 0.0),
            threshold_mode="abs",
            cooldown=max(int(getattr(args, "lr_plateau_cooldown", 15)), 0),
            min_lr=float(getattr(args, "min_main_lr", 1e-5)),
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_decay_step,
            gamma=args.gamma,
        )
    writer.write(
        "FastHeuristicEmulatorOptimizer: "
        f"separate=True, lr={lr:.6g}, params={len(parameters)}"
    )
    return optimizer, scheduler


def setup_amp(model, args, writer):
    use_cuda = next(model.parameters()).is_cuda
    use_amp = bool(use_cuda and getattr(args, "use_amp", False))

    amp_dtype = resolve_amp_dtype(args, use_cuda) if use_amp else torch.float16
    amp_scaler_enabled = bool(use_amp and amp_dtype == torch.float16)

    scaler = torch.cuda.amp.GradScaler(
        enabled=amp_scaler_enabled,
        init_scale=float(getattr(args, "amp_init_scale", 1.0)),
    )

    amp_overflow_patience = max(
        int(getattr(args, "amp_overflow_patience", 2)),
        1,
    )

    writer.write(
        f"AMP: {'enabled' if use_amp else 'disabled'}"
        + (
            f" ({'bf16' if amp_dtype == torch.bfloat16 else 'fp16'})"
            if use_amp
            else ""
        )
    )

    return {
        "use_cuda": use_cuda,
        "use_amp": use_amp,
        "amp_dtype": amp_dtype,
        "amp_scaler_enabled": amp_scaler_enabled,
        "scaler": scaler,
        "amp_overflow_patience": amp_overflow_patience,
        "consecutive_amp_skips": 0,
    }


def clip_model_gradients(model, max_norm):
    """AMP/FP32の両経路で同じ勾配クリップを適用する。"""
    max_norm = max(float(max_norm), 0.0)
    from .sparsepcgc_autonomous_policy import autonomous_search_enabled
    base = model.module if hasattr(model, 'module') else model
    if (autonomous_search_enabled(getattr(base, 'args', None)) and max_norm > 0.
            and bool(getattr(base.args, 'repair_balance_operation_head_grads', True))):
        from .joint_voxel_policy import clip_joint_gradients
        return clip_joint_gradients(model, max_norm)
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    debug = {
        "train_grad_clip_max_norm": max_norm,
        "train_grad_clip_parameter_count": len(parameters),
        "train_grad_clip_applied": False,
        "train_grad_total_norm_before_clip": 0.0,
    }
    if max_norm <= 0.0 or not parameters:
        return debug
    total_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
    total_norm_value = float(total_norm.detach().float().cpu())
    debug["train_grad_total_norm_before_clip"] = total_norm_value
    debug["train_grad_clip_applied"] = bool(total_norm_value > max_norm)
    return debug


def build_loader_kwargs(args, model, writer, use_cuda):
    loader_num_workers = use_memory_safe_loader_workers(args, model, writer)

    loader_kwargs = dict(
        batch_size=1,
        shuffle=False,
        num_workers=loader_num_workers,
        pin_memory=bool(use_cuda and args.pin_memory),
    )

    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)

        if bool(getattr(args, "clear_main_ply_cache_for_workers", True)):
            clear_ply_cache()
            writer.write(
                "Main-process PLY cache was cleared before worker DataLoaders "
                "to avoid duplicated CPU memory."
            )

    return loader_kwargs
