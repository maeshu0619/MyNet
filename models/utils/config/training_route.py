"""Public route numbers with backwards-compatible Boolean spellings."""
import argparse


def parse_training_route(value):
    if isinstance(value, bool):
        return 2 if value else 1
    text = str(value).strip().lower()
    aliases = {'false': 1, 'no': 1, 'off': 1, '0': 1,
               'true': 2, 'yes': 2, 'on': 2, '1': 1, '2': 2, '3': 3}
    if text not in aliases:
        raise argparse.ArgumentTypeError('test_route must be 1, 2, 3, False (=1), or True (=2)')
    return aliases[text]


def normalize_training_route(args):
    args.training_route = parse_training_route(args.test_route)
    # Existing code keeps its Boolean contract. Route 3 has a separate entry
    # point and never instantiates the old conditional editing Network.
    args.test_route = args.training_route != 1
    args.simple_route = args.training_route == 3
    return args


def configure_simple_route(args, option_provided):
    if not args.simple_route:
        return args
    import math
    from pathlib import Path
    if str(args.compress).lower() != 'sparsepcgc' or not args.multi_condition_training:
        raise ValueError('Route 3 currently supports SparsePCGC dense_lossy only')
    if args.conditional_initialization_manifest:
        raise ValueError('Route 3 does not load den6/conditional initialization manifests')
    if args.train_until_converged or args.loss_type != 'cd':
        raise ValueError('Route 3 uses fixed episodes and squared symmetric Chamfer (loss_type=cd)')
    if option_provided('--conditional_rd_mode') and args.conditional_rd_mode != 'rate_aux':
        raise ValueError('Route 3 uses rate_aux; use route 2 for constrained/rd comparisons')
    for name in ('simple_actor_lr', 'simple_critic_lr', 'simple_initial_where_std',
                 'simple_initial_amount_std', 'simple_min_std'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(name+' must be finite and positive')
    if (args.simple_candidate_limit < 16 or args.simple_hidden_dim < 8 or
            args.simple_cache_memory_mb < 0 or args.simple_replay_per_condition < 1 or
            args.simple_replay_batch < 1 or args.simple_broad_updates < 0 or
            args.simple_refine_updates < 1 or not math.isfinite(args.simple_replay_weight) or
            args.simple_replay_weight < 0 or not 0<=args.simple_amount_correlation<=.99 or
            not math.isfinite(args.simple_score_unit) or args.simple_score_unit < 0):
        raise ValueError('Invalid simple route configuration')
    args.conditional_rd_mode = 'rate_aux'
    args.conditional_joint_actor = False
    args.conditional_cv_alpha = 0.
    args.point_transformer_node_features = False
    args.single_plan_shadow_distillation = False
    args.heuristic_guidance_enabled = False
    args.simple_learning_signal = 'Actual complete-plan score-function; state-only value baseline'
    args.simple_surrogate_instantiated = False
    if str(getattr(args,'trainORtest','train')).lower() == 'test':
        # The shared parser creates a default training RD-bank path even when
        # an empty path was forwarded. Route-3 inference has no training state.
        args.conditional_rd_curve_root = ''
        args._conditional_collect_training_curves = False
        args.simple_resume = ''
    args.batch_size = 1
    args.simple_cache_dir = args.simple_cache_dir or str(Path(args.out_path)/'simple_observations_v1')
    if not option_provided('--conditional_voxel_sizes'):
        # First establish all six AE/SR policies on one representative grid.
        # Additional grids are explicitly opt-in, not an implicit 36-task run.
        args.conditional_voxel_sizes = [1.]
    if not option_provided('--conditional_validation_voxel_panel'):
        args.conditional_validation_voxel_panel = [1.]*6
    if not option_provided('--train_full_cloud_val_frames'):
        args.train_full_cloud_val_frames = 4
    return args
