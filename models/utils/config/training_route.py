"""Public route numbers with backwards-compatible Boolean spellings."""
import argparse


def parse_training_route(value):
    if isinstance(value, bool):
        return 2 if value else 1
    text = str(value).strip().lower()
    aliases = {'false': 1, 'no': 1, 'off': 1, '0': 1,
               'true': 2, 'yes': 2, 'on': 2, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5}
    if text not in aliases:
        raise argparse.ArgumentTypeError('test_route must be 1, 2, 3, 4, 5, False (=1), or True (=2)')
    return aliases[text]


def normalize_training_route(args):
    args.training_route = parse_training_route(args.test_route)
    # Existing code keeps its Boolean contract. Route 3 has a separate entry
    # point and never instantiates the old conditional editing Network.
    # Route 4 reuses exactly the route-1 Network, with an external grid adapter.
    args.test_route = args.training_route in (2, 3)
    args.simple_route = args.training_route == 3
    args.grid_route4 = args.training_route == 4
    return args


def route5_requested(argv):
    """Inspect only an explicit, final --test_route value before legacy imports."""
    value = None
    for i, token in enumerate(argv):
        if token == '--test_route' and i+1 < len(argv):
            value = argv[i+1]
        elif token.startswith('--test_route='):
            value = token.split('=', 1)[1]
    return value is not None and str(value).strip() == '5'


def configure_hierarchical_route(args):
    """Phase1 cannot silently enter a legacy autonomous/multi-condition trainer."""
    if (args.compress != 'SparsePCGC' or args.sparsepcgc_scale_ae != 0
            or args.sparsepcgc_scale_sr != 2 or args.sparsepcgc_voxel_size != 1.):
        raise ValueError('Route5 Phase1 requires SparsePCGC AE0/SR2/Voxel1')
    if getattr(args, 'legacy_route', False):
        raise ValueError('Route5 cannot enable legacy_route')
    if str(getattr(args, 'trainORtest', 'train')).lower() != 'train':
        raise ValueError('Route5 Phase1 is Encoder-only: use train.py --test_route 5 or the Encoder API, not test/BD-rate')
    args.autonomous_route = False
    args.multi_condition_training = False
    args.route5_phase = 1
    return args


def configure_grid_route(args, option_provided):
    if not args.grid_route4:
        return args
    if str(getattr(args,'trainORtest','train')).lower()!='test':
        raise ValueError('Route 4 reuses a frozen route-1 checkpoint; it does not train. Use python test.py --test_route 4 or python test_BDrate.py --test_route 4.')
    if args.compress!='SparsePCGC' or getattr(args,'multi_condition_training',False):
        raise ValueError('Route 4 requires a route-1 SparsePCGC checkpoint')
    if option_provided('--test_force_single_plan_student') and args.test_force_single_plan_student:
        raise ValueError('Route 4 reuses the route-1 policy, not the separate single-plan student')
    from utils.bdrate.grid_route import checkpoint_stem, validate_voxel_size
    from .args import _pretrained_checkpoint_path
    args.pretrained_date=args.route4_model_date
    args.pretrained_time=args.route4_model_time
    args.model_name=checkpoint_stem(args.route4_model_name)
    if not option_provided('--ckpt') and not args.checkpoint:
        args.ckpt=_pretrained_checkpoint_path(args.pretrained_date,args.pretrained_time,args.compress,model_stem=args.model_name)
    else:
        from pathlib import Path
        args.model_name=Path(args.ckpt).stem
    args.route4_voxel_size=validate_voxel_size(args.sparsepcgc_voxel_size if args.route4_voxel_size is None else args.route4_voxel_size)
    args.test_force_single_plan_student=False
    args._route4_explicit_output=option_provided('--output_dir') or option_provided('--save_ply_dir')
    args._route4_explicit_profile=option_provided('--output_log')
    return args


def configure_simple_route(args, option_provided):
    if not args.simple_route:
        return args
    import math
    from pathlib import Path
    if not math.isfinite(float(args.seed)) or int(args.seed)!=float(args.seed):
        raise ValueError('Route 3 seed must be an integer')
    args.seed=int(args.seed)
    if str(args.compress).lower() != 'sparsepcgc' or not args.multi_condition_training:
        raise ValueError('Route 3 currently supports SparsePCGC dense_lossy only')
    if args.conditional_initialization_manifest:
        raise ValueError('Route 3 does not load den6/conditional initialization manifests')
    if args.train_until_converged or args.loss_type != 'cd':
        raise ValueError('Route 3 uses fixed episodes and squared symmetric Chamfer (loss_type=cd)')
    if option_provided('--conditional_rd_mode') and args.conditional_rd_mode != 'rate_aux':
        raise ValueError('Route 3 uses rate_aux; use route 2 for constrained/rd comparisons')
    if getattr(args,'simple_amount_mode','gaussian')=='gaussian' and option_provided('--simple_amount_mode'):
        if not option_provided('--simple_objective'):args.simple_objective='rate_aux'
        if not option_provided('--simple_training_rd_bank'):args.simple_training_rd_bank=''
    if getattr(args,'simple_where_mode','coefficients')=='local':
        if option_provided('--simple_amount_mode') and args.simple_amount_mode!='categorical':
            raise ValueError('Local Where requires categorical Amount')
        args.simple_amount_mode='categorical'
        if not option_provided('--simple_candidate_layout'):args.simple_candidate_layout='balanced_joint'
        if not option_provided('--simple_quality_features'):args.simple_quality_features='decoded'
    if getattr(args,'simple_amount_mode','gaussian')=='categorical':
        if not option_provided('--simple_amount_bins'):
            cap=float(args.test_route_max_operation_ratio)
            args.simple_amount_bins=sorted(set([v for v in args.simple_amount_bins if v<=cap]+[cap]))
            if len(args.simple_amount_bins)<3:args.simple_amount_bins=sorted(set(args.simple_amount_bins+[cap/2.]))
        bins=args.simple_amount_bins
        if (len(bins)<3 or bins[0]!=0. or any(not math.isfinite(v) or v<0 or v>args.test_route_max_operation_ratio for v in bins)
                or any(a>=b for a,b in zip(bins,bins[1:])) or not 0<args.simple_amount_exploration<1
                or not 0<args.simple_amount_exploration_floor<=args.simple_amount_exploration):
            raise ValueError('Categorical Amount requires sorted unique bins from 0 to the operation cap and exploration in (0,1)')
        layout='balanced_joint' if getattr(args,'simple_where_mode','coefficients')=='local' else 'balanced_native'
        for option,value in [('simple_candidate_layout',layout),('simple_where_transform','linear'),
                             ('simple_where_prior','native'),('simple_initial_where_std',.15),('simple_min_std',.03)]:
            if not option_provided('--'+option):setattr(args,option,value)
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
