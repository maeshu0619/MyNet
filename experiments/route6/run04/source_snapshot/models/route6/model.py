"""Route1の独立複製への厳密なcheckpoint読込と微調整対象の指定。"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

ARCHIVE = Path('/data/maejima/log/independent_experiments/20261129_route4_frozen_rd_d7dsungc/study_v2')
DEFAULT_CHECKPOINT = Path('/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth')


def configuration(folder, device='cpu', recipe=None):
    # 監査済みRoute4の実効設定を再利用。Teacher/過去Planは読み込まない。
    path = Path(recipe) if recipe else sorted((ARCHIVE / 'inference').glob('*/network/effective_args.json'))[0]
    saved = json.loads(path.read_text())
    args = SimpleNamespace(**{k: v for k, v in saved.items() if not k.startswith('_')})
    folder = Path(folder)
    for key in vars(args):
        if key.endswith(('_cache_dir', '_cache_root', '_disk_cache_dir', '_tmp_dir')):
            setattr(args, key, str(folder / 'cache' / key))
    args.out_path = args.log_root = str(folder)
    args.cpu = device == 'cpu'
    args.test_route = False
    args.training_route = 1
    args.simple_route = args.grid_route4 = args.multi_condition_training = args.legacy_route = False
    args.autonomous_route = True
    args.heuristic_guidance_mode = 'ana_den6_online'
    args.heuristic_guidance_online_proposal_mode = 'fast_unordered'
    args.test_force_single_plan_student = False
    args.route6_voxel_size = 1.
    args.route6_allow_adjust = False
    args.route6_redistribute_adjust = False
    args.route6_exploration = .15
    args.trainORtest = 'test'
    args.full_cloud_activation_checkpoint = False
    args.test_route_phased_exploration = False
    return args


def load_model(checkpoint, args, legacy=False):
    from .network import Network
    if legacy:
        from models.network import Network
    model = Network(args, None)
    payload = torch.load(checkpoint, map_location='cpu')
    state = payload['model'] if payload.get('schema') == 'route6_v1' else payload
    current = model.state_dict()
    new = {k for k in current if '.route6_' in k}
    missing = set(current) - set(state)
    unexpected = set(state) - set(current)
    if unexpected or missing - new:
        raise ValueError(f'Checkpoint構造不一致: missing={sorted(missing-new)}, unexpected={sorted(unexpected)}')
    if any(current[k].shape != v.shape for k, v in state.items()):
        raise ValueError('Checkpoint Tensor形状不一致。自動padding/切捨ては行わない')
    model.load_state_dict(state, strict=not missing)
    for k, value in state.items():
        if not torch.equal(value, model.state_dict()[k]):
            raise ValueError('Checkpointの値が一致しない: ' + k)
    model.eval()
    return model


def configure_finetuning(model):
    # 固定特徴抽出を保持し、既存の意思決定部分と小さな条件残差だけ更新する。
    active = ('actuator.den6_candidate_actor.', 'actuator.den6_candidate_proposal.',
              'actuator.drop_head.', 'actuator.add_head.', 'actuator.operation_gate_head.',
              'actuator.algorithmic_amount_selector_head.', 'actuator.route6_',
              'actuator.add_amount_head.', 'actuator.drop_amount_head.')
    if getattr(model.args, 'sparsepcgc_training_mode', '') == 'full_cloud_amount':
        active += ('full_cloud_amount_selector.',)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(active))
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def forward(model, grid, source, context_path, voxel, training=False):
    from models.utils.pointcloud.sparsepcgc_voxel import quantize_sparsepcgc_coords, attach_sparsepcgc_voxel_meta
    args = model.args
    args._current_input_file = str(Path(source).resolve())
    args._autonomous_native_context_path = str(context_path)
    args._autonomous_policy_training = bool(training)
    args.route6_voxel_size = float(voxel)
    points = torch.as_tensor(grid.T.copy(), dtype=torch.float32, device=next(model.parameters()).device)[None]
    coords, meta = quantize_sparsepcgc_coords(points, args, coord_scale=None, offset=None, return_metadata=True)
    context = attach_sparsepcgc_voxel_meta(dict(octree_context_scope='full_cloud', octree_input_mode='full_cloud'), coords.long(), meta)
    context['full_global_voxel_coords'] = context['full_occupied_voxel_coords'] = context['global_voxel_coords']
    model.train(training)
    # frozen EncoderのBatchNorm/dropoutを微調整で変更しない。
    model.encoder.eval()
    result = model(points, None, cache_key=str(Path(source).resolve()), return_attr_output=False,
                   compute_internal_losses=False, full_octree_context=context, octree_input_mode='full_cloud')
    debug = model.last_actuator_voxel_state['ana_den6_exact_residual_plan_debug']
    state = model.last_actuator_voxel_state
    coords = state['final_voxel_coords'][0].T.detach().cpu().numpy()
    if not (coords == coords.round()).all():
        raise ValueError('Route6出力が整数格子でない')
    return coords, debug, result
