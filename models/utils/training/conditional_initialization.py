"""Measured condition-level initialization, never a stored inference Plan.

A training-only manifest initializes EXISTING trainable Where/Amount offsets.
It contains no candidate IDs or voxel coordinates. The forward policy remains
free to change every offset, choose no-op and sample every legal Amount bin.
"""
import hashlib
import json
import math
from pathlib import Path

import torch

OPS = ('Add', 'Prune', 'Adjust')


def load_manifest(args):
    if not bool(getattr(args, 'multi_condition_training', False)):
        return None
    path = str(getattr(args, 'conditional_initialization_manifest', '')).strip()
    if not path or str(getattr(args, 'trainORtest', 'train')).lower() != 'train':
        return None
    payload = json.loads(Path(path).read_text())
    if payload.get('schema') != 'conditional_policy_initialization_v1' or payload.get('training_only') is not True:
        raise ValueError('Initialization requires a training-only Actual calibration manifest')
    if payload.get('dataset') != str(args.dataname):
        raise ValueError('Initialization dataset does not match this training dataset')
    weights=payload['codec_checkpoint_sha256']
    if set(weights) != {'sparsepcgc_ckptdir','sparsepcgc_ckptdir_ae','sparsepcgc_ckptdir_sr'}:
        raise ValueError('Initialization must fingerprint SOPA and both AE/SR codec checkpoints')
    for name, expected in weights.items():
        actual = hashlib.sha256(Path(getattr(args, name)).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('Initialization used different codec weights: '+name)
    from .compression_conditions import SPARSE_CONDITIONS
    found = set()
    for row in payload['conditions']:
        key = (row['ae'], row['sr'])
        if key not in SPARSE_CONDITIONS or key in found or row.get('voxel_size') != 1.:
            raise ValueError('Initialization must contain each of the six v=1 AE/SR conditions once')
        found.add(key)
        ratios = row['ratios']
        if set(ratios) != set(OPS) or any(not math.isfinite(v) or not 0 <= v <= args.test_route_max_operation_ratio for v in ratios.values()):
            raise ValueError('Invalid initial Amount ratios')
        if not math.isfinite(row['native_weight']) or abs(row['native_weight']) > 8.:
            raise ValueError('Invalid initial Native feature coefficient')
    if found != set(SPARSE_CONDITIONS):
        raise ValueError('Incomplete condition initialization')
    args._conditional_initialization_data = payload
    args.conditional_initialization_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return payload


def initialize_policy(actuator, args):
    payload = getattr(args, '_conditional_initialization_data', None)
    if not bool(getattr(args, 'multi_condition_training', False)) or payload is None:
        return
    from .compression_conditions import SPARSE_CONDITIONS
    bins = torch.tensor([0.] + list(args.sparsepcgc_algorithmic_amount_bin_values))
    n = len(bins)
    with torch.no_grad():
        # Remove the generic shared middle-class bias on a FRESH model only.
        # A subsequent checkpoint load restores every saved parameter normally.
        actuator.algorithmic_amount_selector_head[-1].bias.zero_()
        for row in payload['conditions']:
            c = SPARSE_CONDITIONS.index((row['ae'], row['sr']))
            actuator.conditional_where_adapter[c][:3].fill_(row['native_weight'])
            amount = actuator.conditional_amount_adapter[c]
            for i, op in enumerate(OPS):
                target = row['ratios'][op]
                if target > 0.:
                    index = 1 + int((bins[1:].log()-math.log(target)).abs().argmin())
                    fine = math.log(target/float(bins[index]))
                    logits = -.5*((bins.clamp_min(float(bins[1])*.5).log()+fine-math.log(target))/.65).square()
                    logits = logits.clamp_min(-8.)
                    logits[0] = -4.
                    amount[3*n+i] = fine
                else:
                    logits = torch.full((n,), -4.); logits[0] = 0.
                amount[i*n:(i+1)*n].copy_(logits.to(amount))
        actor = actuator.den6_candidate_actor
        if hasattr(actor, 'exploration_log_scales'):
            actor.exploration_log_scales[0] = math.log(.25)  # std 4 -> 1
            actor.exploration_log_scales[2] = math.log(.5)   # Amount T 2 -> 1
            actor.exploration_log_scales[4] = math.log(.1/.9)
        joint = getattr(actuator, 'conditional_joint_actor', None)
        if joint is not None and hasattr(joint, 'allocation'):
            # Residual extension around the calibrated individual policy.
            # All patch fractions remain stochastic actions with nonzero mass.
            joint.allocation.bias.reshape(3, 5)[:, 0] = 3.


def anneal_controls(controls, actor, args):
    if (not bool(getattr(args, 'multi_condition_training', False))
            or not bool(getattr(args, 'conditional_anneal_exploration', False))
            or not actor.training):
        return controls
    from .conditional_progress import progress
    from models.modules.conditional_plan_value import condition_index
    stage = progress(args).stage(condition_index(args), args, True)
    if stage['strength'] <= 0.:
        return controls
    from .autonomous_local_search import neighbourhood_controls
    # This narrows distributions around CURRENT learned logits/means, not
    # around replay coordinates or the fixed initialization manifest.
    return neighbourhood_controls(controls, dict(active=True, stage=stage))
