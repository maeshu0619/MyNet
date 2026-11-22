"""Route 3: a small conditional Gaussian Actor and state-only value baseline.

One 51-dimensional latent action jointly controls three continuous Amounts
and three 16-feature Where functions. A single legal complete Plan follows.
Actual score-function learning differentiates the sampled latent likelihood;
hard coordinates and fixed Native observations are never falsely treated as
differentiable. No old Network, Point Transformer, Candidate Critic, Patch
Network, Surrogate, or secondary Amount selector is instantiated here.
"""
import numpy as np
import torch
from torch import nn
from .simple_action_distribution import JointActionDistribution

from ..utils.pointcloud.simple_voxel_observation import (
    WHERE_DIM, STATE_DIM, ObservationCache, state_features)
from ..utils.pointcloud.simple_voxel_execution import execute, amount_counts, effective_where_mask

ACTION_DIM = 3+3*WHERE_DIM


class SimpleConditionalVoxelPolicy(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        width = int(args.simple_hidden_dim)
        self.state_encoder = nn.Sequential(nn.Linear(STATE_DIM, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.amount_head = nn.Linear(width, 3)
        self.where_head = nn.Linear(width, 3*WHERE_DIM)
        self.condition_offset = nn.Embedding(6, ACTION_DIM)
        self.log_std = nn.Parameter(torch.zeros(6, ACTION_DIM))
        self.value = nn.Sequential(nn.Linear(STATE_DIM, width), nn.SiLU(), nn.Linear(width, 1))
        # Regress cost in O(1) units, then convert the baseline back to the
        # unchanged measured objective units. Actor/reward weights do not change.
        self.value_unit = max(100.*float(args.w_com), 1.)
        nn.init.normal_(self.value[-1].weight, std=.001)
        nn.init.zeros_(self.value[-1].bias)
        nn.init.normal_(self.amount_head.weight, std=.01)
        nn.init.zeros_(self.amount_head.bias)
        nn.init.normal_(self.where_head.weight, std=.01)
        nn.init.zeros_(self.where_head.bias)
        nn.init.zeros_(self.condition_offset.weight)
        self.observations = ObservationCache(args)
        self.last_action = None
        self.last_actuator_voxel_state = None

    def actor_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith('value.')]

    def distribution(self, state, condition, exposure=0):
        state = torch.as_tensor(state, device=self.log_std.device, dtype=torch.float32).reshape(-1, STATE_DIM)
        condition = torch.as_tensor(condition, device=state.device, dtype=torch.long).reshape(-1)
        encoded = self.state_encoder(state)
        mean = torch.cat((self.amount_head(encoded), self.where_head(encoded)), dim=1)+self.condition_offset(condition)
        progress = ((state.new_tensor(exposure).reshape(-1, 1)-self.args.simple_broad_updates)/self.args.simple_refine_updates).clamp(0., 1.)
        envelope = 1.-.8*progress*progress*(3.-2.*progress) if self.training else 1.
        base = mean.new_full((ACTION_DIM,), float(self.args.simple_initial_where_std))
        base[:3] = float(self.args.simple_initial_amount_std)
        std = (base*self.log_std[condition].clamp(-3., 1.).exp()*envelope).clamp_min(self.args.simple_min_std)
        return JointActionDistribution(mean, std, getattr(self.args,'simple_amount_correlation',0.)), state

    def forward(self, xyz, baseline_bits, exposure=0):
        if xyz.ndim!=3 or xyz.shape[:2]!=(1, 3) or not bool(torch.isfinite(xyz).all()):
            raise ValueError('Route 3 expects one finite full point cloud [1,3,N]')
        voxel = float(self.args.sparsepcgc_voxel_size)
        # Match prepare_codec_context's float64 rounding convention exactly.
        raw = xyz[0].T.detach().to(device='cpu', dtype=torch.float64).numpy()
        if (raw<0).any():
            raise ValueError('Route 3 currently requires nonnegative codec coordinates')
        grid = np.rint(raw/voxel).astype(np.int64)
        observation = self.observations.get(grid, self.args._autonomous_native_context_path)
        state, condition = state_features(observation, self.args, baseline_bits)
        distribution, state_tensor = self.distribution(state, condition, exposure)
        latent = distribution.sample() if self.training else distribution.mean.detach()
        fixed = latent[0].detach().cpu().numpy()
        limits = amount_counts(fixed, len(observation['rows']), self.args.test_route_max_operation_ratio)
        mask = np.r_[np.ones(3, bool), effective_where_mask(observation, limits).reshape(-1)]
        mask_tensor = torch.as_tensor(mask, device=state_tensor.device).unsqueeze(0)
        log_prob = (distribution.log_prob(latent.detach(), mask_tensor[:,3:]).sum()
                    if self.training else state_tensor.new_zeros(()))
        # The likelihood context is fixed sampled data, never reparameterized.
        result, audit = execute(observation, fixed, self.args.test_route_max_operation_ratio)
        output = xyz.new_tensor((result*voxel).T.copy()).unsqueeze(0)
        self.last_action = dict(state=state_tensor, condition=condition, latent=latent.detach(),
            log_prob=log_prob, baseline=(self.value(state_tensor)*self.value_unit).reshape(()) if self.training else state_tensor.new_zeros(()),
            mask=mask_tensor, audit=audit, mean=distribution.mean.detach(), std=distribution.stddev.detach(),
            input_rows=observation['rows'])
        self.last_actuator_voxel_state = dict(final_voxel_coords=xyz.new_tensor(result.T.copy()).unsqueeze(0),
            simple_joint=audit, training_route=3)
        return output
