"""Route 3: a small conditional Actor and state-only value baseline.

Legacy Gaussian Amounts remain loadable. The categorical variant samples
three Amount indices and linear Where coefficients, with optional three
baseline-decoded local quality observations per candidate. One legal Plan follows.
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
        self.categorical=getattr(args,'simple_amount_mode','gaussian')=='categorical'
        self.amount_bins=tuple(getattr(args,'simple_amount_bins',(0.,.00005,.0001,.0002,.0005,.001,.002,.003,.004,.006,.01,.02,.03)))
        self.amount_width=3*len(self.amount_bins) if self.categorical else 3
        self.decoupled_amount=self.categorical
        self.where_dim=WHERE_DIM+(3 if getattr(args,'simple_quality_features','none')=='decoded' else 0)
        self.action_dim=3+3*self.where_dim
        width = int(args.simple_hidden_dim)
        self.state_encoder = nn.Sequential(nn.Linear(STATE_DIM, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.amount_head = nn.Linear(STATE_DIM if self.decoupled_amount else width, self.amount_width)
        self.where_head = nn.Linear(width, 3*self.where_dim)
        self.condition_offset = nn.Embedding(6, self.amount_width+3*self.where_dim)
        self.log_std = nn.Parameter(torch.zeros(6, 3*self.where_dim if self.categorical else self.action_dim))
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
        if getattr(args,'simple_where_prior','neutral')=='native':
            # Generic codec-informed initial coefficient, identical for every
            # condition/dataset. It remains trainable; no stored Plan/Amount.
            with torch.no_grad():self.where_head.bias.reshape(3,self.where_dim)[:,1]=1.
        self.amount_conditioned_where=self.categorical and bool(getattr(args,'simple_amount_conditioned_where',False))
        if self.amount_conditioned_where:
            # Preserve every existing initial weight AND the sampling RNG.
            # This zero-initialized, 171-weight adapter learns the dependence
            # of all three Where decisions on the sampled joint Amounts.
            with torch.random.fork_rng(devices=[]):
                adapter=nn.Linear(3,3*self.where_dim,bias=False)
            nn.init.zeros_(adapter.weight)
            self.where_head.add_module('amount_adapter',adapter)
        self.observations = ObservationCache(args)
        self.last_action = None
        self.last_actuator_voxel_state = None

    def actor_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith('value.')]

    def distribution(self, state, condition, exposure=0):
        state = torch.as_tensor(state, device=self.log_std.device, dtype=torch.float32).reshape(-1, STATE_DIM)
        condition = torch.as_tensor(condition, device=state.device, dtype=torch.long).reshape(-1)
        encoded = self.state_encoder(state)
        outputs = torch.cat((self.amount_head(state if self.decoupled_amount else encoded), self.where_head(encoded)), dim=1)+self.condition_offset(condition)
        elapsed=state.new_tensor(exposure).reshape(-1,1)
        if self.categorical and self.training:
            starts=getattr(self.args,'_simple_first_success',[None]*6)
            offset=state.new_tensor([starts[int(c)] if starts[int(c)] is not None else float('inf') for c in condition.detach().cpu()]).reshape(-1,1)
            elapsed=(elapsed-offset).clamp_min(0.)
        progress = ((elapsed-self.args.simple_broad_updates)/self.args.simple_refine_updates).clamp(0., 1.)
        envelope = 1.-.8*progress*progress*(3.-2.*progress) if self.training else 1.
        if self.categorical:
            from .simple_categorical_action import CategoricalVoxelAction
            base=outputs.new_full((3*self.where_dim,),float(self.args.simple_initial_where_std))
            std=(base*self.log_std[condition].clamp(-3.,1.).exp()*envelope).clamp_min(self.args.simple_min_std)
            # Broad support never disappears merely because an Amount logit
            # became very negative. No-op stays a legitimate learned choice.
            floor=float(getattr(self.args,'simple_amount_exploration_floor',.005))
            p=progress.flatten();smooth=p*p*(3.-2.*p)
            eps=floor+(float(getattr(self.args,'simple_amount_exploration',.15))-floor)*(1.-smooth)
            location=None
            if self.amount_conditioned_where:
                def location(indices):
                    bins=outputs.new_tensor(self.amount_bins)
                    ratios=bins[indices]/float(self.args.test_route_max_operation_ratio)
                    return outputs[:,self.amount_width:]+self.where_head.amount_adapter(ratios)
            return CategoricalVoxelAction(outputs[:,:self.amount_width],outputs[:,self.amount_width:],std,self.amount_bins,eps,location),state
        mean=outputs
        base = mean.new_full((self.action_dim,), float(self.args.simple_initial_where_std))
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
        ratios=distribution.selected_ratios(latent)[0].detach().cpu().double().numpy() if self.categorical else None
        limits = amount_counts(fixed, len(observation['rows']), self.args.test_route_max_operation_ratio,ratios)
        mask = np.r_[np.ones(3, bool), effective_where_mask(observation, limits).reshape(-1)]
        mask_tensor = torch.as_tensor(mask, device=state_tensor.device).unsqueeze(0)
        log_prob = (distribution.log_prob(latent.detach(), mask_tensor[:,3:]).sum()
                    if self.training else state_tensor.new_zeros(()))
        # The likelihood context is fixed sampled data, never reparameterized.
        result, audit = execute(observation, fixed, self.args.test_route_max_operation_ratio,ratios,
            getattr(self.args,'simple_where_transform','tanh'))
        if self.categorical:
            audit.update(amount_mode='categorical',amount_owner='categorical_joint_actor',
                where_conditioned_on_sampled_amount=self.amount_conditioned_where,
                where_prior_initialization=getattr(self.args,'simple_where_prior','neutral'),amount_indices=fixed[:3].astype(int).tolist(),
                amount_ratios=ratios.tolist(),amount_probabilities=distribution.amount_probabilities[0].detach().cpu().tolist(),
                amount_exploration=float(distribution.exploration[0]))
        output = xyz.new_tensor((result*voxel).T.copy()).unsqueeze(0)
        location=distribution.mean.detach()
        if self.amount_conditioned_where and self.training:
            location=torch.cat((latent[:,:3],distribution.where_location(latent[:,:3])),1).detach()
        self.last_action = dict(state=state_tensor, condition=condition, latent=latent.detach(),
            log_prob=log_prob, baseline=(self.value(state_tensor)*self.value_unit).reshape(()) if self.training else state_tensor.new_zeros(()),
            mask=mask_tensor, audit=audit, mean=location, std=distribution.stddev.detach(),
            input_rows=observation['rows'])
        self.last_actuator_voxel_state = dict(final_voxel_coords=xyz.new_tensor(result.T.copy()).unsqueeze(0),
            simple_joint=audit, training_route=3)
        return output
