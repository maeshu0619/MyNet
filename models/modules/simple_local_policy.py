"""Small direct local Where Actor; exact stopped-ranking policy likelihood.

The native CDF coefficient is a trainable physics-informed initialization.
Local/context MLP scores are learned directly from complete-plan Actual costs.
No Gaussian coefficient search, candidate Q, surrogate or training Plan lookup.
"""
import math
import numpy as np
import torch
from torch import nn
from .simple_categorical_action import CategoricalVoxelAction
from ..utils.pointcloud.simple_voxel_observation import ObservationCache,state_features,WHERE_DIM
from ..utils.pointcloud.simple_voxel_execution import execute,amount_counts


def ranking_log_probability(logits,order,prefix):
    if prefix==0:return logits.sum()*0.
    ranked=logits[order]
    denominators=torch.logcumsumexp(ranked.flip(0),0).flip(0)
    return (ranked[:prefix]-denominators[:prefix]).sum()


class LocalWhere(nn.Module):
    def __init__(self,features,width):
        super().__init__()
        self.local=nn.Linear(features,width)
        self.context=nn.Linear(35,width,bias=False)
        self.output=nn.Linear(width,3)
        self.native_gain=nn.Parameter(torch.full((3,),8.*math.log(2.)))
        nn.init.normal_(self.output.weight,std=.001);nn.init.zeros_(self.output.bias)

    def forward(self,features,context,operations):
        residual=self.output(torch.nn.functional.silu(self.local(features)+self.context(context)))
        all_scores=residual+features[:,1:2]*self.native_gain[None,:]
        return all_scores.gather(1,operations[:,None]).flatten()


class SimpleLocalVoxelPolicy(nn.Module):
    categorical=True
    local_policy=True
    def __init__(self,args):
        super().__init__();self.args=args
        self.where_dim=WHERE_DIM+(3 if args.simple_quality_features=='decoded' else 0)
        self.amount_bins=tuple(args.simple_amount_bins)
        self.amount_head=nn.Linear(32,3*len(self.amount_bins))
        self.condition_offset=nn.Embedding(6,3*len(self.amount_bins))
        self.where_head=LocalWhere(self.where_dim,args.simple_hidden_dim)
        self.value=nn.Sequential(nn.Linear(32,args.simple_hidden_dim),nn.SiLU(),nn.Linear(args.simple_hidden_dim,1))
        self.value_unit=max(100.*float(args.w_com),1.)
        # A fixed loss-unit conversion, independent of sampled edit count.
        # This is not the number of sampled discrete ranking decisions.
        self.score_dimensions=3+3*self.where_dim
        nn.init.normal_(self.amount_head.weight,std=.01);nn.init.zeros_(self.amount_head.bias)
        nn.init.zeros_(self.condition_offset.weight)
        nn.init.normal_(self.value[-1].weight,std=.001);nn.init.zeros_(self.value[-1].bias)
        if args.simple_where_prior=='neutral':
            with torch.no_grad():self.where_head.native_gain.zero_()
        self.observations=ObservationCache(args);self.last_action=None

    def actor_parameters(self):return [p for n,p in self.named_parameters() if not n.startswith('value.')]

    def distribution(self,state,condition,exposure=0):
        device=next(self.parameters()).device
        state=torch.as_tensor(state,device=device,dtype=torch.float32).reshape(-1,32)
        c=torch.as_tensor(condition,device=device,dtype=torch.long).reshape(-1)
        starts=getattr(self.args,'_simple_first_success',[None]*6)
        start=state.new_tensor([starts[int(v)] if starts[int(v)] is not None else float('inf') for v in c.cpu()])
        elapsed=(state.new_tensor(exposure).reshape(-1)-start).clamp_min(0.)
        p=((elapsed-self.args.simple_broad_updates)/self.args.simple_refine_updates).clamp(0.,1.)
        smooth=p*p*(3-2*p)
        e=self.args.simple_amount_exploration_floor+(self.args.simple_amount_exploration-self.args.simple_amount_exploration_floor)*(1-smooth)
        logits=self.amount_head(state)+self.condition_offset(c)
        empty=state.new_empty((len(state),0))
        return CategoricalVoxelAction(logits,empty,empty,self.amount_bins,e),state

    def forward(self,xyz,baseline_bits,exposure=0):
        if xyz.ndim!=3 or xyz.shape[:2]!=(1,3) or not torch.isfinite(xyz).all():raise ValueError('Expected full cloud [1,3,N]')
        voxel=float(self.args.sparsepcgc_voxel_size)
        raw=xyz[0].T.detach().cpu().double().numpy()
        if (raw<0).any():raise ValueError('Negative codec coordinates unsupported')
        obs=self.observations.get(np.rint(raw/voxel).astype(np.int64),self.args._autonomous_native_context_path)
        state,c=state_features(obs,self.args,baseline_bits)
        distribution,state=self.distribution(state,c,exposure)
        action=distribution.sample() if self.training else distribution.mean.detach()
        ratios=distribution.selected_ratios(action)[0].detach().cpu().numpy()
        limits=amount_counts(action[0].detach().cpu().numpy(),len(obs['rows']),self.args.test_route_max_operation_ratio,ratios)
        features=[];operations=[];slices={};total=0
        for i,op in enumerate(('Add','Prune','Adjust')):
            ids=np.flatnonzero(obs[op+'_cost']<=limits[op]) if limits[op]>0 else np.empty(0,int)
            features.append(obs[op+'_features'][ids]);operations.append(np.full(len(ids),i))
            slices[op]=(total,total+len(ids));total+=len(ids)
        f=state.new_tensor(np.concatenate(features));op=torch.as_tensor(np.concatenate(operations),device=state.device,dtype=torch.long)
        context=torch.cat((state,state.new_tensor(ratios/self.args.test_route_max_operation_ratio)[None,:]),1)
        logits=self.where_head(f,context,op)
        fraction=((distribution.exploration[0]-self.args.simple_amount_exploration_floor)/
            max(self.args.simple_amount_exploration-self.args.simple_amount_exploration_floor,1e-8)).clamp(0.,1.)
        temperature=torch.where(fraction>1.-1e-6,torch.ones_like(fraction),.2+.8*fraction)
        logits=logits/temperature
        if self.training and logits.requires_grad:logits.retain_grad()
        if not bool(torch.isfinite(logits).all()):raise FloatingPointError('Nonfinite local Where score')
        if self.training:
            u=torch.rand_like(logits).clamp_(torch.finfo(logits.dtype).tiny,1-torch.finfo(logits.dtype).eps)
            order=torch.argsort(logits-torch.log(-torch.log(u)),descending=True)
        else:
            # PyTorch 1.10 in the codec environment has no stable argsort flag.
            order=torch.as_tensor(np.argsort(-logits.detach().cpu().numpy(),kind='stable').copy(),device=state.device)
        final,audit=execute(obs,action[0].detach().cpu().numpy(),self.args.test_route_max_operation_ratio,ratios,rank_order=order.detach().cpu().numpy())
        where_lp=ranking_log_probability(logits,order,audit['ranking_prefix_length']) if self.training else state.new_zeros(())
        lp=distribution.log_prob(action.detach()).sum()+where_lp if self.training else state.new_zeros(())
        audit.update(amount_mode='categorical',amount_owner='categorical_joint_actor',where_owner='local_neural_ranking',
            amount_indices=action[0].long().cpu().tolist(),amount_ratios=ratios.tolist(),
            amount_probabilities=distribution.amount_probabilities[0].detach().cpu().tolist(),
            amount_exploration=float(distribution.exploration[0]),where_candidates=total,
            where_temperature=float(temperature),
            where_prior_initialization=self.args.simple_where_prior)
        self.last_action=dict(state=state,condition=c,latent=action.detach(),log_prob=lp,
            baseline=(self.value(state)*self.value_unit).reshape(()) if self.training else state.new_zeros(()),
            mask=torch.ones_like(action,dtype=torch.bool),audit=audit,mean=distribution.mean.detach(),std=distribution.stddev.detach(),
            input_rows=obs['rows'],where_logits=logits,where_slices=slices)
        result=xyz.new_tensor((final*voxel).T.copy()).unsqueeze(0)
        self.last_actuator_voxel_state=dict(final_voxel_coords=xyz.new_tensor(final.T.copy()).unsqueeze(0),simple_joint=audit,training_route=3)
        return result
