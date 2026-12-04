"""N0/N1を合法な組として評価する単一小型MLP。凍結42とは独立に保存する。"""
import torch
from torch import nn


class CountPolicy(nn.Module):
    def __init__(self, context_dim, action_dim=11, width=48):
        super().__init__()
        self.context_dim=context_dim;self.action_dim=action_dim;self.width=width
        self.scorer=nn.Sequential(nn.Linear(context_dim+action_dim,width),nn.SiLU(),
                                  nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        self.register_buffer('mean',torch.zeros(context_dim))
        self.register_buffer('scale',torch.ones(context_dim))

    def forward(self, context, actions, mask=None):
        x=(context-self.mean)/self.scale.clamp_min(.05)
        if x.ndim==1:x=x.unsqueeze(0)
        if actions.ndim==2:actions=actions.unsqueeze(0)
        x=x[:,None,:].expand(-1,actions.shape[1],-1)
        score=self.scorer(torch.cat((x,actions),dim=-1)).squeeze(-1)
        return score if mask is None else score.masked_fill(~mask,-torch.inf)

    def config(self):return dict(context_dim=self.context_dim,action_dim=self.action_dim,width=self.width)
