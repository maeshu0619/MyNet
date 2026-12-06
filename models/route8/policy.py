"""Route7の重みを厳密移行する、小型のD1/D2共同価値Policy。"""
import torch
from torch import nn

class CountPolicy(nn.Module):
    def __init__(self,context_dim=68,action_dim=11,width=48,extra_dim=12):
        super().__init__();self.context_dim=context_dim;self.action_dim=action_dim;self.width=width;self.extra_dim=extra_dim
        # 元の6,241パラメータとstate名を維持し、新しい層だけを零初期化する。
        self.scorer=nn.Sequential(nn.Linear(context_dim+action_dim,width),nn.SiLU(),
            nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        self.register_buffer('mean',torch.zeros(context_dim));self.register_buffer('scale',torch.ones(context_dim))
        self.register_buffer('extra_mean',torch.zeros(extra_dim));self.register_buffer('extra_scale',torch.ones(extra_dim))
        self.condition=nn.Linear(extra_dim,width);self.dual=nn.Linear(width,2,bias=False)
        nn.init.zeros_(self.condition.weight);nn.init.zeros_(self.condition.bias);nn.init.zeros_(self.dual.weight)

    def metric_scores(self,context,actions,extra=None):
        if context.ndim==1:context=context[None]
        if actions.ndim==2:actions=actions[None]
        x=((context-self.mean)/self.scale.clamp_min(.05))[:,None,:].expand(-1,actions.shape[1],-1)
        hidden=self.scorer[0](torch.cat((x,actions),-1))
        if extra is not None:
            if extra.ndim==2:extra=extra[None]
            hidden=hidden+self.condition((extra-self.extra_mean)/self.extra_scale.clamp_min(1e-4))
        hidden=self.scorer[1](hidden);hidden=self.scorer[3](self.scorer[2](hidden))
        base=self.scorer[4](hidden).squeeze(-1);residual=self.dual(hidden)
        residual=residual-residual[:,:1,:]
        return base[:,:,None]+residual

    def forward(self,context,actions,extra=None):
        return self.metric_scores(context,actions,extra).min(-1).values

    def predicted_cost(self,context,actions,extra=None):
        scores=self.metric_scores(context,actions,extra)
        return -.75*(scores-scores[:,:1,:])

    def config(self):return dict(context_dim=self.context_dim,action_dim=self.action_dim,width=self.width,extra_dim=self.extra_dim)

    def initialize(self,checkpoint):
        payload=torch.load(checkpoint,map_location='cpu');state=payload['model']
        missing,unexpected=self.load_state_dict(state,strict=False)
        if unexpected or set(missing)!={'condition.weight','condition.bias','dual.weight','extra_mean','extra_scale'}:raise ValueError('Route7重みの対応が不一致')
        for k,v in state.items():
            if not torch.equal(self.state_dict()[k],v):raise ValueError('移行値が変化: '+k)
        return payload
