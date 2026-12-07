"""既存の単一Actorを、Family・階層位置・編集範囲の全判断で共有する。"""
import torch
from torch import nn
from models.route8.self_policy import SelfPolicy


class EditingPolicy(SelfPolicy):
    def __init__(self):
        super().__init__();self.decision=nn.Linear(12,48,bias=False)
        nn.init.zeros_(self.decision.weight)

    def forward(self,context,actions,extra,structure,decision=None):
        c=self.count
        x=((context-c.mean)/c.scale.clamp_min(.05)).clamp(-6,6).expand(len(actions),-1)
        e=((extra-c.extra_mean)/c.extra_scale.clamp_min(1e-4)).clamp(-6,6)
        hidden=c.scorer[0](torch.cat((x,actions),-1))+c.condition(e)+self.structure(structure)
        if decision is not None:hidden=hidden+self.decision(decision)
        h=c.scorer[1](hidden)
        return c.scorer[4](c.scorer[3](c.scorer[2](h))).squeeze(-1)

    def initialize(self,path):
        p=torch.load(path,map_location='cpu');state=p['model']
        missing,unexpected=self.load_state_dict(state,strict=False)
        expected=set() if p.get('schema')=='route9_actual_hierarchy' else {'decision.weight'}
        if unexpected or set(missing)!=expected:raise ValueError('v1/stable/Route9 Actorと構造不一致')
        for name,value in state.items():
            if not torch.equal(self.state_dict()[name],value):raise RuntimeError('初期重み不一致: '+name)
        return p
