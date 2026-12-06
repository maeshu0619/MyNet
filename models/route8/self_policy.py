"""Actual RDだけから更新する小型の共同離散方策。旧Count重みは初期値。"""
import torch
from torch import nn
from models.route8.policy import CountPolicy

class SelfPolicy(nn.Module):
    def __init__(self):
        super().__init__();self.count=CountPolicy();self.structure=nn.Linear(41,48,bias=False)
        nn.init.zeros_(self.structure.weight)
        self.count.dual.requires_grad_(False)

    def initialize(self,path):
        from experiments.route8.train import restore
        model,_=restore(path);self.count.load_state_dict(model.state_dict())

    def forward(self,context,actions,extra,structure):
        c=self.count
        x=((context-c.mean)/c.scale.clamp_min(.05)).clamp(-6,6).expand(len(actions),-1)
        # 旧標準化の微小分散による巨大入力を、方策定義上の有界観測へ変更する。
        e=((extra-c.extra_mean)/c.extra_scale.clamp_min(1e-4)).clamp(-6,6)
        h=c.scorer[1](c.scorer[0](torch.cat((x,actions),-1))+c.condition(e)+self.structure(structure))
        return c.scorer[4](c.scorer[3](c.scorer[2](h))).squeeze(-1)

    def distribution(self,context,actions,extra,structure,families,temperature=2.,epsilon=.10):
        scores=self(context,actions,extra,structure)/temperature
        labels=sorted(set(families));groups=[torch.tensor([i for i,f in enumerate(families) if f==k]) for k in labels]
        # 候補数だけでFamilyの確率が増えない、共同scoreのlog-mean-exp周辺化。
        fs=torch.stack([torch.logsumexp(scores[g],0)-torch.log(scores.new_tensor(len(g))) for g in groups])
        mix=lambda s:torch.distributions.Categorical(probs=(1-epsilon)*s.softmax(0)+epsilon/len(s))
        return scores,labels,groups,mix(fs),mix

class StateBaseline(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(68,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,state):return self.net(state.clamp(-6,6)).squeeze(-1)
