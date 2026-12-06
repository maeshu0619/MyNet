"""旧自己探索Actorを保護した、階層事前分布付きの共同方策。"""
import torch
from torch import nn
from models.route8.self_policy import SelfPolicy


class Policy(SelfPolicy):
    def __init__(self):
        super().__init__()
        # 零初期値では既存Actorのscoreを厳密に再現する。
        self.sparse = nn.Linear(32, 48, bias=False)
        nn.init.zeros_(self.sparse.weight)
        # 比率の一次・二次特徴を、訓練候補の実測RMS単位へ変換する比較設定。
        # checkpointのconfigに単位を保存し、旧設定では全て1とする。
        self.register_buffer('action_unit', torch.ones(11), persistent=False)

    def configure_action_units(self, values=None, convert_weights=False):
        unit = torch.ones_like(self.action_unit) if values is None else self.action_unit.new_tensor(values)
        if unit.shape != (11,) or not torch.isfinite(unit).all() or not (unit > 0).all():
            raise ValueError('行動特徴の単位は有限の正数11個')
        with torch.no_grad():
            if convert_weights:
                self.count.scorer[0].weight[:, 68:].mul_(unit/self.action_unit)
            self.action_unit.copy_(unit)

    def forward(self, context, actions, extra, structure, sparse=None):
        c = self.count
        x = ((context-c.mean)/c.scale.clamp_min(.05)).clamp(-6, 6).expand(len(actions), -1)
        e = ((extra-c.extra_mean)/c.extra_scale.clamp_min(1e-4)).clamp(-6, 6)
        h = c.scorer[0](torch.cat((x, actions/self.action_unit), -1))+c.condition(e)+self.structure(structure)
        if sparse is not None:
            h = h+self.sparse(sparse.clamp(-6, 6))
        return c.scorer[4](c.scorer[3](c.scorer[2](c.scorer[1](h)))).squeeze(-1)

    def probabilities(self, inputs, families, temperature=2., epsilon=.10):
        scores = self(*inputs)/temperature
        labels = sorted(set(families))
        groups = [torch.tensor([i for i, f in enumerate(families) if f == name]) for name in labels]
        fs = torch.stack([torch.logsumexp(scores[g], 0)-scores.new_tensor(len(g)).log() for g in groups])
        mix = lambda z: (1-epsilon)*z.softmax(0)+epsilon/len(z)
        pf = mix(fs)
        joint, prior = torch.zeros_like(scores), torch.zeros_like(scores)
        for k, g in enumerate(groups):
            joint = joint.index_copy(0, g, pf[k]*mix(scores[g]))
            prior[g] = 1./(len(groups)*len(g))
        # 一様なFamily/条件付き候補はKL=0。候補数のlog Nを報酬にしない。
        kl = (joint*(joint.log()-prior.log())).sum()
        return joint, prior, kl, labels, groups, pf


def decision(joint, prior, groups, pf, mode, phase=0):
    if mode == 'root_hier_follow_joint':
        # RootのCount群選択と後続の具体操作選択を区別する。GT品質は参照しない。
        mode = 'hierarchical' if phase == 0 else 'joint'
    if mode == 'sample':
        return int(torch.distributions.Categorical(probs=joint).sample())
    if mode == 'joint':
        return int(joint.argmax())
    if mode == 'hierarchical':
        g = groups[int(pf.argmax())]
        return int(g[joint[g].argmax()])
    if mode == 'merit':
        # KL事前分布に対する選好。確率最大選択とは別方式として比較する。
        return int((joint.log()-prior.log()).argmax())
    raise ValueError(mode)


def paired_loss(root_logp, continuations, root_baseline=0.):
    """共有Rootの平均returnと、条件付き独立継続の相互baseline。"""
    if len(continuations) != 2:
        raise ValueError('同一prefixから独立に生成した継続が2本必要')
    r = [float(c['reward']) for c in continuations]
    loss = -root_logp*((r[0]+r[1])*.5-root_baseline)
    for k, c in enumerate(continuations):
        for j, t in enumerate(c['trajectory']):
            other = continuations[1-k]['trajectory']
            # 既存の編集前baselineを維持し、他方の同じ残り深度の残差を引く。
            # 他方が既にStopなら残差0。両baselineとも現在行動には依存しない。
            reference = r[1-k]-float(other[j].get('prefix', 0.)) if j < len(other) else 0.
            advantage = r[k]-float(t.get('prefix', 0.))-reference
            loss = loss-.5*advantage*t['logp']
    return loss
