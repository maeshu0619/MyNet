"""旧採択候補からの実測差を用いるActorと二軸採点器。"""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.route9_integrated.learning import key
from experiments.route9_retention.policy import WIDTH, rank_indices
from experiments.route9_selector.candidates import ViewFeatures

from .bank import context


class Residual(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(WIDTH, 16), nn.SiLU(), nn.Linear(16, output))
        self.register_buffer("scale", torch.ones(WIDTH))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, prior):
        return prior + self.head((x/self.scale).clamp(-6,6))


def data(row):
    x = row["x"] - row["incumbent_x"]
    p = row["prediction"] - row["incumbent_prediction"]
    return x,p


def labels(row):
    ids = [i for i,r in row["obs"].items() if r["delta"] is not None and row["keys"][i] != row["source"]]
    return ids, row["x"].new_tensor([row["obs"][i]["delta"] for i in ids]).reshape(-1,2)


def ranking(estimate, target, hard=False):
    gap = target[:,None] - target[None,:]
    mask = (gap > 0.002) & (target[:,None] > 0)
    if not mask.any():
        return estimate.sum()*0
    difference = estimate[:,None] - estimate[None,:]
    weighted = F.softplus(-difference/0.10) * gap.clamp(max=0.25)
    if hard:
        weights = estimate.detach().softmax(0)
        weighted = weighted * (1 + 4*weights[None,:])
    return weighted[mask].mean()


def objectives(row, actor, regress, score_rank, variant):
    i, y = labels(row)
    x,p = data(row)
    if not i:
        raise ValueError("旧採択候補と比較できるActual測定がありません")
    where = [j for j,k in enumerate(i) if k < row["legal_count"]]
    actor_gain = actor(x, -p.amax(1,keepdim=True)).squeeze(1)
    gx = actor_gain[i][where]
    gy = -y[where].amax(1)
    a_loss = ranking(gx,gy,hard=variant=="top2") if where else actor_gain.sum()*0
    if variant=="top2" and where:
        # 実測で改善した編集を、主に現行の上位候補との対比で学ぶ。
        good = [j for j,t in enumerate(where) if gy[j]>0
                and row["keys"][i[t]] in row["old_actor"]]
        if good:
            a_loss = a_loss - 0.01 * F.log_softmax(gx/0.13,0)[good].mean()
    estimated, estimated_rank = regress(x[i],p[i]), score_rank(x[i],p[i])
    r_loss = F.smooth_l1_loss(estimated,y,beta=0.04)
    s_loss = F.smooth_l1_loss(estimated_rank,y,beta=0.04) + 0.5 * ranking(
        -estimated_rank.amax(1),-y.amax(1),hard=True)
    return a_loss,r_loss,s_loss


def legal_order(row, actor, exclude_incumbent=True):
    x,p = data(row)
    n = row["legal_count"]
    if actor is None:
        # 元の合法候補版はanchorに対する利得で順位付けする。
        rank = rank_indices(row["logits"][:n])
    else:
        rank = rank_indices(actor(x[:n],-p[:n].amax(1,keepdim=True)).squeeze(1))
    return [i for i in rank if row["keys"][i] != row["source"]] if exclude_incumbent else rank


def candidate_order(row, actor):
    existing = set(row["old_actor"])
    return [i for i in legal_order(row,actor) if row["keys"][i] not in existing][:2]


def select(row, actor, scorer, mode, risk=None, margin=0.04):
    if mode=="restore":
        return None
    choices = candidate_order(row,actor)
    if not choices:
        return None
    # Actorの2件と基準候補の比較結果を使い、最終候補枠へ差し替えるのは1件。
    x,p = data(row)
    if mode=="frozen":
        best = max(choices,key=lambda i:float(row["logits"][i]))
        incumbent = -row["incumbent_prediction"].max().item()
        return best if float(row["logits"][best])>max(margin,incumbent) else None
    estimate = scorer(x[choices],p[choices])
    if mode=="calibrated":
        estimate = estimate + estimate.new_tensor(risk)
    idx = int((-estimate.amax(1)).argmax())
    return choices[idx] if float(estimate[idx].max())<0 else None


class Selector:
    def __init__(self, reference, actor=None, scorer=None, mode="restore", risk=None):
        self.reference,self.actor,self.scorer = reference,actor,scorer
        self.mode,self.risk = mode,risk

    @torch.no_grad()
    def choose(self,pool,anchor):
        if self.mode=="restore":
            return self.reference.choose(pool,anchor)
        view = ViewFeatures(pool,anchor)
        try:
            c = context(view,self.reference)
            row = dict(x=c["features"],incumbent_x=c["incumbent_features"],
                       prediction=c["prediction"],incumbent_prediction=c["incumbent_prediction"],
                       old_actor=[key(r) for r in c["old_actor"]],
                       keys=[a.fingerprint for a in c["pool"]],source=c["incumbent_key"],
                       legal_count=c["legal_count"], logits=c["logits"])
            j = select(row,self.actor,self.scorer,self.mode,self.risk)
            plan = c["pool"][j].plan if j is not None else c["incumbent"]
            return plan, dict(choices=2, index=j, proposal=key(plan), accepted=j is not None,
                              mode=self.mode, incumbent=c["incumbent_key"])
        finally:
            view.close()
