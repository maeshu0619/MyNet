"""合法な階層・位置・Amountを選ぶActorと二軸の価値ヘッド。"""

from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

INPUTS = 14


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(INPUTS, 16), nn.Tanh())
        self.logits = nn.Linear(16, 4)
        # 更新0は手元の基準特徴で決める。更新差分を0から学習。
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        self.keep = nn.Parameter(torch.zeros(()))

    @staticmethod
    def path(plan):
        sources = tuple(tuple(x) for x in plan["sources"])
        dest = tuple(tuple(x) for x in plan["destinations"])
        # 同一候補の重複は先にNative入力で統合済み。
        return (
            plan["family"],
            plan["level"],
            (sources[:1], dest[:1]),
            (plan["amount"], plan["name"]),
        )

    def forward(self, plans, exploration=0.0):
        features = torch.tensor([p["features"] for p in plans], dtype=torch.float32)
        scores = self.logits(self.context(features))
        score0 = 0.12 * features[:, 4] + 0.20 * features[:, 3] - 0.40 * features[:, 12]
        score0 = (
            score0
            - 0.08 * features[:, 7]
            - 0.08 * features[:, 11]
            + 0.06 * features[:, 10]
        )
        # Family → 階層 → Source/Destination → Amountを事前に合法化した木から選ぶ。
        paths = [self.path(p) for p in plans]
        paths.append(("Keep", None, None, None))
        scores = torch.cat((scores + score0[:, None], self.keep.expand(1, 4)))
        out = scores[:, 0] * 0

        def visit(ids, depth, mass):
            if depth == 4:
                assert len(ids) == 1
                out[ids[0]] = mass
                return
            groups = defaultdict(list)
            for i in ids:
                groups[paths[i][depth]].append(i)
            children = list(groups.values())
            weights = torch.stack([scores[c, depth].mean() for c in children])
            p = (1 - exploration) * F.softmax(weights, dim=0) + exploration / len(
                children
            )
            for group, prob in zip(children, p):
                visit(group, depth + 1, mass * prob)

        visit(list(range(len(paths))), 0, 1.0)
        return out


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(INPUTS, 16), nn.Tanh(), nn.Linear(16, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, plans):
        features = torch.tensor([p["features"] for p in plans], dtype=torch.float32)
        prior = (
            0.20 * features[:, 9]
            + 0.20 * features[:, 10]
            - 0.65 * features[:, 12]
            - 0.10
        )
        return self.head(features) + prior[:, None]


def top_actions(policy, plans):
    p = policy(plans).detach()
    return sorted(range(len(plans)), key=lambda i: -float(p[i]))[:2]


def select(scorer, plans, margin=0.0):
    if not plans:
        return "Keep"
    d = scorer(plans).detach().min(dim=1).values
    best = int(d.argmax())
    return plans[best]["name"] if float(d[best]) > margin else "Keep"
