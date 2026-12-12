"""実測済み選択集合で回帰・順位・期待報酬勾配を比較する。"""
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from utils.bdrate.io import sha256

from . import plan
from .edits import WIDTH, active_width, identity


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        return torch.cat((x.new_zeros((1, 2)), self.head(x[1:])), dim=0)

    def utility(self, x):
        return -self(x).amax(1)


def supported(r, family, q):
    if q < 2:
        return active_width(family, q)
    if r.get("scope", 0) > 96 and family != "wide":
        return False
    return r["variant"] not in ("add", "count") or family == "add"


def dataset(files, family):
    output = []
    for path in files:
        d = read_json(path)
        q = d["voxel"]
        selected = [
            r
            for r in d["samples"]
            if r["y"] is not None and supported(r["action"], family, q)
        ]
        if not selected:
            continue
        x = torch.tensor(
            [[0.0] * WIDTH] + [r["x"] for r in selected], dtype=torch.float32
        )
        y = torch.tensor([[0.0, 0.0]] + [r["y"] for r in selected], dtype=torch.float32)
        phase = torch.tensor([1] + [r["phase"] for r in selected])
        output.append(
            dict(
                frame=d["frame"],
                x=x,
                y=y,
                phase=phase,
                file=str(path),
                new_actual=d["new_actual"],
            )
        )
    return output


def rank_loss(utility, reward):
    gain = reward[:, None] - reward[None, :]
    a, b = torch.where(gain > 0.015)
    if len(a) == 0:
        return utility.sum() * 0
    weights = (gain[a, b] / 0.15).clamp(0.1, 3.0)
    return (
        F.softplus(-(utility[a] - utility[b]) / 0.25) * weights
    ).sum() / weights.sum()


def policy_loss(utility, reward):
    p = (utility / 0.25).softmax(0)
    # 固定候補上の全期待値。過去の教師をon-policy標本とは見なさない。
    mean = (p.detach() * reward).sum()
    return -(p * (reward - mean)).sum()


def measure(model, rows, cutoff):
    ratios = []
    cost = []
    sign = []
    selected = []
    error = []
    win_probs = []
    group_precisions = []
    with torch.no_grad():
        for r in rows:
            x, y = r["x"], r["y"]
            estimate = model(x)
            utility = -estimate.amax(1)
            value = -y.amax(1)
            idx = int(utility.argmax())
            if utility[idx] <= cutoff:
                idx = 0
            chosen = y[idx]
            selected.append(chosen.tolist())
            cost.append(float(value.max() - value[idx]))
            error.extend((estimate[1:] - y[1:]).abs().mean(dim=1).tolist())
            a, b = torch.where((value[:, None] - value[None, :]) > 0.015)
            if len(a):
                dp = utility[a] - utility[b]
                group_precisions.append(
                    float((dp.gt(0).float() + 0.5 * dp.eq(0).float()).mean())
                )
            winners = value > 0
            if bool(winners.any()):
                win_probs.append(float((utility / 0.25).softmax(0)[winners].sum()))
            dual = chosen[0] < 0 and chosen[1] < 0
            ratios.append(float(dual))
            sign.extend(
                ((utility[1:] > cutoff) == winners[1:]).to(torch.float32).tolist()
            )
    avg = lambda xs: float(np.mean(xs)) if xs else None
    return dict(
        dual_gain_pick_rate=avg(ratios),
        rank=avg(group_precisions),
        regret=avg(cost),
        mae=avg(error),
        positive_prob=avg(win_probs),
        binary_accuracy=avg(sign),
        mean_selected_log_delta=np.mean(selected, axis=0).tolist()
        if selected
        else None,
    )


def stage_support(rows):
    data = [-r["y"][i].max().item() for r in rows for i in range(1, len(r["y"]))]
    local = [
        -r["y"][i].max().item()
        for r in rows
        for i in range(1, len(r["y"]))
        if r["phase"][i] >= 2
    ]
    return dict(
        count=len(data),
        dual_rate=float(np.mean(np.asarray(data) > 0)) if data else 0.0,
        local_dual_rate=float(np.mean(np.asarray(local) > 0)) if local else 0.0,
        reward_std=float(np.std(data)) if data else 0.0,
    )


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train(output, trial, updates, extended_from=None):
    start = time.perf_counter()
    name, seed, objective, family, margin = trial
    paths = sorted((output / "bank").glob("*.json"))
    if extended_from:
        paths += sorted((output / "bank_extension").glob("*.json"))
    if family == "fine_plus":
        paths += sorted((output / "bank_fine_plus").glob("*.json"))
    rows = dataset(paths, family)
    if len(rows) < 3:
        raise ValueError("実測の訓練状態が不足")
    folder = output / "training" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "checkpoint.pth"
    hashes = {str(p): sha256(p) for p in paths}
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = Ranker()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    observation = stage_support(rows)
    history = []
    phase = 1
    if path.exists():
        d = torch.load(path, map_location="cpu")
        if (
            d["trial"] != trial
            or d["bank_sha256"] != hashes
            or d["reference"] != plan.BASE_SHA
        ):
            raise ValueError("保存再開時の計画・観測・参照のどれかが異なる")
        model.load_state_dict(d["model"])
        opt.load_state_dict(d["optimizer"])
        torch.set_rng_state(d["rng"])
        history = d["history"]
        phase = d["phase"]
    elif extended_from is not None:
        d = torch.load(extended_from, map_location="cpu")
        if d["trial"][1:] != trial[1:] or d["reference"] != plan.BASE_SHA:
            raise ValueError("延長元の設定不一致")
        model.load_state_dict(d["model"])
        opt.load_state_dict(d["optimizer"])
        torch.set_rng_state(d["rng"])
        history = d["history"]
        phase = 4
    if not history:
        baseline = measure(model, rows, margin)
    else:
        baseline = history[0]["initial"]
    for step in range(len(history) + 1, updates + 1):
        parts = []
        for j in torch.randperm(len(rows))[: min(8, len(rows))].tolist():
            group = rows[j]
            active = group["phase"] <= phase
            if int(active.sum()) < 2:
                continue
            x, y = group["x"][active], group["y"][active]
            pred = model(x)
            h = F.smooth_l1_loss(pred[1:], y[1:], beta=0.25)
            if objective == "huber":
                parts.append(h)
            elif objective == "pair":
                parts.append(0.4 * h + rank_loss(-pred.amax(1), -y.amax(1)))
            else:
                parts.append(0.35 * h + policy_loss(-pred.amax(1), -y.amax(1)))
        if not parts:
            raise ValueError("この反復に測定済み合法候補がない")
        opt.zero_grad()
        loss = torch.stack(parts).mean()
        loss.backward()
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
        )
        opt.step()
        performance = measure(model, rows, margin)
        history.append(
            dict(
                step=step,
                phase=phase,
                loss=float(loss.detach()),
                gradient_l2=norm,
                rank=performance["rank"],
                positive_prob=performance["positive_prob"],
                validation_proxy=performance,
                initial=baseline if step == 1 else None,
            )
        )
        # 実測で両軸に改善例があり、測定済み候補を区別できる場合に探索段階を進める。
        if (
            phase == 1
            and step >= 10
            and observation["dual_rate"] >= 0.08
            and performance["rank"] >= 0.54
        ):
            phase = 2
        if (
            phase == 2
            and step >= 24
            and observation["local_dual_rate"] >= 0.08
            and performance["rank"] >= 0.55
        ):
            phase = 3
        save(
            path,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                update=step,
                phase=phase,
                history=history,
                trial=trial,
                bank_sha256=hashes,
                reference=plan.BASE_SHA,
            ),
        )
    result = dict(
        trial=trial,
        updates=len(history),
        seconds=time.perf_counter() - start,
        phase=phase,
        measured=sum(len(r["x"]) - 1 for r in rows),
        train_states=len(rows),
        checkpoint=str(path),
        checkpoint_sha256=sha256(path),
        support=observation,
        before=baseline,
        after=measure(model, rows, margin),
        clipped=sum(s["gradient_l2"] > 2 for s in history),
        phase_updates={v: sum(s["phase"] == v for s in history) for v in range(1, 5)},
    )
    atomic_json(folder / "training.json", result)
    atomic_json(folder / "history.json", history)
    print("TRAIN", name, len(history), phase, result["after"], flush=True)
    return result


@torch.no_grad()
def select(model, edits, family, margin):
    rows = list(edits.generate(family))
    if len(rows) == 1:
        return edits.anchor, dict(scored=1, probability=1.0, rounds=1)
    x = torch.from_numpy(edits.encode(rows))
    utility = model.utility(x)
    index = int(utility.argmax())
    if utility[index] <= margin:
        return (
            edits.anchor,
            dict(
                scored=len(rows),
                probability=float((utility / 0.25).softmax(0)[0]),
                rounds=1,
            ),
        )
    focused = rows[index]
    if not focused.get("scope") or focused.get("variant") in ("add", "count"):
        return (
            focused,
            dict(
                scored=len(rows),
                probability=float((utility / 0.25).softmax(0)[index]),
                rounds=1,
            ),
        )
    # 実測しない二巡目。採択候補の近傍だけを候補空間へ追加する。
    visited = {identity(r) for r in rows}
    extra = [
        r for r in edits.generate(family, around=focused) if identity(r) not in visited
    ]
    if extra:
        rows.extend(extra)
        utility = torch.cat(
            (utility, -model.head(torch.from_numpy(edits.encode(extra))).amax(1))
        )
        index = int(utility.argmax())
    return (
        rows[index],
        dict(
            scored=len(rows),
            probability=float((utility / 0.25).softmax(0)[index]),
            rounds=2,
        ),
    )
