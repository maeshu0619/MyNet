"""保護済みPlanに対するD1/D2の差を推定し、上位選択を校正する。"""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from experiments.route9_precision.learner import save
from utils.bdrate.io import sha256

from . import plan
from .candidates import DIM

TRIALS = (
    ("huber_full", 309, "huber", True),
    ("top_full", 309, "top", True),
    ("top_existing", 309, "top", False),
    ("top_seed", 1171, "top", True),
)
GATE = 0.08


class DeltaHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(DIM, 24), nn.SiLU(), nn.Linear(24, 2))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return self.body(x)


def load(path):
    payload = torch.load(path, map_location="cpu")
    if payload["base_hash"] != plan.SHA:
        raise ValueError("初期checkpointのハッシュ不一致")
    model = DeltaHead().eval()
    model.load_state_dict(payload["model"])
    model.gate = payload.get("gate", GATE)
    return model, payload["trial"]


def groups(paths, rich=True, parent_moves=False):
    out = []
    for f in paths:
        item = read_json(f)
        values = [
            r
            for r in item["samples"]
            if r["y"] is not None
            and (rich or r["action"]["proposer"] == "existing")
            and (not parent_moves or r["action"]["proposer"] != "cover_grid")
        ]
        if values:
            out.append(
                dict(
                    source=item["frame"],
                    q=item["voxel"],
                    x=torch.tensor([x["x"] for x in values], dtype=torch.float32),
                    y=torch.tensor([x["y"] for x in values], dtype=torch.float32),
                )
            )
    return out


def top_penalty(pred, true):
    utility = torch.cat((pred.new_zeros(1), -pred.amax(1)))
    reward = torch.cat((true.new_zeros(1), -true.amax(1)))
    ranked = utility.detach().argsort(descending=True)[:3]
    optimum = int(reward.argmax())
    regret = (reward[optimum] - reward[ranked]).clamp_min(0.0)
    hinge = F.softplus((utility[ranked] - utility[optimum]) / 0.22) * regret
    expected = -((utility / 0.22).softmax(0) * reward).sum()
    return hinge.mean() + 0.5 * expected


def local_rank_loss(pred, true):
    # 大きく悪化する候補も負例に残すが、採択境界近くの順位を重く扱う。
    raw = F.smooth_l1_loss(pred, true, beta=0.06, reduction="none").mean(1)
    weight = 0.12 / (0.12 + true.abs().amax(1))
    regression = (raw * weight).sum() / weight.sum()
    u = torch.cat((pred.new_zeros(1), -pred.amax(1)))
    y = torch.cat((true.new_zeros(1), -true.amax(1)))
    i, j = torch.where((y[:, None] - y[None, :] > 0.015) & (y[:, None] > -0.06))
    if not len(i):
        return regression
    gaps = (y[i] - y[j]).clamp(max=0.12)
    ranking = (gaps * F.softplus((u[j] - u[i]) / 0.08)).mean()
    return regression + ranking


def score(model, bank):
    metrics = []
    with torch.no_grad():
        for state in bank:
            y = state["y"]
            estimate = model(state["x"])
            true = torch.cat((y.new_zeros(1), -y.amax(1)))
            util = torch.cat((y.new_zeros(1), -estimate.amax(1)))
            j = int(util.argmax())
            pairs = true[:, None] - true[None, :]
            a, b = torch.where(pairs > 0.015)
            rank = None
            if len(a):
                diff = util[a] - util[b]
                rank = float((diff.gt(0).float() + 0.5 * diff.eq(0).float()).mean())
            metrics.append(
                dict(
                    frame=state["source"],
                    q=state["q"],
                    predicted_gain=float(util[j]),
                    true_gain=float(true[j]),
                    true_axes=[float(z) for z in (y[j - 1] if j else y.new_zeros(2))],
                    mean_abs_error=float((estimate - y).abs().mean()),
                    rank=rank,
                    top_probs=[float((util / 0.22).softmax(0)[true > 0].sum())],
                    energy_over_anchor=float(true.max()),
                )
            )
    return metrics


def aggregate(metrics, gate=GATE):
    metrics = [
        dict(
            m,
            reward=m["true_gain"] if m["predicted_gain"] > gate else 0.0,
            changed=m["predicted_gain"] > gate,
        )
        for m in metrics
    ]
    mean = lambda key: float(np.mean([m[key] for m in metrics if m[key] is not None]))
    return dict(
        states=len(metrics),
        regret=mean("energy_over_anchor") - mean("reward"),
        reward=mean("reward"),
        accuracy=mean("rank"),
        false_select=float(
            np.mean([m["changed"] and m["reward"] <= 0 for m in metrics])
        ),
        positive=float(np.mean([m["reward"] > 0 for m in metrics])),
        changed=mean("changed"),
        maximum_gain=mean("energy_over_anchor"),
        prob_of_improvement=float(np.mean([m["top_probs"][0] for m in metrics])),
    )


def calibrate(folds):
    # 形状単位の学習外予測でのみ閾値を選び、片方だけの改善では緩和しない。
    result = []
    for gate in (0.0, 0.015, 0.035, 0.055, GATE):
        used = [v for v in folds if v["predicted_gain"] > gate]
        axes = (
            np.sum([v["true_axes"] for v in used], axis=0).tolist()
            if used
            else [0.0, 0.0]
        )
        result.append(dict(gate=gate, axes=axes, **aggregate(folds, gate)))
    valid = [
        r
        for r in result
        if r["reward"] > 0
        and max(r["axes"]) < 0
        and 0.0 < r["changed"]
        and r["false_select"] / r["changed"] <= 0.25
    ]
    best = max(valid, key=lambda r: (r["reward"], r["gate"]), default=None)
    return best["gate"] if best else GATE, result


def fit(bank, trial, updates, existing=None, start=None):
    name, seed, objective, _ = trial[:4]
    torch.manual_seed(seed)
    model = DeltaHead()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.012)
    history = []
    if start is not None:
        model.load_state_dict(start["model"])
        opt.load_state_dict(start["optimizer"])
        torch.set_rng_state(start["rng"])
        history = list(start["history"])
    if existing is not None:
        model.load_state_dict(existing["model"])
        opt.load_state_dict(existing["optimizer"])
        torch.set_rng_state(existing["rng"])
        history = list(existing["history"])
    for step in range(len(history) + 1, updates + 1):
        ids = torch.randperm(len(bank))[: min(8, len(bank))].tolist()
        loss = 0.0
        for i in ids:
            item = bank[i]
            y = item["y"]
            pred = model(item["x"])
            huber = F.smooth_l1_loss(pred, y, beta=0.25)
            if objective == "local_rank":
                loss = loss + local_rank_loss(pred, y)
            else:
                loss = loss + (
                    huber
                    if objective == "huber"
                    else 0.7 * huber + top_penalty(pred, y)
                )
        opt.zero_grad()
        loss = loss / len(ids)
        loss.backward()
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
        )
        opt.step()
        history.append(
            dict(
                step=step,
                loss=float(loss.detach()),
                gradient_l2=norm,
                **aggregate(score(model, bank))
            )
        )
    return (
        model.eval(),
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            history=history,
            trial=trial,
            base_hash=plan.SHA,
        ),
    )


def run(output, trial, updates, extension=None):
    torch.set_num_threads(2)
    start = time.perf_counter()
    paths = sorted((output / "bank").glob("*.json"))
    if extension is not None:
        paths += sorted((output / "bank_follow").glob("*.json"))
    fingerprints = {str(p): sha256(p) for p in paths}
    parent_moves = len(trial) > 4 and trial[4]
    bank = groups(paths, trial[3], parent_moves)
    if len(bank) < 4:
        raise ValueError("実測訓練状態が不足")
    folder = output / "training" / trial[0]
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pth"
    previous = (
        torch.load(checkpoint, map_location="cpu") if checkpoint.exists() else None
    )
    if previous is not None and (
        previous["bank_hashes"] != fingerprints
        or previous["trial"] != trial
        or previous["base_hash"] != plan.SHA
    ):
        raise ValueError("再開時の訓練データ・設定・参照checkpoint不一致")
    warm = torch.load(extension, map_location="cpu") if extension else None
    if warm is not None and (
        warm["trial"][1] != trial[1]
        or warm["trial"][3] != trial[3]
        or warm["base_hash"] != plan.SHA
    ):
        raise ValueError("追加更新の参照モデル不一致")
    head, weights = fit(bank, trial, updates, previous, warm)
    weights["bank_hashes"] = fingerprints
    folds = []
    for frame in sorted({r["source"] for r in bank}):
        available = [r for r in bank if r["source"] != frame]
        fold_start = None
        if warm is not None:
            old_bank = groups(sorted((output / "bank").glob("*.json")), trial[3])
            _, fold_start = fit(
                [r for r in old_bank if r["source"] != frame],
                warm["trial"],
                len(warm["history"]),
            )
        model, _ = fit(available, trial, updates, start=fold_start)
        out = score(model, [r for r in bank if r["source"] == frame])
        folds += out
    gate, thresholds = calibrate(folds) if parent_moves else (GATE, [])
    weights["gate"] = gate
    if previous is None or (
        len(weights["history"]) != len(previous["history"])
        or gate != previous.get("gate", GATE)
    ):
        save(checkpoint, weights)
    out = dict(
        trial=trial,
        training=aggregate(score(head, bank), gate),
        heldout=aggregate(folds, gate),
        gate=gate,
        gate_comparison=thresholds,
        folds=folds,
        history=weights["history"],
        updates=len(weights["history"]),
        candidate_labels=sum(len(s["x"]) for s in bank),
        seconds=time.perf_counter() - start,
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
    )
    atomic_json(folder / "fit.json", out)
    print("FIT", trial[0], len(weights["history"]), out["heldout"], flush=True)
    return out


@torch.no_grad()
def choose(pool, head, rich=True, parent_moves=False):
    from .actual import order_rows

    rows = pool.generate(rich, parent_moves)
    if not rich and len(rows) > 1:
        # 既存候補の特徴は同じ被覆を使い、採点対象外の配置だけ生成しない。
        pool.backup_geometry()
    x = pool.encode(rows)
    ids = order_rows(rows, x)
    ids = [i for i in ids if rich or rows[i]["proposer"] == "existing"]
    ids = ids[:9] if rich else ids[:3]
    if not ids:
        return pool.anchor, dict(scored=1, expected=0.0)
    util = -head(torch.from_numpy(x[ids])).amax(1)
    j = int(util.argmax())
    choice = (
        rows[ids[j]] if float(util[j]) > getattr(head, "gate", GATE) else pool.anchor
    )
    return (
        choice,
        dict(
            scored=len(ids) + 1,
            expected=float(util[j]),
            type=choice.get("proposer", "anchor"),
        ),
    )
