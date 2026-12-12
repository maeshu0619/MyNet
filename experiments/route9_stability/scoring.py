"""同一状態の実測候補をまとめて回帰・順位学習する。"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.route9_online.proposal import Outcome
from experiments.route9_precision.edits import WIDTH

SPECS = ("huber", "rank_basic", "rank_full", "local_rank")
MARGIN = 0.04


def bank(payload):
    replay = payload["replay"]
    history = []
    for step in payload["history"]:
        for a in step["actions"]:
            if a["axes"] is not None:
                history.append((step, a))
    if len(replay) != len(history):
        raise ValueError("完全な旧replayが必要")
    output = {}
    for (x, y), (step, action) in zip(replay, history):
        if not torch.allclose(
            y, torch.tensor(action["axes"], dtype=y.dtype), atol=1e-7, rtol=1e-6
        ):
            raise ValueError("Actualラベルとreplayの対応が不一致")
        key = step["update"]
        row = output.setdefault(
            key, dict(frame=step["frame"], q=step["voxel"], step=key, x=[], y=[])
        )
        row["x"].append(x)
        row["y"].append(y)
    return [
        dict(r, x=torch.stack(r["x"]), y=torch.stack(r["y"])) for r in output.values()
    ]


def net(spec):
    if spec not in SPECS:
        raise ValueError(spec)
    return Outcome(spec != "rank_basic")


def features(x, spec):
    return x[:, :WIDTH] if spec == "rank_basic" else x


def objective(estimated, actual, spec):
    error = F.smooth_l1_loss(estimated, actual, beta=0.12, reduction="none").mean(1)
    if spec == "huber":
        return error.mean()
    target = -actual.amax(1)
    estimate = -estimated.amax(1)
    # 保持候補は正確に0。同じ条件のActual順位だけを比較する。
    target = torch.cat((target, target.new_zeros(1)))
    estimate = torch.cat((estimate, estimate.new_zeros(1)))
    advantage = target[:, None] - target[None, :]
    preferred = (advantage > 0.005) & ((target[:, None] >= 0) | (target[None, :] >= 0))
    pair = (estimate[:, None] - estimate[None, :])[preferred]
    rank = (
        (F.softplus(-pair / 0.08) * advantage[preferred].clamp(max=0.5)).mean()
        if pair.numel()
        else estimate.sum() * 0
    )
    weight = 1 + (actual.amax(1) < 0).to(error.dtype)
    if spec == "local_rank":
        # 極端な負例の絶対値より、採択境界付近のD1/D2を精密に学ぶ。
        weight = weight / (1 + actual.abs().amax(1) / 0.12)
    return (weight * error).sum() / weight.sum() + 0.30 * rank


def fit(rows, spec, seed=309, epochs=36, lr=0.002):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = net(spec)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        for _ in range(epochs):
            order = torch.randperm(len(rows)).split(16)
            for batch in order:
                costs = []
                for j in batch.tolist():
                    x, y = rows[j]["x"], rows[j]["y"]
                    costs.append(objective(model.model(features(x, spec)), y, spec))
                optimizer.zero_grad()
                torch.stack(costs).mean().backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 2.0, error_if_nonfinite=True
                )
                optimizer.step()
    return model


@torch.no_grad()
def prediction(model, spec, rows):
    return [dict(r, prediction=model.model(features(r["x"], spec))) for r in rows]


def assess(rows, offsets=(0.0, 0.0), margin=MARGIN, details=False):
    out = []
    for r in rows:
        y = r["y"]
        p = r["prediction"]
        gain = -y.amax(1)
        guessed = -(p + p.new_tensor(offsets)).amax(1)
        j = int(guessed.argmax())
        selected = j if float(guessed[j]) > margin else None
        reward = float(gain[selected]) if selected is not None else 0.0
        best = max(0.0, float(gain.max()))
        out.append(
            dict(
                frame=r["frame"],
                q=r["q"],
                step=r["step"],
                best=best,
                raw_best_index=j,
                selected=selected,
                reward=reward,
                regret=best - reward,
                d_mae=(p - y).abs().mean(0).tolist(),
                actual=y.tolist(),
                predicted=p.tolist(),
                risk_adjusted_gain=guessed.tolist(),
                offsets=list(offsets),
                margin=margin,
            )
        )
    hits = sum(r["reward"] > 0 for r in out)
    accepted = sum(r["selected"] is not None for r in out)
    stat = dict(
        states=len(out),
        opportunities=sum(r["best"] > 0 for r in out),
        hits=hits,
        accepts=accepted,
        errors=sum(r["selected"] is not None and r["reward"] < 0 for r in out),
        regret=float(np.mean([r["regret"] for r in out])),
        reward=float(np.mean([r["reward"] for r in out])),
        mae=np.mean([r["d_mae"] for r in out], axis=0).tolist(),
    )
    return (stat, out) if details else stat


def calibrate(rows):
    residual = []
    for r in rows:
        p = r["prediction"]
        j = int(p.amax(1).argmin())
        residual.append((r["y"][j] - p[j]).tolist())
    # 未知訓練形状の上位予測に対する経験的な過大評価量。閾値は引き下げない。
    return np.maximum(0.0, np.quantile(residual, 0.65, axis=0)).tolist()


def study(snapshot, output):
    torch.set_num_threads(2)
    p = torch.load(snapshot, map_location="cpu")
    rows = bank(p)
    frames = sorted({r["frame"] for r in rows})
    # 形状を跨ぐ評価。各外側foldの校正にも別の形状を割く。
    outer = [set(frames[i::3]) for i in range(3)]
    result = {}
    for spec in SPECS:
        raw, safe = [], []
        for test in outer:
            remaining = [f for f in frames if f not in test]
            calibration = set(remaining[::3])
            train = [r for r in rows if r["frame"] not in (test | calibration)]
            model = fit(train, spec)
            calibr = prediction(
                model, spec, [r for r in rows if r["frame"] in calibration]
            )
            predicted = prediction(model, spec, [r for r in rows if r["frame"] in test])
            raw.extend(assess(predicted, details=True)[1])
            safe.extend(assess(predicted, calibrate(calibr), details=True)[1])
        # fold単位の閾値を保ったまま集計する。
        def merge(entries):
            return dict(
                states=len(entries),
                opportunities=sum(r["best"] > 0 for r in entries),
                hits=sum(r["reward"] > 0 for r in entries),
                accepts=sum(r["selected"] is not None for r in entries),
                errors=sum(
                    r["selected"] is not None and r["reward"] < 0 for r in entries
                ),
                reward=float(np.mean([r["reward"] for r in entries])),
                regret=float(np.mean([r["regret"] for r in entries])),
                mae=np.mean([r["d_mae"] for r in entries], axis=0).tolist(),
            )

        result[spec] = dict(
            raw=merge(raw), safe=merge(safe), raw_rows=raw, risk_rows=safe
        )
        print(spec, result[spec]["raw"], result[spec]["safe"], flush=True)
    legacy = net("huber")
    legacy.load_state_dict(p["value"])
    out = dict(
        rows=len(rows),
        candidates=sum(len(r["y"]) for r in rows),
        frames=len(frames),
        legacy_end_in_sample=assess(prediction(legacy, "huber", rows), details=True),
        modes=result,
    )
    for spec in SPECS:
        # 最終の校正foldはモデル選択後も学習へ流用しない。
        calibration = set(frames[::4])
        model = fit([r for r in rows if r["frame"] not in calibration], spec)
        offsets = calibrate(
            prediction(model, spec, [r for r in rows if r["frame"] in calibration])
        )
        torch.save(
            dict(
                spec=spec,
                model=model.state_dict(),
                offsets=offsets,
                calibration=sorted(calibration),
                source=str(snapshot),
            ),
            output / (spec + ".pth"),
        )
    (output / "scoring.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    study(a.snapshot, a.output)
