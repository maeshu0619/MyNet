"""Actual教師の小標本で代理特徴を校正し、別系列で採択を比較する。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json

FIT = {"loot", "redandblack"}
CALIBRATE = {"BlueBackpack"}
UPDATES = 12


def series(case):
    return case["candidates"][0]["frame"].split("_")[1]


def arrays(candidates):
    # 物理bits・MPEG値・Original GTは特徴に使用しない。
    return np.array(
        [
            [*r["proxy_psnr_delta"], r["recomputed_float_nll_delta"] / r["anchor_n2"]]
            for r in candidates
        ]
    )


def labels(candidates):
    if any(r["observed_lograte"] is None for r in candidates):
        raise ValueError("訓練・校正に補間範囲外の点が含まれる")
    return np.array([r["observed_lograte"] for r in candidates])


def fit(cases):
    grouped = [c["candidates"] for c in cases]
    rows = [r for group in grouped for r in group]
    x_raw = arrays(rows)
    y = labels(rows)
    x_scale = np.maximum(x_raw.std(axis=0), 1e-8)
    x_center = x_raw.mean(axis=0)
    x_std = (x_raw - x_center) / x_scale
    x = np.c_[x_std, np.ones(len(x_raw))]
    weights = np.linalg.solve(x.T @ x + np.diag([2.0, 2.0, 2.0, 0.0]), x.T @ y)
    torch.manual_seed(247)
    model = torch.nn.Linear(3, 2, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(weights[:-1].T))
        model.bias.copy_(torch.from_numpy(weights[-1]))
    t = torch.from_numpy(x_std)
    target = torch.from_numpy(y)
    pair_winner, pair_loser = [], []
    start = 0
    for group in grouped:
        quality = labels(group).max(axis=1)
        for i, vi in enumerate(quality):
            for j, vj in enumerate(quality):
                if vi < vj:
                    pair_winner.append(start + i)
                    pair_loser.append(start + j)
        start += len(group)
    adam = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=1e-4)
    log = []
    for h in range(UPDATES):
        adam.zero_grad()
        y_hat = model(t)
        loss = smooth_l1_loss(y_hat, target, beta=0.2)
        worst = y_hat.amax(dim=1)
        # 同一状態の比較だけを更新に使い、異なる系列の順位を混ぜない。
        ranking = torch.nn.functional.softplus(
            10 * (worst[pair_winner] - worst[pair_loser])
        ).mean()
        objective = loss + ranking / 10
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if not torch.isfinite(norm):
            raise ValueError("非有限勾配")
        adam.step()
        log.append(
            dict(
                step=h + 1,
                loss=float(loss),
                ranking=float(ranking),
                gradient=float(norm),
            )
        )
    after = np.vstack((model.weight.detach().numpy().T, model.bias.detach().numpy()))
    return weights, after, log, x_center, x_scale


def compare(cases, calibration, weights, x_center, x_scale):
    def predict(rows):
        x = (arrays(rows) - x_center) / x_scale
        return np.c_[x, np.ones(len(x))] @ weights

    gaps = [labels(c["candidates"]) - predict(c["candidates"]) for c in calibration]
    # 事前の別系列で過大評価を軸別に控除する。
    offset = np.maximum(0, np.concatenate(gaps).max(axis=0))
    decisions = []
    for c in cases:
        rows = c["candidates"]
        estimate = predict(rows)
        worst = estimate.max(axis=1)
        index = int(np.argmin(worst))
        calibrated = (estimate + offset).max(axis=1)
        j = int(np.argmin(calibrated))
        decisions.append(
            dict(
                series=series(c),
                q=rows[0]["q"],
                predictions=estimate.tolist(),
                raw=rows[index] if worst[index] < 0 else None,
                calibrated=rows[j] if calibrated[j] < 0 else None,
                oracle=c["oracle_worst_lograte"],
            )
        )
    return dict(offset=offset.tolist(), decisions=decisions)


def evaluate(decisions, key):
    rows = [d[key] for d in decisions if d[key] is not None]
    valid = [r for r in rows if r["observed_lograte"] is not None]
    success = sum(max(r["observed_lograte"]) < 0 for r in valid)
    regrets = [
        (max(d[key]["observed_lograte"]) if d[key] else 0.0) - d["oracle"]
        for d in decisions
        if d[key] is None or d[key]["observed_lograte"] is not None
    ]
    return dict(
        states=len(decisions),
        adopted=len(rows),
        success=success,
        false_accept=len(valid) - success,
        outside_support=len(rows) - len(valid),
        mean_regret=float(np.mean(regrets)) if regrets else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--extra", type=Path)
    args = p.parse_args()
    cases = read_json(args.run / "proxy_audit.json")["conditions"]
    if args.extra:
        cases += read_json(args.extra / "proxy_audit.json")["conditions"]
    train = [c for c in cases if series(c) in FIT]
    calibration = [c for c in cases if series(c) in CALIBRATE]
    testing = [c for c in cases if series(c) not in FIT | CALIBRATE]
    zero, learned, log, center, scale = fit(train)
    result = dict(
        fit=sorted(FIT),
        calibration=sorted(CALIBRATE),
        history=log,
        holdout=sorted(set(map(series, testing))),
        config=dict(candidates=3, seed=247, updates=UPDATES, clip=2.0),
        scaling=dict(center=center.tolist(), scale=scale.tolist()),
    )
    for name, coefficient in (("ridge", zero), ("paired", learned)):
        r = compare(testing, calibration, coefficient, center, scale)
        r["coefficient"] = coefficient.tolist()
        r.update(
            {
                key + "_metrics": evaluate(r["decisions"], key)
                for key in ("raw", "calibrated")
            }
        )
        result[name] = r
    result["keep_mean_regret"] = float(
        -np.mean([c["oracle_worst_lograte"] for c in testing])
    )
    atomic_json(args.run / "rank_audit.json", result)


if __name__ == "__main__":
    main()
