"""Original GTを特徴へ渡さず、未知系列でD1の改善方向を比較する。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.route9.run import atomic_json
from experiments.route9_count_joint.diagnose import auc, predict, ranks_update

from .measure import tables

BASIC = ("log_q", "n0_n1", "n1_n2", "n0_delta", "n1_delta")
SIDES = ("coverage_net", "proxy_reverse", "proxy_asymmetry", "proxy_symmetric")
HOLES = (
    "coverage_positive",
    "coverage_negative",
    "worst_patch",
    "uncovered_cells",
    "hole_delta_0.75",
    "hole_delta_1.0",
    "hole_delta_1.25",
)
RIM = ("boundary_net", "interior_net", "tangent_interp_net", "tangent_interp_boundary")


def mean_auc(auc_values):
    values = [a for a in auc_values if a is not None]
    return float(np.mean(values)) if values else None


def vectors(rows, keys):
    return np.asarray(
        [
            [{**r["features"]["basic"], **r["features"]["spatial"]}[k] for k in keys]
            for r in rows
        ]
    )


def targets(rows):
    return np.asarray([[r["label"]["delta_d1"], r["label"]["delta_d2"]] for r in rows])


def oof(values, x, query_x, mode=None):
    if mode == "learn_axes":
        # 訓練ラベルだけにGT方向別の誤差を使い、予測側は凍結Planの特徴を使う。
        g = values[:, :2]
        change = values[:, 2:4]
        before = np.maximum(g[:, 0], g[:, 1])
        after = g + change
        actual_d1 = np.max(after, axis=1) - before
        gain = values[:, 4]
        # 方向別MSE差を、同条件の等品質率差と同じ単位へ固定勾配で近似する。
        # スケールは訓練データでのみ求める。
        ratio = np.maximum(
            1e-9, np.dot(actual_d1, gain) / max(1e-12, np.dot(actual_d1, actual_d1))
        )
        y = values[:, [0, 1, 2, 3, 5]]
    else:
        ratio = None
        y = values
    padded = np.vstack((y, np.zeros((len(query_x), y.shape[1]))))
    xx = np.vstack((x, query_x))
    ref = np.arange(len(xx)) < len(y)
    estimate = predict(xx, padded, ref, ~ref)
    if mode == "learn_axes":
        initial, delta = estimate[:, :2], estimate[:, 2:4]
        d1 = (np.max(initial + delta, axis=1) - np.max(initial, axis=1)) * ratio
        return np.column_stack((d1, estimate[:, 4]))
    return estimate


def axis_labels(rows):
    return np.asarray(
        [
            [
                r["causal"][k] / r["key"]["width"] ** 2
                for k in (
                    "base_forward",
                    "base_reverse",
                    "forward_delta",
                    "reverse_delta",
                )
            ]
            + [r["label"]["delta_d1"], r["label"]["delta_d2"]]
            for r in rows
        ]
    )


def assess(train, test, keys, mode=None):
    x, xt = vectors(train, keys), vectors(test, keys)
    y, yt = targets(train), targets(test)
    groups = np.asarray([r["key"]["series"] for r in train])
    held_groups = np.asarray([r["key"]["series"] for r in test])
    yy = axis_labels(train) if mode == "learn_axes" else y
    folds = {}
    raw, guarded, consensus = [], [], []
    for group in sorted(set(held_groups)):
        ref = groups != group
        query = held_groups == group
        yq = yt[query]
        bare = oof(yy[ref], x[ref], xt[query], mode)
        # 外側の除外系列と、半量のActualラベルは校正に入れない。
        inner_over = []
        votes = [bare]
        for inner in sorted(set(groups[ref])):
            g = groups == inner
            fit = ref & ~g
            pred = oof(yy[fit], x[fit], x[g], mode)
            inner_over.extend(np.max(y[g] - pred, axis=1))
            votes.append(oof(yy[fit], x[fit], xt[query], mode))
        margin = max(0.0, float(np.quantile(inner_over, 0.90)))
        meta = [
            dict(r["key"], sign=[r["key"]["a"], r["key"]["b"]])
            for r, ok in zip(test, query)
            if ok
        ]
        raw.extend(ranks_update(meta, yq, bare, 0.0))
        guarded.extend(ranks_update(meta, yq, bare, margin))
        # 外側の系列を除外した全モデルで両軸改善と一致する候補のみを採択。
        consensus.extend(ranks_update(meta, yq, np.maximum.reduce(votes), 0.0))
        folds[group] = dict(
            d1_auc=auc(-bare[:, 0], yq[:, 0] < 0),
            d2_auc=auc(-bare[:, 1], yq[:, 1] < 0),
            both_auc=auc(-np.max(bare, axis=1), np.max(yq, axis=1) < 0),
            d1_sign_accuracy=float(np.mean((bare[:, 0] < 0) == (yq[:, 0] < 0))),
            d1_within_case_rank=rank_cases(meta, bare[:, 0], yq[:, 0]),
            margin=margin,
        )

    return dict(
        d1_auc=mean_auc(v["d1_auc"] for v in folds.values()),
        d2_auc=mean_auc(v["d2_auc"] for v in folds.values()),
        both_auc=mean_auc(v["both_auc"] for v in folds.values()),
        d1_sign_accuracy=float(
            np.mean([v["d1_sign_accuracy"] for v in folds.values()])
        ),
        d1_within_case_rank=mean_auc(v["d1_within_case_rank"] for v in folds.values()),
        series=folds,
        raw=summary(raw),
        calibrated=summary(guarded),
        consensus=summary(consensus),
    )


def rank_cases(meta, predicted, true):
    output = []
    states = {(r["frame"], r["width"]) for r in meta}
    for frame, q in states:
        idx = [i for i, r in enumerate(meta) if r["frame"] == frame and r["width"] == q]
        a, b = rankdata(predicted[idx]), rankdata(true[idx])
        if a.std() > 0 and b.std() > 0:
            output.append(float(np.corrcoef(a, b)[0, 1]))
    return mean_auc(output)


def summary(rows):
    return dict(
        cases=len(rows),
        selected=sum(r["accepted"] for r in rows),
        good=sum(max(r["actual"]) < 0 for r in rows),
        bad=sum(max(r["actual"]) > 0 for r in rows),
        d1_bad=sum(r["actual"][0] > 0 for r in rows),
        mean_regret=float(np.mean([r["regret"] for r in rows])),
        keep_regret=float(np.mean([-r["oracle"] for r in rows])),
        decisions=rows,
    )


def run_prediction(run):
    all_rows = list(tables(run))
    if len(all_rows) != 160:
        raise ValueError("全候補の分析を完了してから予測を検証する")
    primary = [r for r in all_rows if r["key"]["cohort"] == "study"]
    half = [r for r in all_rows if r["key"]["cohort"] == "half_width"]
    modes = {
        "counts": (BASIC, None),
        "sides": (BASIC + SIDES, None),
        "holes": (BASIC + SIDES + HOLES, None),
        "rim": (BASIC + SIDES + RIM, None),
        "all": (BASIC + SIDES + HOLES + RIM, None),
        "learn_axes_sides": (BASIC + SIDES, "learn_axes"),
        "learn_axes_holes": (BASIC + SIDES + HOLES, "learn_axes"),
        "learn_axes_rim": (BASIC + SIDES + RIM, "learn_axes"),
        "learn_axes": (BASIC + SIDES + HOLES + RIM, "learn_axes"),
    }
    report = {}
    for name, (keys, mode) in modes.items():
        report[name] = dict(
            primary=assess(primary, primary, keys, mode),
            half=assess(primary, half, keys, mode),
        )
    atomic_json(run / "predictions.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    run_prediction(p.parse_args().run)


if __name__ == "__main__":
    main()
