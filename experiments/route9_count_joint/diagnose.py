"""系列を跨いで二軸のActual改善・悪化を識別できるか比較する。"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json

from .analyze import cases, grid
from .features import Geometry, PlanCoverage, decoded, structural


def make_table(run, plan_coverage=False):
    labels = []
    vectors = []
    for base, candidates in cases(run):
        header = base["signature"]
        geom = Geometry(
            decoded(
                base["row"]["actual"]["decoded_path"], header["origin"], base["width"]
            )
        )
        plan = PlanCoverage(grid(base["row"]), geom.before) if plan_coverage else None
        for c in candidates:
            if not c["valid"]:
                continue
            # このファイルは推論可能な情報だけを保持する。Actual結果は別表へ格納する。
            row = dict(
                frame=base["frame"],
                series=base["series"],
                width=base["width"],
                sign=c["sign"],
            )
            predictors = structural(
                base["row"]["actual"]["low"],
                *header["counts"],
                c["target"],
                base["width"],
            )
            after = decoded(
                c["row"]["actual"]["decoded_path"], header["origin"], base["width"]
            )
            features = dict(predictors, **geom.compare(after))
            if plan is not None:
                features.update(plan.compare(after))
            vectors.append(dict(row, features=features))
            labels.append(dict(row, axes=c["axes"]))
    prefix = "features_plan" if plan_coverage else "features"
    atomic_json(run / f"{prefix}.json", vectors)
    atomic_json(run / "rd_labels.json", labels)
    with (run / f"{prefix}.csv").open("w") as f:
        flat = [
            dict({k: v for k, v in r.items() if k != "features"}, **r["features"])
            for r in vectors
        ]
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    return vectors, labels


def predict(x, y, ref, query, alpha=16.0):
    scale = x[ref].std(0)
    scale[scale < 1e-12] = 1
    z = (x - x[ref].mean(0)) / scale
    z = np.clip(z, -5, 5)
    coefs = np.linalg.solve(
        z[ref].T @ z[ref] + alpha * np.eye(z.shape[1]),
        z[ref].T @ (y[ref] - y[ref].mean(0)),
    )
    return z[query] @ coefs + y[ref].mean(0)


def auc(scores, positives):
    n, m = int(positives.sum()), int((~positives).sum())
    if n == 0 or m == 0:
        return None
    return float((rankdata(scores)[positives].sum() - n * (n + 1) / 2) / (n * m))


def ranks_update(meta, truth, prediction, margin):
    observed = []
    for frame, width in sorted({(r["frame"], r["width"]) for r in meta}):
        idx = np.asarray(
            [
                i
                for i, r in enumerate(meta)
                if r["frame"] == frame and r["width"] == width
            ]
        )
        # 良い方を選ぶ基準は両軸のうち悪い方。正符号は等品質レートの悪化。
        ordered = sorted(idx, key=lambda i: max(prediction[i]))
        i = ordered[0]
        accept = max(prediction[i]) < -margin
        actual = truth[i] if accept else np.zeros(2)
        oracle = min(0.0, min(float(max(truth[j])) for j in idx))
        observed.append(
            dict(
                frame=frame,
                series=meta[i]["series"],
                width=width,
                available=len(idx),
                positive_available=oracle < 0,
                top_positive=max(truth[i]) < 0,
                sign=meta[i]["sign"],
                prediction=prediction[i].tolist(),
                accepted=bool(accept),
                actual=actual.tolist(),
                oracle=oracle,
                regret=float(max(actual) - oracle),
                top2_hit=any(max(truth[j]) < 0 for j in ordered[:2]),
            )
        )
    return observed


def evaluate(meta, y, keys, name):
    x = np.asarray([[r["features"][k] for k in keys] for r in meta])
    series = np.asarray([r["series"] for r in meta])
    predictions = np.zeros_like(y)
    loose, calibrated = [], []
    folds = {}
    for group in sorted(set(series)):
        ref, held = series != group, series == group
        pred = predict(x, y, ref, held)
        # 予測が実際より楽観的だった量を、外側の未学習系列を見ずに校正。
        over = []
        for inner_group in sorted(set(series[ref])):
            inner = series == inner_group
            estimate = predict(x, y, ref & ~inner, inner)
            over.extend(np.max(y[inner] - estimate, axis=1))
        margin = max(0.0, float(np.quantile(over, 0.90)))
        held_meta = [r for r, keep in zip(meta, held) if keep]
        loose.extend(ranks_update(held_meta, y[held], pred, 0.0))
        calibrated.extend(ranks_update(held_meta, y[held], pred, margin))
        predictions[held] = pred
        folds[group] = dict(
            margin=margin,
            both_auc=auc(-np.max(pred, axis=1), np.max(y[held], axis=1) < 0),
            d1_auc=auc(-pred[:, 0], y[held, 0] < 0),
            d2_auc=auc(-pred[:, 1], y[held, 1] < 0),
        )

    def summarize(rows):
        return dict(
            conditions=len(rows),
            with_positive=sum(r["positive_available"] for r in rows),
            top1=sum(r["top_positive"] for r in rows),
            top2=sum(r["top2_hit"] for r in rows),
            accepted=sum(r["accepted"] for r in rows),
            good=sum(max(r["actual"]) < 0 for r in rows),
            adverse=sum(max(r["actual"]) > 0 for r in rows),
            series_improved=sorted({r["series"] for r in rows if max(r["actual"]) < 0}),
            regret=float(np.mean([r["regret"] for r in rows])),
            keep_regret=float(np.mean([-r["oracle"] for r in rows])),
            choices=rows,
        )

    return dict(
        mode=name,
        keys=keys,
        series=folds,
        within_series_mean_auc={
            k: float(np.mean([v[k] for v in folds.values() if v[k] is not None]))
            for k in ("both_auc", "d1_auc", "d2_auc")
        },
        mae=np.mean(abs(predictions - y), axis=0).tolist(),
        naive=summarize(loose),
        conservative=summarize(calibrated),
    )


def diagnose(run, plan_coverage=False):
    stage1 = read_json(run / "stage1.json")
    if not stage1["gate"] and not stage1["within_width_signal"]:
        raise ValueError("共同調整の対照比較が第1段階の条件を満たしていない")
    x, labels = make_table(run, plan_coverage)
    meta = [r for r, v in zip(x, labels) if v["axes"] is not None]
    y = np.asarray([v["axes"] for v in labels if v["axes"] is not None])
    names = tuple(k for k in meta[0]["features"] if not k.startswith("plan_"))
    simple = [k for k in names if not k.startswith(("x3_", "sr_"))]
    structure = [k for k in names if not k.startswith("sr_")]
    coverage = [
        k for k in names if not k.endswith(("_normal", "_tangent", "_thickness"))
    ]
    modes = dict(
        simple=evaluate(meta, y, simple, "global_counts"),
        structure=evaluate(meta, y, structure, "counts_and_x3"),
        coverage=evaluate(meta, y, coverage, "SR_local_coverage"),
        geometry=evaluate(meta, y, names, "SR_coverage_and_local_surface"),
    )
    if plan_coverage:
        extra = [k for k in meta[0]["features"] if k.startswith("plan_")]
        modes["plan"] = evaluate(meta, y, simple + extra, "edited_X0_coverage")
        modes["combined"] = evaluate(
            meta, y, (*names, *extra), "SR_and_edited_X0_coverage"
        )
    winners = [
        k
        for k in modes
        if k != "simple"
        if modes[k]["within_series_mean_auc"]["both_auc"]
        > modes["simple"]["within_series_mean_auc"]["both_auc"]
        and not modes[k]["conservative"]["adverse"]
        and len(modes[k]["conservative"]["series_improved"]) >= 2
    ]
    local = {}
    for width in stage1["within_width_signal"]:
        at_width = np.asarray([r["width"] == width for r in meta])
        rows = [r for r, include in zip(meta, at_width) if include]
        local[str(width)] = {
            k: evaluate(rows, y[at_width], v["keys"], v["mode"])
            for k, v in modes.items()
        }
    result = dict(
        comparable=len(y),
        modes=modes,
        width_diagnostics=local,
        gate=bool(winners) and stage1["gate"],
        qualified=winners,
        preview="Actualの復号座標だけを特徴に使用。独立直接SRとの一致は別途測定。",
    )
    file = "stage2_plan_coverage.json" if plan_coverage else "stage2.json"
    atomic_json(run / file, result)
    print({k: r["within_series_mean_auc"] for k, r in modes.items()}, winners)


def confirm_transfer(run, confirmation):
    """半量候補に対して、対象系列を除いた主実験の回帰を比較する。"""
    train = read_json(run / "features_plan.json")
    labels = read_json(run / "rd_labels.json")
    train = [r for r, v in zip(train, labels) if v["axes"] is not None]
    y = np.asarray([v["axes"] for v in labels if v["axes"] is not None])
    x_new, labels_new = make_table(confirmation, plan_coverage=True)
    held = [r for r, v in zip(x_new, labels_new) if v["axes"] is not None]
    y_new = np.asarray([v["axes"] for v in labels_new if v["axes"] is not None])
    keys = read_json(run / "stage2_plan_coverage.json")["modes"]
    rows = {}
    for name in ("simple", "plan"):
        columns = keys[name]["keys"]
        x = np.asarray([[r["features"][k] for k in columns] for r in (*train, *held)])
        # predictは参照集合だけのyを使用する。半量候補のActualは選択確定後の照合だけに使う。
        padded_labels = np.vstack((y, np.zeros_like(y_new)))
        choices = []
        for group, info in keys[name]["series"].items():
            ref = np.asarray(
                [r["series"] != group for r in train] + [False] * len(held)
            )
            query_held = np.asarray([r["series"] == group for r in held])
            if not query_held.any():
                continue
            query = np.concatenate((np.zeros(len(train), dtype=bool), query_held))
            pred = predict(x, padded_labels, ref, query)
            meta = [r for r, include in zip(held, query_held) if include]
            unguarded = ranks_update(meta, y_new[query_held], pred, 0.0)
            guarded = ranks_update(meta, y_new[query_held], pred, info["margin"])
            choices.extend(
                dict(group=group, unguarded=u, guarded=g)
                for u, g in zip(unguarded, guarded)
            )
        rows[name] = choices
    atomic_json(confirmation / "transfer.json", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--plan-coverage", action="store_true")
    p.add_argument("--confirm", type=Path)
    a = p.parse_args()
    if a.confirm is not None:
        confirm_transfer(a.run, a.confirm)
    else:
        diagnose(a.run, a.plan_coverage)


if __name__ == "__main__":
    main()
