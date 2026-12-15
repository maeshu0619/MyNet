"""系列を分けた短期教師あり対照と採択規則の校正を実行する。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from experiments.route9.run import atomic_json
from experiments.route9_count_joint.diagnose import auc
from experiments.route9_joint.common import read_json

from .data import archive, group_indices, labels, live
from .head import MODES, fit, forecast

METHODS = ("d1_only", "d2_only", "joint", "agreement", "upper90", "probability")
SERIES = ("longdress", "loot", "redandblack", "soldier")
THRESHOLDS = (0.55, 0.65, 0.75, 0.85, 0.95)
DEFAULT_STEPS = 12
SEED = 419


def truth(rows):
    raw = labels(rows).astype(np.float64)
    start = np.column_stack((raw[:, :2].max(axis=1), raw[:, 2]))
    end = np.column_stack((raw[:, 3:5].max(axis=1), raw[:, 5]))
    return np.log(end / start) * 100


def observed(rows):
    return np.asarray(
        [
            r["label"]["rd"] if r["label"]["rd"] is not None else [np.nan, np.nan]
            for r in rows
        ]
    )


def choose(method, estimate, votes, residuals, threshold=1.0):
    if method in ("d1_only", "d2_only"):
        axis = 0 if method == "d1_only" else 1
        sorted_values = estimate[:, axis]
        candidates = np.flatnonzero(sorted_values < 0)
    elif method == "probability":
        if not len(residuals):
            return None
        predictions = estimate[:, None, :] + residuals[None, :, :]
        probabilities = np.mean(np.max(predictions, axis=2) < 0, axis=1)
        expected = predictions.mean(axis=1)
        candidates = np.flatnonzero(
            (probabilities >= threshold) & (np.max(expected, axis=1) < 0)
        )
        sorted_values = np.max(expected, axis=1)
    else:
        upper = estimate
        if method == "agreement":
            upper = np.maximum(estimate, np.max(votes, axis=0))
        elif method == "upper90":
            upper = estimate + np.maximum(
                0.0, np.quantile(np.max(residuals, axis=1), 0.9)
            )
        sorted_values = np.max(upper, axis=1)
        candidates = np.flatnonzero(sorted_values < 0)
    if not len(candidates):
        return None
    return int(candidates[np.argmin(sorted_values[candidates])])


def calibrate(calibrations):
    # 各校正系列の閾値比較には、その系列以外の残差分布だけを使う。
    results = {}
    for threshold in THRESHOLDS:
        good = bad = 0
        payoff = 0.0
        for i, (rows, pred) in enumerate(calibrations):
            residuals = np.concatenate(
                [truth(r) - y for j, (r, y) in enumerate(calibrations) if j != i]
            )
            raw = observed(rows)
            for ids in group_indices(rows):
                idx = choose(
                    "probability", pred[ids], pred[None, ids], residuals, threshold
                )
                if idx is None:
                    continue
                actual = raw[ids[idx]]
                if not np.isfinite(actual).all() or max(actual) > 0:
                    bad += 1
                elif max(actual) < 0:
                    good += 1
                    payoff += float(-max(actual))
        results[threshold] = dict(good=good, bad=bad, payoff=payoff)
    ready = [v for v in THRESHOLDS if results[v]["bad"] == 0 and results[v]["good"] > 0]
    value = max(ready, key=lambda t: (results[t]["payoff"], t)) if ready else 1.01
    return value, results


def decisions(rows, estimate, votes, cal, threshold, method):
    rd = observed(rows)
    out = []
    for ids in group_indices(rows):
        k = rows[ids[0]]["key"]
        selected = choose(method, estimate[ids], votes[:, ids], cal, threshold)
        idx = ids[selected] if selected is not None else None
        known = rd[ids][np.isfinite(rd[ids]).all(axis=1)]
        possible = min(0.0, min(np.max(known, axis=1))) if len(known) else None
        actual = rd[idx] if idx is not None else np.zeros(2)
        invalid = not np.isfinite(actual).all()
        out.append(
            dict(
                key={t: k[t] for t in ("cohort", "series", "frame", "width")},
                selected=None
                if idx is None
                else [rows[idx]["key"][t] for t in ("a", "b")],
                predicted=None if idx is None else estimate[idx].tolist(),
                actual=None if invalid else actual.tolist(),
                invalid=invalid,
                valid_candidates=len(known),
                best=possible,
                regret=float(max(actual) - possible)
                if not invalid and possible is not None
                else None,
                opportunities=[
                    list(rows[i]["key"][t] for t in ("a", "b"))
                    for i in ids
                    if np.isfinite(rd[i]).all() and max(rd[i]) < 0
                ],
            )
        )
    return out


def summary(items):
    usable = [x for x in items if not x["invalid"]]
    adopted = [x for x in usable if x["selected"] is not None]
    good = [x for x in adopted if max(x["actual"]) < 0]
    adverse = [x for x in adopted if max(x["actual"]) > 0]
    opportunities = sum(bool(x["opportunities"]) for x in items)
    regret = [x["regret"] for x in items if x["regret"] is not None]
    keep_regret = [-x["best"] for x in items if x["best"] is not None]
    return dict(
        count=len(items),
        decisions=items,
        accepted=sum(x["selected"] is not None for x in items),
        good=len(good),
        adverse=len(adverse),
        unmeasurable=len(items) - len(usable),
        adverse_d1=sum(x["actual"][0] > 0 for x in adopted),
        adverse_d2=sum(x["actual"][1] > 0 for x in adopted),
        opportunities=opportunities,
        missed=opportunities - len(good),
        harm_rate=(len(adverse) + len(items) - len(usable))
        / max(1, sum(x["selected"] is not None for x in items)),
        improvement_series=sorted({x["key"]["series"] for x in good}),
        mean_regret=float(np.mean(regret)) if regret else None,
        keep_regret=float(np.mean(keep_regret)) if keep_regret else None,
        mean_axes=np.mean([x["actual"] for x in usable], axis=0).tolist()
        if usable
        else None,
    )


def fit_fold(primary, mode, outer, calibration, root):
    train = [r for r in primary if r["key"]["series"] not in (outer, calibration)]
    control = [r for r in primary if r["key"]["series"] == calibration]
    torch.manual_seed(SEED)
    mod, state = fit(train, mode, SEED, DEFAULT_STEPS)
    start, _ = fit(train, mode, SEED, DEFAULT_STEPS, learned=False)
    folder = root / "folds" / mode / outer / calibration
    folder.mkdir(parents=True, exist_ok=True)
    # 初期値・訓練サンプル・更新時RNGとOptimizerを独自Checkpointへ保存。
    torch.save(
        dict(
            state,
            train=[r["key"] for r in train],
            calibration=calibration,
            evaluation=outer,
            seed=SEED,
        ),
        folder / "head.pth",
    )
    atomic_json(folder / "training.json", state["history"])
    (folder / "training.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in state["history"])
    )
    with (folder / "training.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(state["history"][0]))
        writer.writeheader()
        writer.writerows(state["history"])
    return mod, start, (control, forecast(mod, control)["rate"])


def results(root, include_new):
    rows = archive()
    primary = [r for r in rows if r["key"]["cohort"] == "study"]
    half = [r for r in rows if r["key"]["cohort"] == "half_width"]
    added = live(root / "new_actual") if include_new else []
    report = {}
    for mode in MODES:
        groups = ["primary", "half", "added_8i", "added_external"]
        metrics = {g: {} for g in groups}
        outcomes = {g: {m: [] for m in METHODS} for g in groups}
        if include_new:
            for g in groups:
                outcomes[g]["agreement_update0"] = []
        for outer in (*SERIES, "external"):
            if outer == "external" and not include_new:
                continue
            outs = {
                "primary": [r for r in primary if r["key"]["series"] == outer],
                "half": [r for r in half if r["key"]["series"] == outer],
                "added_8i": [r for r in added if r["key"]["series"] == outer],
                "added_external": [
                    r
                    for r in added
                    if outer == "external" and r["key"]["series"] not in SERIES
                ],
            }
            models, initial, calibration = zip(
                *[
                    fit_fold(primary, mode, outer, series, root)
                    for series in SERIES
                    if series != outer
                ]
            )
            cal = np.concatenate([truth(r) - pred for r, pred in calibration])
            threshold, audit = calibrate(calibration)
            atomic_json(
                root / "folds" / mode / outer / "calibration.json",
                dict(threshold=threshold, audit=audit),
            )
            for group, block in outs.items():
                if not block:
                    continue
                votes = [forecast(m, block) for m in models]
                rates = np.asarray([v["rate"] for v in votes])
                pred = rates.mean(axis=0)
                initial_votes = np.asarray(
                    [forecast(m, block)["rate"] for m in initial]
                )
                zero = initial_votes.mean(axis=0)
                metrics[group][outer] = performance(block, pred, zero, votes)
                for method in METHODS:
                    outcomes[group][method].extend(
                        decisions(block, pred, rates, cal, threshold, method)
                    )
                if include_new:
                    outcomes[group]["agreement_update0"].extend(
                        decisions(
                            block, zero, initial_votes, cal, threshold, "agreement"
                        )
                    )
        report[mode] = {
            g: dict(
                metrics=aggregate(metrics[g]),
                rules={m: summary(z) for m, z in outcomes[g].items() if z},
            )
            for g in groups
            if metrics[g]
        }
    atomic_json(
        root / ("results_with_new.json" if include_new else "results_frozen.json"),
        report,
    )
    if not include_new:
        freeze_choice(root, report)
    return report


def aggregate(folds):
    gathered = {
        k: [v[k] for v in folds.values() if v[k] is not None]
        for k in next(iter(folds.values()))
    }
    return dict(
        **{
            k: float(np.mean(values)) if values else None
            for k, values in gathered.items()
        },
        folds=folds
    )


def performance(rows, pred, zero, forecasts):
    y = truth(rows)
    ranks = []
    for ids in group_indices(rows):
        if np.std(pred[ids, 0]) > 0 and np.std(y[ids, 0]) > 0:
            ranks.append(float(spearmanr(pred[ids, 0], y[ids, 0])[0]))
    actual = labels(rows)
    if not forecasts[0]["directed"]:
        actual = np.column_stack(
            (actual[:, :2].max(1), actual[:, 2], actual[:, 3:5].max(1), actual[:, 5])
        )
    pivot = actual.shape[1] // 2
    before = np.mean([p["before"] for p in forecasts], axis=0)
    after = np.mean([p["after"] for p in forecasts], axis=0)
    return dict(
        d1_auc=auc(-pred[:, 0], y[:, 0] < 0),
        d2_auc=auc(-pred[:, 1], y[:, 1] < 0),
        d1_auc_update0=auc(-zero[:, 0], y[:, 0] < 0),
        d2_auc_update0=auc(-zero[:, 1], y[:, 1] < 0),
        both_auc=auc(-np.max(pred, axis=1), np.max(y, axis=1) < 0),
        rank_d1=float(np.mean(ranks)) if ranks else None,
        base_d1_mse_error=float(np.mean(abs(before[:, :-1] - actual[:, : pivot - 1]))),
        delta_d1_mse_error=float(
            np.mean(
                abs(
                    (after - before)[:, :-1]
                    - (actual[:, pivot:] - actual[:, :pivot])[:, :-1]
                )
            )
        ),
        delta_d2_mse_error=float(
            np.mean(
                abs((after - before)[:, -1] - (actual[:, -1] - actual[:, pivot - 1]))
            )
        ),
    )


def freeze_choice(root, report):
    eligible = []
    for mode, r in report.items():
        for method in ("agreement", "upper90", "probability", "joint"):
            a, h = (r[g]["rules"][method] for g in ("primary", "half"))
            if (
                not any(x["adverse"] or x["unmeasurable"] for x in (a, h))
                and len(a["improvement_series"]) >= 2
            ):
                eligible.append((a["mean_regret"] + h["mean_regret"], mode, method))
    receipt = dict(
        eligible=sorted(eligible),
        selection=min(eligible)[1:] if eligible else None,
        source_sha256=hashlib.sha256(
            (root / "results_frozen.json").read_bytes()
        ).hexdigest(),
        gate=dict(
            min_8i_improved_series=2, max_8i_adverse=0, max_8i_unmeasurable_selected=0
        ),
    )
    atomic_json(root / "preregistered.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--evaluate-new", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.evaluate_new:
        pin = read_json(a.run / "preregistered.json")
        if (
            hashlib.sha256((a.run / "results_frozen.json").read_bytes()).hexdigest()
            != pin["source_sha256"]
        ):
            raise ValueError("追加Actualの選択条件を事前確定していない")
    report = results(a.run, a.evaluate_new)
    if a.evaluate_new:
        selected = pin["selection"]
        score = (
            report[selected[0]]["added_8i"]["rules"][selected[1]] if selected else None
        )
        passed = bool(
            score
            and score["count"] == 4
            and len(score["improvement_series"])
            >= pin["gate"]["min_8i_improved_series"]
            and score["adverse"] <= pin["gate"]["max_8i_adverse"]
            and score["unmeasurable"] <= pin["gate"]["max_8i_unmeasurable_selected"]
        )
        atomic_json(
            a.run / "decision.json",
            dict(selection=selected, eligible_for_integration=passed, evaluation=score),
        )


if __name__ == "__main__":
    main()
