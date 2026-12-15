"""D1悪化例を集計し、局所点だけ戻す診断で寄与を検算する。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from utils.compress.ply_io import read_ply_xyz

from .measure import SOURCE, decoded, membership, tables
from .spatial import mean, sq_nearest


def describe(rows):
    forward_modes = Counter()
    axes = Counter()
    summaries = {}
    for r in rows:
        c = r["causal"]
        x, y = c["forward_delta"] > 0, c["reverse_delta"] > 0
        forward_modes[
            "both" if x and y else ("forward_only" if x else "reverse_only")
        ] += 1
        axes[f"{c['base_axis']}→{c['new_axis']}"] += 1
    for degrees in (120, 135, 150):
        k = f"rim{degrees}"
        # 境界にある点の割合との比を算出し、損失の点数比と区別する。
        rate = []
        fractions = []
        population = []
        for r in rows:
            c = r["causal"]
            if c["forward_damage"] > 0 and c[k + "_count"] > 0:
                a = c[k + "_damage"] / c["forward_damage"]
                b = c[k + "_count"] / c["forward_count"]
                rate.append(a / b)
                fractions.append(a)
                population.append(b)
        summaries[str(degrees)] = dict(
            median_enrichment=float(np.median(rate)) if rate else None,
            median_damage_share=float(np.median(fractions)) if rate else None,
            median_population_share=float(np.median(population)) if rate else None,
        )
    forward_worse = [r["causal"] for r in rows if r["causal"]["forward_delta"] > 0]
    rev_worse = [r["causal"] for r in rows if r["causal"]["reverse_delta"] > 0]
    return dict(
        n=len(rows),
        direction=dict(forward_modes),
        max_axis=dict(axes),
        d2_improved=sum(r["label"]["delta_d2"] < 0 for r in rows),
        boundary=summaries,
        median_gross_damage_top10=float(
            np.median([r["causal"]["gross_top10_share"] for r in rows])
        ),
        forward_holes_net_positive={
            **{
                str(radius): sum(
                    c[f"hole_{radius}_opened"] > c[f"hole_{radius}_closed"]
                    for c in forward_worse
                )
                for radius in (0.75, 1.25)
            },
            "1.0": sum(
                c["forward_opened"] > c["forward_closed"] for c in forward_worse
            ),
        },
        forward_worse=len(forward_worse),
        reverse_worse=len(rev_worse),
        reverse_added_positive=sum(c["reverse_new_load"] > 0 for c in rev_worse),
        reverse_removed_positive=sum(c["reverse_removed_load"] > 0 for c in rev_worse),
        reverse_added_dominant=sum(
            c["reverse_new_load"] > c["reverse_removed_load"] for c in rev_worse
        ),
        tangent_ratio_added=float(
            np.median(
                [
                    c["added_tangent2"] / c["added_r2"]
                    for c in rev_worse
                    if c["added_r2"] > 0
                ]
            )
        )
        if any(c["added_r2"] > 0 for c in rev_worse)
        else None,
    )


def exact(xyz, points, gt_tree):
    d1, _ = sq_nearest(cKDTree(points), xyz)
    d2, _ = sq_nearest(gt_tree, points)
    return [mean(d1), mean(d2)]


def undo_of_case(row, sources, output):
    k = row["key"]
    root = SOURCE / k["cohort"] / "cases" / k["frame"] / str(k["width"])
    base = read_json(root / "base.json")
    from experiments.route9_count_joint.collect import sign_key

    trial = read_json(root / (sign_key(k["a"], k["b"]) + ".json"))
    xyz = np.unique(read_ply_xyz(sources[k["frame"]]["source"]), axis=0)
    gt_tree = cKDTree(xyz)
    before, after = decoded(base["row"]), decoded(trial["row"])
    q = k["width"]
    origin = base["signature"]["origin"]
    start, end = exact(xyz, before, gt_tree), exact(xyz, after, gt_tree)
    axis = row["causal"]["new_axis"]
    variants = {}
    if axis == "forward":
        old_d, old_i = sq_nearest(cKDTree(before), xyz)
        new_d, _ = sq_nearest(cKDTree(after), xyz)
        harmed = new_d - old_d
        removed = np.flatnonzero(~membership(after, before, q, origin))
        weights = np.bincount(
            old_i, weights=np.maximum(harmed, 0.0), minlength=len(before)
        )
        # 厳密に距離が悪化したGT点は、旧最近傍を一つも保持していない。
        if np.any((harmed > 1e-8) & membership(after, before, q, origin)[old_i]):
            raise ValueError("被覆悪化の最近傍の因果整合性が成立しない")
        n = max(1, len(removed) // 10)
        focused = removed[np.argsort(weights[removed])[-n:]]
        control = removed[np.linspace(0, len(removed) - 1, n, dtype=np.int64)]
        for key, i in (("targeted_restore", focused), ("uniform_restore", control)):
            variants[key] = exact(xyz, np.concatenate((after, before[i])), gt_tree)
    else:
        added = np.flatnonzero(~membership(before, after, q, origin))
        if not len(added):
            return dict(
                row["key"],
                axis=axis,
                before=start,
                after=end,
                unavailable="no_added_points",
            )
        score, _ = sq_nearest(gt_tree, after[added])
        n = max(1, len(added) // 10)
        focused = added[np.argsort(score)[-n:]]
        control = added[np.linspace(0, len(added) - 1, n, dtype=np.int64)]
        for key, i in (("targeted_remove", focused), ("uniform_remove", control)):
            keep = np.ones(len(after), dtype=bool)
            keep[i] = False
            variants[key] = exact(xyz, after[keep], gt_tree)
    result = dict(
        row["key"],
        axis=axis,
        before=start,
        after=end,
        edited=n,
        counterfactual=variants,
        reference="GTを用いた事後の座標単位診断。実streamや合法なcount調整ではない。",
    )
    atomic_json(output, result)
    return result


def explain(run):
    all_rows = list(tables(run))
    if len(all_rows) != 160:
        raise ValueError("候補の収集が未完了")
    rows = [r for r in all_rows if r["key"]["cohort"] == "study"]
    worse = [r for r in rows if r["causal"]["symmetric_delta"] > 1e-8]
    groups = dict(
        all=describe(worse),
        at_2_25=describe([r for r in worse if r["key"]["width"] == 2.25]),
        at_3_0=describe([r for r in worse if r["key"]["width"] == 3.0]),
        tradeoff=describe([r for r in worse if r["label"]["delta_d2"] < 0]),
    )
    signs = {}
    for width in (2.25, 3.0):
        for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            candidates = [
                r
                for r in rows
                if (r["key"]["width"], r["key"]["a"], r["key"]["b"]) == (width, a, b)
            ]
            if candidates:
                pairing = sorted(
                    candidates, key=lambda r: r["causal"]["symmetric_delta"]
                )
                if (
                    pairing[0]["causal"]["symmetric_delta"]
                    < 0
                    < pairing[-1]["causal"]["symmetric_delta"]
                ):
                    signs[f"{width}/{a}/{b}"] = [pairing[0], pairing[-1]]
    sources = {
        x["entry"]["id"]: x["entry"]
        for x in read_json(SOURCE / "study/protected/protocol.json")["train"]
    }
    controls = {}
    for axis in ("forward", "reverse"):
        group = [r for r in worse if r["causal"]["new_axis"] == axis]
        if group:
            example = max(group, key=lambda r: r["causal"]["symmetric_delta"])
            controls[axis] = undo_of_case(
                example, sources, run / f"counterfactual_{axis}.json"
            )
    report = dict(
        primary=len(rows),
        half=len(all_rows) - len(rows),
        mpeg_pair_verified=sum(
            r["causal"]["mpeg_directional_log_present"] for r in all_rows
        ),
        mseF_verified=len(all_rows),
        worse=groups,
        cohort_breakdown={
            kind: dict(
                d1_worse=sum(
                    r["causal"]["symmetric_delta"] > 1e-8
                    for r in all_rows
                    if r["key"]["cohort"] == kind
                ),
                d1_better=sum(
                    r["causal"]["symmetric_delta"] < -1e-8
                    for r in all_rows
                    if r["key"]["cohort"] == kind
                ),
            )
            for kind in ("study", "half_width")
        },
        same_action_opposite=signs,
        counterfactual=controls,
    )
    atomic_json(run / "geometry_summary.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    explain(p.parse_args().run)


if __name__ == "__main__":
    main()
