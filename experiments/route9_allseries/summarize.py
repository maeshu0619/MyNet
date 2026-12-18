"""曲線・階層別物理長・SR幾何を系列ごとに集計する。"""

import argparse
from collections import Counter
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.interpolate import Akima1DInterpolator
from scipy.spatial import cKDTree

from experiments.route8.rd import curves
from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9_d1_geometry.measure import check_mpeg, decoded
from experiments.route9_joint.common import read_json
from experiments.route9_patch_rd.rate import physical
from experiments.route9_rd_explore.run import get_grid
from utils.bdrate.io import read_vertices


def directional(source, tree, old, q):
    xyz = decoded(old)
    forward = np.square(cKDTree(xyz).query(source, workers=2)[0])
    reverse = np.square(tree.query(xyz, workers=2)[0])
    means = [float(forward.mean()), float(reverse.mean())]
    check_mpeg(old, means)
    return dict(
        d1_directions=means,
        d1_governing=int(np.argmax(means)),
        p95=[float(np.quantile(v, 0.95)) for v in (forward, reverse)],
        hole_rate=float(np.mean(forward > q * q)),
        off_rate=float(np.mean(reverse > q * q)),
    )


def structure(row, source, tree, q):
    x0 = get_grid(row)
    x2 = unique_rows(x0 // 4)
    data = {}
    for depth in range(3, 9):
        groups, masses = unique_rows(x2 // 2 ** (depth - 2), return_counts=True)
        child, rel = unique_rows(x2 // 2 ** (depth - 3)), 2
        if len(child):
            _, child_count = unique_rows(child // rel, return_counts=True)
        else:
            child_count = np.array([], dtype=int)
        data[f"x{depth}"] = dict(
            count=len(groups),
            single_child=int(sum(child_count == 1)),
            single_x2_descendant=int(sum(masses == 1)),
        )
    level, coarse = physical(row["actual"]["streams"][0])
    main = Path(row["actual"]["streams"][0]).stat().st_size * 8
    side = Path(row["actual"]["streams"][1]).stat().st_size * 8
    if main + side != row["bits"]:
        raise ValueError("物理bitsが不一致")
    return dict(
        n2=len(x2),
        hierarchy=data,
        payload_bits=level,
        coarse_bits=coarse,
        header_bits=main - coarse - sum(sum(level_) for level_ in level),
        side_bits=side,
        **directional(source, tree, row, q),
    )


def scores(value):
    result = []
    for metric in ("d1", "d2"):
        x = value[metric]["akima"]
        if x["status"] != "ok" or x.get("strict_status") == "invalid":
            return None
        result.append(x["bd_rate_percent"])
    return result


def quick_strict(rows):
    bits = np.array([r["bits"] for r in rows])
    for metric in ("d1_psnr", "d2_psnr"):
        q = np.array([r[metric] for r in rows])
        order = np.argsort(q)
        if np.any(np.diff(q[order]) <= 0) or np.any(np.diff(bits[order]) <= 0):
            return False
    return True


def fitted_gt(gt):
    return [fit(gt, metric) for metric in ("d1_psnr", "d2_psnr")]


def fit(rows, metric):
    q = np.array([r[metric] for r in rows])
    order = np.argsort(q)
    rate = np.array([r["bpp"] for r in rows])[order]
    return Akima1DInterpolator(q[order], np.log10(rate))


def strict_akima(gt, rows):
    result = []
    for g, metric in zip(gt, ("d1_psnr", "d2_psnr")):
        curve = fit(rows, metric)
        lo, hi = max(g.x[0], curve.x[0]), min(g.x[-1], curve.x[-1])
        if hi <= lo:
            return None
        result.append(
            float(
                100
                * (
                    10 ** ((curve.integrate(lo, hi) - g.integrate(lo, hi)) / (hi - lo))
                    - 1
                )
            )
        )
    return result


def oracle(gt, baseline, pools):
    a = curves(gt, baseline)
    reference = scores(a)
    target = (np.inf, np.inf)
    choices, assessed, valid = ["Keep"] * len(gt), 0, 0
    if not quick_strict(gt):
        return dict(
            curves=a,
            choices=choices,
            combinations=None,
            strict_valid=0,
            reason="GTの曲線がstrict評価条件外",
            raw_diagnostic=raw_oracle(gt, baseline, pools),
        )
    if reference is not None:
        target = max(reference), sum(reference)
    g = fitted_gt(gt)
    chosen = baseline
    for pack in product(*pools):
        rows = [r for _, r in pack]
        assessed += 1
        if not quick_strict(rows):
            continue
        b = strict_akima(g, rows)
        if b is None:
            continue
        valid += 1
        if reference is not None and not all(
            x <= y + 1e-10 for x, y in zip(b, reference)
        ):
            continue
        rank = (max(b), sum(b))
        if rank < target:
            chosen, target = rows, rank
            choices = [name for name, _ in pack]
    best = curves(gt, chosen)
    return dict(curves=best, choices=choices, combinations=assessed, strict_valid=valid)


def raw_oracle(gt, baseline, pools):
    """固定9点の非単調曲線を保持した補助診断。主評価には算入しない。"""
    if not all(len({r[m] for r in gt}) == len(gt) for m in ("d1_psnr", "d2_psnr")):
        return None
    g = fitted_gt(gt)
    axes = strict_akima(g, baseline)
    if axes is None:
        return None
    target = max(axes), sum(axes)
    chosen, choices = baseline, ["Keep"] * len(gt)
    for pack in product(*pools):
        rows = [row for _, row in pack]
        if not all(
            len({r[m] for r in rows}) == len(rows) for m in ("d1_psnr", "d2_psnr")
        ):
            continue
        b = strict_akima(g, rows)
        if b is None or not all(x <= y + 1e-10 for x, y in zip(b, axes)):
            continue
        rank = max(b), sum(b)
        if rank < target:
            target, chosen = rank, rows
            choices = [label for label, _ in pack]
    return dict(
        curves=curves(gt, chosen),
        choices=choices,
        evaluation_class="all-nine raw nonmonotone diagnostic",
    )


def write_rows(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", choices=("baseline", "all"), default="all")
    p.add_argument("--evaluation", type=Path)
    args = p.parse_args()
    run = args.run
    output = args.evaluation or run
    roster = read_json(run / "cohort.json")
    result, table, points = {}, [], []
    method_file = output / "network_selection.json"
    deployed = read_json(method_file) if method_file.exists() else {}
    baseline_only = args.stage == "baseline"
    for name, record in roster["records"].items():
        e = record["entry"]
        gt, a, b, d, pools = [], [], [], [], []
        before = []
        actual_counts = Counter()
        source = np.unique(read_vertices(e["source"])[0], axis=0)
        tree = cKDTree(source)
        for q in e["voxels"]:
            folder = run / "baselines" / name / str(q)
            base = read_json(folder / "baseline.json")
            anchor = base["anchor"]
            gt.append(base["native"])
            a.append(anchor)
            diagnostic = folder / "diagnostic.json"
            if not diagnostic.exists():
                atomic_json(diagnostic, structure(anchor, source, tree, q))
            before.append(read_json(diagnostic))
            candidates = [("Keep", anchor)]
            choose = {"rule": "Keep"}
            if not baseline_only:
                choose = read_json(run / "plans" / name / str(q) / "plans.json")
                for file in sorted((run / "actual" / name / str(q)).glob("*.json")):
                    value = read_json(file)
                    candidates.append((file.stem, value["row"]))
                    actual_counts[file.stem] += 1
            pools.append(candidates)
            options = dict(candidates)
            b.append(options[choose["rule"]])
            if deployed:
                d.append(options[deployed[name][str(q)]["choice"]])
            available = [("GT", gt[-1]), ("A", anchor)]
            if not baseline_only:
                available += [("B", b[-1])]
                if d:
                    available += [("D", d[-1])]
            for method, row in available:
                points.append(
                    dict(
                        dataset=e["dataset"],
                        series=name,
                        frame=e["id"],
                        q=q,
                        method=method,
                        bits=row["bits"],
                        bpp=row["bpp"],
                        D1=row["d1_psnr"],
                        D2=row["d2_psnr"],
                    )
                )
        info = dict(
            A=curves(gt, a), structure=before, actual_counts=dict(actual_counts)
        )
        if not baseline_only:
            info.update(B=curves(gt, b), C=oracle(gt, a, pools))
            if d:
                info["D"] = curves(gt, d)
        result[name] = info
        for method in ("A", "B", "C", "D"):
            if method not in info:
                continue
            data = info[method] if method != "C" else info[method]["curves"]
            for axis, pair in data.items():
                for interpolation, value in pair.items():
                    bd = value.get("bd_rate_percent")
                    valid = (
                        value["status"] == "ok"
                        and value.get("strict_status") != "invalid"
                    )
                    table.append(
                        dict(
                            dataset=e["dataset"],
                            series=name,
                            method=method,
                            metric=axis,
                            interpolation=interpolation,
                            strict_valid=valid,
                            bd_rate=bd,
                            gap_to_minus5=max(0.0, 5 + bd) if valid else None,
                            uniform_bits_gap=max(0.0, 100 * (1 - 0.95 / (1 + bd / 100)))
                            if valid
                            else None,
                        )
                    )
        print(
            name,
            {
                k: scores(v["curves"] if k == "C" else v)
                for k, v in info.items()
                if k in ("A", "B", "C", "D")
            },
            flush=True,
        )
    suffix = "_baseline" if baseline_only else ""
    atomic_json(output / f"summary{suffix}.json", result)
    write_rows(output / f"summary{suffix}.csv", table)
    write_rows(output / f"rd_points{suffix}.csv", points)


if __name__ == "__main__":
    main()
