"""系列別の正式BD-rate、非単調曲線、候補の改善余地を集計する。"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from experiments.route8.rd import curves
from experiments.route9.run import atomic_json
from experiments.route9_best.release import EVIDENCE, LOG
from experiments.route9.data import FrozenFrame
from experiments.route9.fast_environment import GLOBAL, digest
from experiments.route9_joint.common import read_json
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_precision.plan import DEVELOPMENT_FRAMES
from utils.compress.ply_io import read_ply_xyz

from .measure import CACHE

PREVIOUS = LOG / "route9_joint_prediction_20261215"


def strictly_valid(result):
    return result["status"] == "ok" and result.get("strict_status", "ok") == "ok"


def inverted_knots(rows, metric):
    # BD-rate実装と同じくPSNR順で、隣接するbitsが厳密増加かを見る。
    ordered = sorted(rows, key=lambda s: s[metric + "_psnr"])
    problem = []
    for a, b in zip(ordered, ordered[1:]):
        u, v = a[metric + "_psnr"], b[metric + "_psnr"]
        if (
            b["bits"] < a["bits"]
            or (b["bits"] == a["bits"] and v != u)
            or (v == u and a["bits"] != b["bits"])
        ):
            problem.append(
                dict(
                    q_low=a["voxel_size"],
                    q_high=b["voxel_size"],
                    low_psnr=u,
                    high_psnr=v,
                    low_bits=a["bits"],
                    high_bits=b["bits"],
                )
            )
    return problem


def oracle_candidate(anchor, candidates):
    # 同じbitsで両軸を悪化させない既測定候補のみ。推論には使用しない。
    options = {
        (r["bits"], r["d1_psnr"], r["d2_psnr"]): r
        for r in candidates
        if r["bits"] == anchor["bits"]
        and min(r["d1_psnr"] - anchor["d1_psnr"], r["d2_psnr"] - anchor["d2_psnr"])
        >= 0.0
        and max(r["d1_psnr"] - anchor["d1_psnr"], r["d2_psnr"] - anchor["d2_psnr"])
        > 0.0
    }
    if not options:
        return anchor, len(options)
    return (
        max(
            options.values(),
            key=lambda r: min(
                r["d1_psnr"] - anchor["d1_psnr"], r["d2_psnr"] - anchor["d2_psnr"]
            ),
        ),
        len(options),
    )


def stats(base, candidate):
    return dict(
        formal=curves(base, candidate),
        nonmonotonic={
            m: {
                "reference": inverted_knots(base, m),
                "candidate": inverted_knots(candidate, m),
            }
            for m in ("d1", "d2")
        },
        mean_bits_change_pct=float(
            np.mean(
                [(a["bits"] / b["bits"] - 1.0) * 100 for a, b in zip(candidate, base)]
            )
        ),
    )


def run_8i():
    from experiments.route9_best.archive_audit import (
        MATRIX,
        RANKPAIR,
        RETENTION,
        archived,
        same_contract,
    )

    plan = read_json(PREVIOUS / "formal" / "protected" / "protocol.json")
    dev = [plan["train"][i] for i in DEVELOPMENT_FRAMES]
    results = []
    for group, cohort in (("fixed", plan["validation"]), ("development", dev)):
        for record in cohort:
            entry = record["entry"]
            frame = entry["id"]
            base = baseline_rows(record)
            anchor, head, ceiling, roots = [], [], [], []
            local = []
            for q in entry["voxels"]:
                formal = read_json(
                    PREVIOUS / "formal/points" / group / frame / f"q_{q}.json"
                )
                a = formal["reference"]
                anchor.append(a)
                head.append(formal["final"])
                roots.append(formal["root"])
                old = read_json(MATRIX / group / frame / f"q_{q}.json")
                bank = [h["final"] for h in old["selections"].values()]
                bank.extend(h["final"] for h in old.get("measured", {}).values())
                for p in (
                    RETENTION / "paired/validation/b6d6952bac8273db",
                    RANKPAIR / "formal_pair911_calibrated/validation/3ff383afe51a3715",
                    RANKPAIR
                    / "formal_scorer911_calibrated/validation/41bc8f0fb7cc5582",
                ):
                    bank.extend(archived(p, group, frame, q))
                bank = [r for r in bank if same_contract(r, a)] + [formal["final"]]
                r, n = oracle_candidate(a, bank)
                ceiling.append(dict(r, voxel_size=q))
                local.append(dict(width=q, physical_pareto=n, count=len(bank)))
            results.append(
                dict(
                    dataset="8i",
                    series=entry["sequence"],
                    frame=frame,
                    split=group,
                    methods={
                        "route9": anchor,
                        "count_head": head,
                        "frozen_root": roots,
                        "diagnostic_oracle": ceiling,
                    },
                    base=base,
                    opportunities=local,
                    peak=entry["peak"],
                )
            )
    return results


def run_external(run):
    protocol = read_json(run / "frozen.json")
    roster = {
        r["entry"]["id"]: r for r in read_json(run / "protected/protocol.json")["train"]
    }
    results = []
    for item in protocol["cases"]:
        e = item["entry"]
        path = run / e["dataset"] / e["id"]
        base, anchor, new, oracle, local, prune = [], [], [], [], [], []
        frame = FrozenFrame(roster[e["id"]])
        for q in e["voxels"]:
            qroot = path / str(q)
            r = read_json(qroot / "result.json")
            old, final = r["anchor"], r["final"]
            plan = read_ply_xyz(frame.inputs(q)["prune_path"])
            if not np.array_equal(np.rint(plan), plan):
                raise ValueError("Prune100%の整数格子が一致しない")
            key = (
                Path(old["native_contract"])
                / e["source_sha256"]
                / str(q)
                / digest(plan)
                / old["quality_contract"]
                / "row.json"
            )
            candidates_at_key = [
                GLOBAL / key,
                *(p / "actual_cache" / key for p in (run, *CACHE)),
            ]
            cached = next((file for file in candidates_at_key if file.is_file()), None)
            if cached is None:
                cached = next(LOG.glob(f"*/actual_cache/{key.as_posix()}"), None)
            if cached:
                prune.append(read_json(cached))
            bank = [final]
            candidates = []
            for f in sorted((qroot / "oracle_bank").glob("*.json")):
                candidate = read_json(f)
                if candidate["valid"]:
                    x = candidate["row"]
                    bank.append(x)
                    candidates.append(
                        dict(
                            sign=candidate["sign"],
                            target=candidate["target"],
                            actual_equal_quality=candidate["axes"],
                            same_bits=x["bits"] == old["bits"],
                            add_prune=candidate["edits"],
                            d1_db=x["d1_psnr"] - old["d1_psnr"],
                            d2_db=x["d2_psnr"] - old["d2_psnr"],
                        )
                    )
            picked, n = oracle_candidate(old, bank)
            base.append(r["gt"])
            anchor.append(old)
            new.append(final)
            oracle.append(picked)
            local.append(
                dict(
                    width=q,
                    physical_pareto=n,
                    count=len(bank),
                    selected=r["sign"],
                    candidates=candidates,
                    before_bits=old["bits"],
                    selected_bits=final["bits"],
                    d1_db=final["d1_psnr"] - old["d1_psnr"],
                    d2_db=final["d2_psnr"] - old["d2_psnr"],
                )
            )
        methods = dict(route9=anchor, count_head=new, diagnostic_oracle=oracle)
        if len(prune) == len(base):
            methods["prune100"] = prune
        results.append(
            dict(
                dataset=e["dataset"],
                series=e["sequence"],
                frame=e["id"],
                split="既存訓練分割の系列別診断",
                base=base,
                peak=e["peak"],
                methods=methods,
                opportunities=local,
            )
        )
    return results


def breakdown(collection):
    by = defaultdict(list)
    for row in collection:
        dataset, series = row["dataset"], row["series"]
        by[(dataset, None)].append(row)
        by[(dataset, series)].append(row)
    out = []
    for (dataset, series), rows in by.items():
        for method in sorted(set.intersection(*(set(r["methods"]) for r in rows))):
            for metric in ("d1", "d2"):
                for interp in ("akima", "pchip"):
                    status = [
                        r["methods"][method]["formal"][metric][interp] for r in rows
                    ]
                    # 正式平均は全対象が有効な場合だけ。診断値を取り混ぜない。
                    values = [v["bd_rate_percent"] for v in status if strictly_valid(v)]
                    raw = [
                        v["bd_rate_percent"]
                        for v in status
                        if v.get("bd_rate_percent") is not None
                    ]
                    official = (
                        float(np.mean(values)) if len(values) == len(status) else None
                    )
                    out.append(
                        dict(
                            dataset=dataset,
                            series=series or "ALL",
                            method=method,
                            metric=metric,
                            interpolation=interp,
                            strict_valid=len(values),
                            n_frames=len(rows),
                            official_pct=official,
                            raw_all_frames_diagnostic_pct=float(np.mean(raw))
                            if len(raw) == len(rows)
                            else None,
                            additional_uniform_bits_pct_to_minus5=(
                                max(
                                    0.0, 100.0 * (1.0 - 0.95 / (1.0 + official / 100.0))
                                )
                                if official is not None
                                else None
                            ),
                        )
                    )
    return out


def csv_write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_audit(run, include_external):
    sets = run_8i() + (run_external(run) if include_external else [])
    rd_rows = []
    results = []
    for entry in sets:
        methods = {}
        info = {k: entry[k] for k in ("dataset", "series", "frame", "split", "peak")}
        for name, data in (("native_gt", entry["base"]), *entry["methods"].items()):
            for point in data:
                rd_rows.append(
                    dict(
                        info,
                        method=name,
                        width=point["voxel_size"],
                        bits=point["bits"],
                        bpp=point["bpp"],
                        d1=point["d1_psnr"],
                        d2=point["d2_psnr"],
                        n0=point.get("n0"),
                        n1=point.get("n1"),
                        n2=point.get("n2"),
                    )
                )
            methods[name] = stats(entry["base"], data)
        results.append(
            dict(info, methods=methods, opportunities=entry["opportunities"])
        )
    grouped = breakdown(results)
    csv_write(
        run / ("rd_points.csv" if include_external else "rd_points_8i.csv"), rd_rows
    )
    csv_write(run / ("summary.csv" if include_external else "summary_8i.csv"), grouped)
    atomic_json(
        run / ("summary.json" if include_external else "summary_8i.json"),
        dict(frames=results, groups=grouped),
    )
    historical = read_json(
        LOG / "route8_20261205_0700/evaluations/test_core/summary.json"
    )
    atomic_json(
        run / "historical_route8_other_frames.json",
        [
            r
            for r in historical
            if r["dataset"] != "8i" and r["interpolator"] == "akima"
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--only-8i", action="store_true")
    a = p.parse_args()
    run_audit(a.run, not a.only_8i)


if __name__ == "__main__":
    main()
