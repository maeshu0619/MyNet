"""系列・量子化幅ごとの編集差分と学習対照を読める表にする。"""

import argparse
from collections import Counter
import csv
from itertools import groupby
from pathlib import Path

import numpy as np

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json


def candidate_rows(run):
    result = []
    for path in sorted((run / "actual").glob("*/*/*.json")):
        name, width = path.parts[-3:-1]
        r = read_json(path)
        b = read_json(run / "baselines" / name / width / "baseline.json")["anchor"]
        a = r["row"]
        fwd, rev = np.asarray(r["geometry"]["mse"]) - r["geometry"]["baseline"]
        damage = r["geometry"]["coverage_holes"]
        result.append(
            dict(
                series=name,
                width=float(width),
                candidate=path.stem,
                family=r["plan"]["family"],
                level=r["plan"]["level"],
                amount=r["plan"]["amount"],
                x0_edit=r["cost"],
                physical_bits=a["bits"],
                delta_bits=a["bits"] - b["bits"],
                d1=a["d1_psnr"],
                d2=a["d2_psnr"],
                d1_eq=None if r["axes"] is None else r["axes"][0],
                d2_eq=None if r["axes"] is None else r["axes"][1],
                gt_to_sr_mse_delta=float(fwd),
                sr_to_gt_mse_delta=float(rev),
                holes_new=damage["opened"],
                holes_recovered=damage["closed"],
                sr_added=r["geometry"]["sr_added"],
                sr_removed=r["geometry"]["sr_removed"],
                x2_delta=a["n2"] - b["n2"],
                n0_delta=a["n0"] - b["n0"],
                n1_delta=a["n1"] - b["n1"],
                actual_codec_seconds=a.get("native_seconds"),
                actual_mpeg_seconds=a.get("MPEG_seconds"),
                gpu_peak_mib=a["actual"].get("peak_GPU_MiB"),
            )
        )
    return result


def intervention_summary(rows):
    groups = {}
    for key in ("family", "level", "amount", "series"):

        def category(row):
            return row[key]

        items = []
        for value, group in groupby(sorted(rows, key=category), key=category):
            samples = list(group)
            valid = [
                r for r in samples if r["d1_eq"] is not None and r["d2_eq"] is not None
            ]
            items.append(
                dict(
                    value=value,
                    measured=len(samples),
                    valid=len(valid),
                    both=sum(max(r["d1_eq"], r["d2_eq"]) < 0 for r in valid),
                    median_bits=float(np.median([r["delta_bits"] for r in samples])),
                )
            )
        groups[key] = items

    def condition(row):
        return row["series"], row["width"]

    controls = []
    for (series, width), rr in groupby(sorted(rows, key=condition), key=condition):
        arms = {v["candidate"]: v for v in rr}
        if "matched_restore" in arms and "matched_merge" in arms:
            a, b = arms["matched_merge"], arms["matched_restore"]
            if a["x0_edit"] != b["x0_edit"]:
                raise ValueError("同一Sourceの候補費用に不一致")
            controls.append(
                dict(
                    series=series,
                    width=width,
                    cost=a["x0_edit"],
                    merge=[a["d1_eq"], a["d2_eq"], a["delta_bits"]],
                    restore=[b["d1_eq"], b["d2_eq"], b["delta_bits"]],
                )
            )
    return dict(grouped=groups, same_source=controls)


def selection_summary(modes):
    summary = {}
    for mode, rows in modes.items():
        result = Counter()
        for x in rows:
            gain = x["gain"]
            result.update(
                dict(
                    states=1,
                    measured=x["known"],
                    top_positive=x["top_positive"],
                    novelty=x["new_positive"],
                    retained=x["retained"],
                    contains_positive=int(x["top_positive"] > 0),
                    correct=int(gain is not None and gain > 0),
                    false_accept=int(
                        x["choice"] != "Keep" and gain is not None and gain <= 0
                    ),
                    misses=int(x["available"] and (gain is None or gain <= 0)),
                    unknown_selected=int(gain is None),
                )
            )
        summary[mode] = dict(result)
        for key in ("avg", "best", "gain", "regret"):
            v = [row[key] for row in rows if row[key] is not None]
            summary[mode][key] = float(np.mean(v)) if v else None
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    rows = candidate_rows(a.run)
    with (a.run / "candidates.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    atomic_json(a.run / "interventions.json", intervention_summary(rows))
    path = a.run / "network_diagnostic.json"
    if path.exists():
        atomic_json(
            a.run / "network_metrics.json",
            {k: selection_summary(v) for k, v in read_json(path).items()},
        )


if __name__ == "__main__":
    main()
