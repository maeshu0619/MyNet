"""Actual対照を全点・候補・系列別に検算して保存する。"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json

from .swaps import MODES


def record(folder, mode, value):
    before = read_json(folder / "baseline.json")["anchor"]
    after = value["row"]
    a, b = value["anchor_layers"], value["layers"]
    proposal = read_json(folder / "proposals.json")
    swaps = proposal["candidates"][mode]["swaps"]
    geometry = value["geometry"]
    loss = np.asarray(geometry["mse"]) - np.asarray(geometry["baseline"])
    return dict(
        **{
            k: value[k]
            for k in ("partition", "dataset", "series", "frame", "q", "mode")
        },
        edits=value["actual_x0_edits"],
        distinct_parents=len(swaps),
        bit_delta=after["bits"] - before["bits"],
        bits=after["bits"],
        old_bits=before["bits"],
        finest_delta=b["levels_bits"][0] - a["levels_bits"][0],
        nll_occupied=b["finest_float_nll_occupied"] - a["finest_float_nll_occupied"],
        nll_empty=b["finest_float_nll_empty"] - a["finest_float_nll_empty"],
        symbol_delta=b["finest_symbols"] - a["finest_symbols"],
        d1_delta=after["d1_psnr"] - before["d1_psnr"],
        d2_delta=after["d2_psnr"] - before["d2_psnr"],
        forward_mse_delta=float(loss[0]),
        reverse_mse_delta=float(loss[1]),
        new_holes=geometry["coverage_holes"]["opened"],
        recovered_holes=geometry["coverage_holes"]["closed"],
        patch_damage=geometry["patches"]["worst_patch_mass"],
        governing_flip=geometry["governing_axis_before"]
        != geometry["governing_axis_after"],
        x2_persist=after["n2"] == before["n2"],
        frozen_nll=sum(s["frozen_nll_delta"] for s in swaps),
        proxy_coverage=float(np.mean([s["proxy_coverage_delta"] for s in swaps])),
        mask=float(np.mean([s["neighboring_mask_delta"] for s in swaps])),
        d1_lograte=value["axes"][0] if value["axes"] is not None else None,
        d2_lograte=value["axes"][1] if value["axes"] is not None else None,
        seconds=after["seconds"],
        native_seconds=after["native_seconds"],
        mib=after["actual"]["peak_GPU_MiB"],
        grid=after["grid"],
    )


def mean(values):
    return float(np.mean(values)) if values else None


def rd_win(r):
    return r["d1_lograte"] is not None and max(r["d1_lograte"], r["d2_lograte"]) < 0


def statistics(rows):
    return dict(
        n=len(rows),
        valid=sum(r["d1_lograte"] is not None for r in rows),
        unique_grids=len({r["grid"] for r in rows}),
        rd_win=sum(rd_win(r) for r in rows),
        physical_pareto=sum(
            r["bit_delta"] <= 0
            and min(r["d1_delta"], r["d2_delta"]) >= 0
            and (r["bit_delta"] < 0 or max(r["d1_delta"], r["d2_delta"]) > 0)
            for r in rows
        ),
        bits_down=sum(r["bit_delta"] < 0 for r in rows),
        d1_up=sum(r["d1_delta"] > 0 for r in rows),
        d2_up=sum(r["d2_delta"] > 0 for r in rows),
        governing_flips=sum(r["governing_flip"] for r in rows),
        mean_bits=mean([r["bit_delta"] for r in rows]),
        mean_d1=mean([r["d1_delta"] for r in rows]),
        mean_d2=mean([r["d2_delta"] for r in rows]),
        mean_d1_lograte=mean(
            [r["d1_lograte"] for r in rows if r["d1_lograte"] is not None]
        ),
        mean_d2_lograte=mean(
            [r["d2_lograte"] for r in rows if r["d2_lograte"] is not None]
        ),
        mean_new_holes=mean([r["new_holes"] - r["recovered_holes"] for r in rows]),
    )


def correlation(rows, x, y):
    # 重複した同一整数Planを異なる標本として数えない。
    unique = list({r["grid"]: r for r in rows}.values())
    # 系列や幅の平均差による見かけの相関を避ける。
    groups = defaultdict(list)
    for r in unique:
        groups[r["frame"], r["q"]].append(r)
    pairs = []
    for block in groups.values():
        a, b = (np.asarray([r[k] for r in block]) for k in (x, y))
        if len(a) > 1:
            pairs.extend(zip(a - a.mean(), b - b.mean()))
    if not pairs or min(np.ptp(pairs, axis=0)) == 0.0:
        return None
    return float(spearmanr(*zip(*pairs))[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    rows, coverage, counts = [], [], []
    for file in sorted(args.run.glob("cases/*/*/proposals.json")):
        folder = file.parent
        baseline = read_json(folder / "baseline.json")
        proposal = read_json(file)
        coverage.append(
            dict(
                frame=folder.parent.name,
                q=float(folder.name),
                parents_supported=proposal["options"],
                edits=proposal["cost"],
                reproduced=baseline["verified"],
            )
        )
        for mode in MODES:
            path = folder / (mode + ".json")
            if path.is_file():
                rows.append(record(folder, mode, read_json(path)))
        for arm in ("base", "joint"):
            for sign in ("plus", "minus"):
                path = folder / arm / ("count_" + sign + ".json")
                if path.is_file():
                    r = read_json(path)
                    if r["valid"]:
                        b, a = baseline["anchor"], r["row"]
                        counts.append(
                            dict(
                                frame=folder.parent.name,
                                q=float(folder.name),
                                arm=arm,
                                sign=sign,
                                axes=r["axes"],
                                increment=r["increment"],
                                bits=a["bits"] - b["bits"],
                                d1=a["d1_psnr"] - b["d1_psnr"],
                                d2=a["d2_psnr"] - b["d2_psnr"],
                                edit_cost=r["cost"],
                                same_main=r["same_main"],
                                same_ordered_x2=r["same_ordered_x2"],
                            )
                        )
    if not rows:
        raise ValueError("Actual対照が未完了")
    with (args.run / "candidates.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    grouped = defaultdict(list)
    for r in rows:
        for k in (
            ("all", "all", r["mode"]),
            (r["partition"], "all", r["mode"]),
            ("all", r["dataset"], r["mode"]),
            (r["dataset"], r["series"], r["mode"]),
        ):
            grouped[k].append(r)
    for r in rows:
        r["edited_nll"] = r["nll_empty"] + r["nll_occupied"]
    correlations = {
        f"{x} → {y}": correlation(rows, x, y)
        for x, y in (
            ("frozen_nll", "finest_delta"),
            ("edited_nll", "finest_delta"),
            ("mask", "finest_delta"),
            ("proxy_coverage", "forward_mse_delta"),
            ("forward_mse_delta", "d1_delta"),
            ("reverse_mse_delta", "d1_delta"),
        )
    }
    atomic_json(
        args.run / "summary.json",
        dict(
            comparisons={"|".join(k): statistics(v) for k, v in grouped.items()},
            candidate_coverage=coverage,
            within_case_correlations=correlations,
            count=counts,
        ),
    )


if __name__ == "__main__":
    main()
