"""Actualを基に同じ形状・幅で単独調整と共同調整を比較する。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from utils.compress.ply_io import read_ply_xyz

from .collect import verify_grid


def cases(run):
    for path in sorted((run / "cases").glob("*/*")):
        baseline = read_json(path / "base.json")
        variants = [
            read_json(p) for p in sorted(path.glob("*.json")) if p.stem != "base"
        ]
        if len(variants) != 8:
            raise ValueError(f"8候補が揃っていない: {path}")
        yield baseline, variants


def grid(row):
    path = Path(row["grid"])
    if not path.is_file():
        path = Path(row["actual"]["streams"][0]).parents[2] / "MINE_grid.ply"
    xyz = read_ply_xyz(path)
    if not np.array_equal(xyz, np.rint(xyz)):
        raise ValueError(f"整数X0でない候補: {path}")
    return xyz.astype(np.int64)


def candidate_type(sign):
    a, b = sign
    return "joint" if a and b else ("n0" if a else "n1")


def best(rows):
    return min(rows, key=lambda r: (max(r["axes"]), sum(r["axes"]))) if rows else None


def strictly_better(left, right):
    return all(a < b for a, b in zip(left, right))


def analyze(run, expected=16):
    plans, observations = [], []
    for base, candidates in cases(run):
        b = base["row"]
        x0 = grid(b)
        labels = {
            "frame": base["frame"],
            "split": base["split"],
            "series": base["series"],
            "width": base["width"],
        }
        grouped = {k: [] for k in ("n0", "n1", "joint")}
        for candidate in candidates:
            sign = candidate["sign"]
            kind = candidate_type(sign)
            row = dict(
                labels,
                d0_sign=sign[0],
                d1_sign=sign[1],
                kind=kind,
                valid=candidate["valid"],
                source=candidate.get("source"),
                reason=candidate.get("reason"),
            )
            if candidate["valid"]:
                r = candidate["row"]
                edits = candidate["edits"]
                if edits is None:
                    edits = verify_grid(x0, grid(r), *candidate["target"])
                row.update(
                    **edits,
                    n0=r["n0"],
                    n1=r["n1"],
                    n2=r["n2"],
                    delta_n0=r["n0"] - b["n0"],
                    delta_n1=r["n1"] - b["n1"],
                    bits=r["bits"],
                    delta_bits=r["bits"] - b["bits"],
                    d1_psnr=r["d1_psnr"],
                    d2_psnr=r["d2_psnr"],
                    main_sha256=candidate["signature"]["main"],
                    ordered_x2_sha256=candidate["signature"]["ordered_x2"],
                    side_sha256=candidate["signature"]["side"],
                    side_bits=candidate["signature"]["side_bits"],
                    psnr_gain=[r[k] - b[k] for k in ("d1_psnr", "d2_psnr")],
                    axes=candidate["axes"],
                )
                if candidate["axes"] is not None:
                    grouped[kind].append(row)
                else:
                    row["reason"] = "quality_outside_common_range"
            observations.append(row)
        singles = grouped["n0"] + grouped["n1"]
        top_single, top_joint = best(singles), best(grouped["joint"])
        no_edit = (0.0, 0.0)
        good = False
        # 両軸を同時に上回る相手はKeepと単独の全候補。
        if len(singles) == 4:
            good = any(
                strictly_better(j["axes"], no_edit)
                and all(strictly_better(j["axes"], s["axes"]) for s in singles)
                for j in grouped["joint"]
            )
        beat_single = bool(
            top_single
            and top_joint
            and strictly_better(top_joint["axes"], top_single["axes"])
            and strictly_better(top_joint["axes"], no_edit)
        )
        interactions = []
        by_sign = {(r["d0_sign"], r["d1_sign"]): r for r in singles}
        for r in grouped["joint"]:
            a, c = r["d0_sign"], r["d1_sign"]
            if (a, 0) in by_sign and (0, c) in by_sign:
                residual = [
                    v - x - y
                    for v, x, y in zip(
                        r["psnr_gain"],
                        by_sign[(a, 0)]["psnr_gain"],
                        by_sign[(0, c)]["psnr_gain"],
                    )
                ]
                interactions.append(dict(sign=[a, c], psnr_synergy=residual))
        plans.append(
            dict(
                labels,
                best_single=top_single,
                best_joint=top_joint,
                beats_all_single=good,
                beats_best_single=beat_single,
                interactions=interactions,
            )
        )
    columns = list(dict.fromkeys(k for r in observations for k in r))
    with (run / "candidates.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(observations)
    groups = {}
    for width in sorted({r["width"] for r in observations}):
        for kind in ("n0", "n1", "joint"):
            all_rows = [
                r for r in observations if r["width"] == width and r["kind"] == kind
            ]
            valid = [r for r in all_rows if r.get("axes") is not None]
            groups[f"{width}/{kind}"] = dict(
                attempted=len(all_rows),
                evaluated=sum(r["valid"] for r in all_rows),
                archived=sum(r.get("source") == "archived" for r in all_rows),
                comparable=len(valid),
                better=sum(max(r["axes"]) < 0 for r in valid),
                worse=sum(max(r["axes"]) > 0 for r in valid),
                mean=np.mean([r["axes"] for r in valid], axis=0).tolist()
                if valid
                else None,
                different_bits=sum(r.get("delta_bits", 0) != 0 for r in all_rows),
            )
    winners = [r for r in plans if r["beats_best_single"]]
    evidence = dict(
        n=len(winners),
        shapes=len({r["frame"] for r in winners}),
        series=sorted({r["series"] for r in winners}),
        widths=sorted({r["width"] for r in winners}),
    )
    width_signal = [
        width
        for width in evidence["widths"]
        if len({r["series"] for r in winners if r["width"] == width}) >= 2
    ]
    if len(plans) != expected:
        raise ValueError(f"期待した比較数が揃っていない: {len(plans)}/{expected}")
    result = dict(
        comparisons=len(plans),
        groups=groups,
        paired=evidence,
        within_width_signal=width_signal,
        points=plans,
        gate=bool(
            evidence["shapes"] >= 2
            and len(evidence["series"]) >= 2
            and len(evidence["widths"]) >= 2
        ),
    )
    atomic_json(run / "stage1.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    result = analyze(args.run)
    print(result["paired"], result["gate"])


if __name__ == "__main__":
    main()
