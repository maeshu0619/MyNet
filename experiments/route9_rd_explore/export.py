"""正式9点の元データと系列別比較を出力する。"""

import argparse
import csv
from pathlib import Path

from experiments.route9_joint.common import read_json


def rows_at(folder):
    rows = []
    for file in sorted(folder.glob("*/*/*/result.json")):
        r = read_json(file)
        group, name, q, _ = file.relative_to(folder).parts
        for key in ("anchor", "final"):
            v = r[key]
            rows.append(
                dict(
                    cohort=group,
                    frame=name,
                    q=float(q),
                    method=key,
                    selected=r["mode"],
                    bits=v["bits"],
                    bpp=v["bpp"],
                    d1_psnr=v["d1_psnr"],
                    d2_psnr=v["d2_psnr"],
                    n0=v["n0"],
                    n1=v["n1"],
                    n2=v["n2"],
                )
            )
    return rows


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(root):
    for experiment in ("formal", "external"):
        folder = root / experiment
        if not (folder / "summary.json").exists():
            continue
        write_rows(folder / "points.csv", rows_at(folder))
        summary = read_json(folder / "summary.json")
        rows = []
        for f in summary["frames"]:
            for metric in ("d1", "d2"):
                for interpolation in ("akima", "pchip"):
                    a, b = [f[k][metric][interpolation] for k in ("anchor", "final")]
                    rows.append(
                        dict(
                            group=f["group"],
                            frame=f["frame"],
                            series=f["series"],
                            metric=metric,
                            interpolation=interpolation,
                            anchor=a.get("bd_rate_percent"),
                            final=b.get("bd_rate_percent"),
                            anchor_status=a.get("strict_status", a["status"]),
                            final_status=b.get("strict_status", b["status"]),
                        )
                    )
        write_rows(folder / "per_frame.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    export(args.run)


if __name__ == "__main__":
    main()
