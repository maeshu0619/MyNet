"""既存分割に現れないUVG系列で、小規模な同額対照を再現する。"""

import argparse
from pathlib import Path

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG
from experiments.route9_joint.common import read_json
from experiments.route9_online.run import Budget, lock

from .run import cases

SOURCE = Path(
    "/data/maejima/data/ground/UVG/BlueSquat/BlueSquat_UVG_vox9_25_0_250_0080.ply"
)
WIDTHS = (1.75, 2.25, 3.0, 4.0)
PROBES = (2.25, 3.0)


def walk(value):
    if isinstance(value, dict):
        if "sequence" in value:
            yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--budget", type=int, default=180)
    args = p.parse_args()
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        budget = Budget(args.ledger, args.budget)
        e = entry(SOURCE, "UVG", SOURCE.parent.name, "internal holdout", 511, 1)
        e["voxels"] = list(WIDTHS)
        manifests = [
            LOG / "route9_20261209_130303/protocol.json",
            *sorted(LOG.glob("route8*/*protocol.json")),
        ]
        for path in manifests:
            for r in walk(read_json(path)):
                if (
                    r["sequence"] == e["sequence"]
                    or r.get("source_sha256") == e["source_sha256"]
                ):
                    raise ValueError(f"評価系列が既存分割に登録済み: {path}")
        r = dict(entry=e, folder=str(run / "observations"), reuse=None)
        atomic_json(
            run / "holdout.json",
            dict(
                record=r,
                probes=PROBES,
                methods=["random", "coverage", "joint"],
                compared_protocols=[str(path) for path in manifests],
                reference_rationale="既存Route8/9の系列・入力署名を除外。局所RD用に端点を含む4幅を事前固定。",
            ),
        )
        frame = Frame(r["folder"], e)
        try:
            # legacy観測と同じworker。再開時は完了済み出力を課金しない。
            prepared = Path(r["folder"]) / "frames" / e["id"]
            if not (prepared / "baseline_curve.json").exists():
                for q in WIDTHS:
                    if not (prepared / f"v_{q}" / "codec/result.json").exists():
                        budget.charge()
                frame.prepare()
            # Route9の基準曲線準備は候補を測らない幅でも凍結42の観測を読む。
            for q in WIDTHS:
                cand = Path(r["folder"]) / "results" / e["id"] / str(q) / "prune"
                if not (cand / "codec/result.json").exists():
                    budget.charge()
                frame.inputs(q)
        finally:
            frame.close()
        cases(
            run,
            (("new_series", e["id"], PROBES),),
            4,
            192,
            247,
            budget,
            False,
            True,
            None,
            (r,),
        )


if __name__ == "__main__":
    main()
