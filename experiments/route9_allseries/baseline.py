"""ローカル全系列の凍結Route9を9量子化条件で組み立てる。"""

import argparse
from pathlib import Path
import shutil
import time

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.run import atomic_json
from experiments.route9_best.release import ACTOR, LOG, verified_selector
from experiments.route9_cascade.run import OLD, PREV
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_rd_explore.run import CACHE, anchors
from experiments.route9_selector.evaluate import Selector
from utils.bdrate.io import sha256

GROUND = Path("/data/maejima/data/ground")
CASCADE = LOG / "route9_cascade_20261218"
DOMAIN = LOG / "route9_domain_audit_20261215"
STEMS = {
    "longdress": "longdress_vox10_1251",
    "loot": "loot_vox10_1102",
    "redandblack": "redandblack_vox10_1650",
    "soldier": "soldier_vox10_0638",
    "andrew": "frame0079",
    "david": "frame0054",
    "phil": "frame0061",
}
ROLE = {
    "loot": "train",
    "redandblack": "train",
    "david": "train",
    "andrew": "calibration",
    "phil": "calibration",
    "longdress": "internal",
    "soldier": "internal",
    "ricardo": "internal",
    "sarah": "internal",
}


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"保存済み条件が変化: {path}")
    else:
        atomic_json(path, value)


def protect(run):
    result = {}
    for name, source in {
        "actor64.pth": ACTOR,
        "selector64.pth": verified_selector(),
        "step64.pth": ACTOR.parents[2] / "steps/000064.pth",
        "prior_REPORT.md": CASCADE / "REPORT.md",
        "prior_rule.json": CASCADE / "curve9/rule.json",
        "prior_frozen.json": CASCADE / "curve9/frozen.json",
        "prior_summary.json": CASCADE / "curve9/summary.json",
        "prior_points.csv": CASCADE / "curve9/points.csv",
    }.items():
        dest = run / "protected" / name
        digest = sha256(source)
        if not dest.exists():
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(source, tmp)
            tmp.chmod(0o444)
            tmp.replace(dest)
        if sha256(dest) != digest:
            raise ValueError(f"保護コピーの照合に失敗: {name}")
        result[name] = dict(source=str(source), sha256=digest)
    freeze(run / "protected/allseries.json", result)


def roster(foundation, run):
    known = {Path(r["entry"]["source"]): r for r in foundation.groups["train"]}
    records, inventory = {}, {}
    for dataset in ("8i", "MVUB"):
        for folder in sorted((GROUND / dataset).iterdir()):
            paths = sorted(folder.glob("*.ply"))
            if not paths:
                continue
            name = folder.name
            if name in STEMS:
                source = folder / (STEMS[name] + ".ply")
            else:
                # 新規系列ではフレームの時系列中央値を品質測定前に固定する。
                source = paths[len(paths) // 2]
            inventory[name] = dict(
                dataset=dataset,
                available_frames=len(paths),
                source=str(source),
                role=ROLE[name],
            )
            if source in known:
                record = known[source]
            else:
                e = entry(source, dataset, name, ROLE[name], 511.0, base_step=1.0)
                record = dict(
                    entry=e, folder=str(run / "observations" / name), reuse=None
                )
            records[name] = record
    if set(records) != set(ROLE):
        raise ValueError("ローカル系列の一覧が変化")
    hashes = [r["entry"]["source_sha256"] for r in records.values()]
    if len(hashes) != len(set(hashes)):
        raise ValueError("研究分割の入力重複")
    freeze(run / "cohort.json", dict(inventory=inventory, records=records))
    return records


def restore_cached(series, folder, q, frame):
    dest = folder / "baseline.json"
    if dest.exists():
        return
    reference = CASCADE / "curve9" / series / str(q) / "baseline.json"
    if reference.exists():
        row = read_json(reference)
        if Path(row["anchor"]["grid"]).is_file() and series == "phil":
            atomic_json(dest, row)
            return
    domain = DOMAIN / "MVUB" / frame / str(q) / "anchor.json"
    prior = PREV / "cases" / frame / str(q) / "case.json"
    if not domain.exists() or not prior.exists():
        return
    recorded, root = read_json(domain), read_json(prior)
    if sha256(recorded["final"]["grid"]) != sha256(root["anchor"]["grid"]):
        raise ValueError("保存済みの基準Planが不一致")
    atomic_json(
        dest,
        dict(
            anchor=recorded["final"],
            root=root["root"],
            native=recorded["gt"],
            verified=True,
        ),
    )


def observe(record):
    e = record["entry"]
    frame = Frame(record["folder"], e, evaluate_quality=True)
    try:
        for q in e["voxels"]:
            frame.inputs(q)
    finally:
        frame.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline-budget", type=int, default=260)
    parser.add_argument("--series", nargs="+", choices=list(ROLE))
    args = parser.parse_args()
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        foundation = Foundation(run)
        protect(run)
        records = roster(foundation, run)
        selector = Selector(run / "protected/selector64.pth", foundation)
        for name in args.series or records:
            record = records[name]
            if (run / "observations") in Path(record["folder"]).parents:
                observe(record)
        budget = Budget(run / "baseline_actual.json", args.baseline_budget)
        worker = worker_for(run / f"native_base_{time.time_ns()}")
        envs = Environments(run, worker, budget, CACHE + (PREV, OLD, CASCADE, DOMAIN))
        try:
            for name in args.series or records:
                record = records[name]
                e = record["entry"]
                for q in e["voxels"]:
                    dest = run / "baselines" / name / str(q)
                    dest.mkdir(parents=True, exist_ok=True)
                    restore_cached(name, dest, q, e["id"])
                    if (dest / "baseline.json").exists():
                        continue
                    t = time.perf_counter()
                    row = anchors(dest, foundation, selector, envs.get(record), q)
                    print(
                        "BASE",
                        name,
                        q,
                        row["anchor"]["bits"],
                        budget.used,
                        round(time.perf_counter() - t, 2),
                        flush=True,
                    )
        finally:
            envs.close()
            worker.close()


if __name__ == "__main__":
    main()
