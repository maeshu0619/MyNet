"""固定した上位階層候補の規則を代表2系列の9量子化条件で測る。"""

import argparse
from pathlib import Path
import time

import numpy as np

from experiments.route8.rd import curves
from experiments.route9.run import atomic_json
from experiments.route9_best.release import verified_selector
from experiments.route9_count_joint.collect import signature
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_patch_rd.patch import Patches, apply
from experiments.route9_rd_explore.run import CACHE, Directional, anchors, get_grid
from experiments.route9_selector.evaluate import Selector

from .propose import activate, depth_counts, paired
from .run import OLD, PREV, outcome

ROSTER = {"phil": 1, "BlueBackpack": 2}
RECORDS = {
    "phil": "MVUB_phil_frame0061_b93ee99e",
    "BlueBackpack": "UVG_BlueBackpack_BlueBackpack_UVG_vox9_25_0_250_0125_44d413d1",
}
RULE = dict(
    seed=247,
    amount=2,
    coarse_from=2.0,
    level_order=[5, 4],
    controls=ROSTER,
    activation_series="BlueBackpack",
)


def produce(folder, case, unit):
    q = case["anchor"]["voxel_size"]
    if q < RULE["coarse_from"]:
        return dict(mode="Keep")
    old = case["anchor"]
    points = get_grid(old)
    with np.load(old["actual"]["native_context"]) as f:
        p = Patches(
            points,
            get_grid(case["root"]),
            f["coords"],
            f["probability"],
            np.asarray(signature(old)["origin"], dtype=int),
        )
    for depth in RULE["level_order"]:
        options = paired(p, depth, unit, RULE["amount"], RULE["seed"], False)
        if options:
            moves = options["cover"]
            mode = f"x{depth}_cover"
            if case.get("series") == RULE["activation_series"]:
                repair = activate(p, moves, depth)
                if repair:
                    moves = repair
                    mode = f"activate{depth}"
            x = apply(points, moves)
            np.save(folder / "selected.npy", x)
            return dict(
                mode=mode, cost=unit * 2 * RULE["amount"], depth=depth_counts(points, x)
            )
    return dict(mode="Keep")


def evaluate(run, root, worker, budget):
    foundation = Foundation(root)
    roster = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    selector = Selector(verified_selector(), foundation)
    envs = Environments(
        root,
        worker,
        budget,
        CACHE + (run, PREV, OLD, OLD / "collapse", OLD / "holdout"),
    )
    tasks = []
    try:
        for series, frame in RECORDS.items():
            entry = roster[frame]["entry"]
            env = envs.get(roster[frame])
            for q in entry["voxels"]:
                folder = root / series / str(q)
                folder.mkdir(parents=True, exist_ok=True)
                old = PREV / "cases" / frame / str(q) / "case.json"
                dest = folder / "baseline.json"
                if old.is_file() and not dest.is_file():
                    x = read_json(old)
                    # GTハイブリッド基準行はenvで同一条件に復元。
                    env.prepare_baseline()
                    gt = next(r for r in env.frame.base if r["voxel_size"] == q)
                    atomic_json(
                        dest,
                        dict(
                            anchor=x["anchor"], root=x["root"], native=gt, verified=True
                        ),
                    )
                base = anchors(folder, foundation, selector, env, q)
                file = folder / "selection.json"
                if not file.exists():
                    atomic_json(
                        file, produce(folder, dict(base, series=series), ROSTER[series])
                    )
                tasks.append((series, frame, q, folder))
        from utils.bdrate.io import sha256

        manifest = {
            str(f.relative_to(root)): sha256(f / "selection.json")
            for _, _, _, f in tasks
        }
        frozen = root / "frozen.json"
        if frozen.exists() and read_json(frozen) != manifest:
            raise ValueError("候補選択の記録が変化")
        if not frozen.exists():
            atomic_json(frozen, manifest)
        groups = {}
        for series, frame, q, folder in tasks:
            e = roster[frame]["entry"]
            base = read_json(folder / "baseline.json")
            choose = read_json(folder / "selection.json")
            file = folder / "point.json"
            if not file.exists():
                if choose["mode"] == "Keep":
                    new = base["anchor"]
                else:
                    env = envs.get(roster[frame])
                    env.prepare_baseline()
                    env.v = q
                    z = np.load(folder / "selected.npy")
                    v = outcome(
                        env,
                        base["anchor"],
                        e,
                        z,
                        Directional(e, base["anchor"]),
                        [],
                        0.0,
                    )
                    if v["cost"] != choose["cost"]:
                        raise ValueError("費用が変更された")
                    new = v["row"]
                atomic_json(
                    file,
                    dict(
                        before=base["anchor"],
                        after=new,
                        gt=base["native"],
                        selection=choose,
                    ),
                )
                print(
                    "CURVE",
                    series,
                    q,
                    choose["mode"],
                    new["bits"] - base["anchor"]["bits"],
                    budget.used,
                    flush=True,
                )
            groups.setdefault(series, []).append(read_json(file))
        table = {}
        for name, vals in groups.items():
            table[name] = dict(
                before=curves([v["gt"] for v in vals], [v["before"] for v in vals]),
                after=curves([v["gt"] for v in vals], [v["after"] for v in vals]),
                selected=[v["selection"]["mode"] for v in vals],
            )
        atomic_json(root / "summary.json", table)
    finally:
        envs.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=92)
    a = parser.parse_args()
    root = a.run / "curve9"
    root.mkdir(exist_ok=True)
    with lock(a.run):
        path = root / "rule.json"
        if path.exists() and read_json(path) != RULE:
            raise ValueError("9点のルールが変更")
        if not path.exists():
            atomic_json(path, RULE)
        worker = worker_for(root / f"native_{time.time_ns()}")
        try:
            evaluate(a.run, root, worker, Budget(a.run / "actual.json", a.budget))
        finally:
            worker.close()


if __name__ == "__main__":
    main()
