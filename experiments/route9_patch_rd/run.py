"""同額X0比較と事前指定したAmount・協調・Count実験。"""

import argparse
from pathlib import Path
import time

import numpy as np

from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG, verified_selector
from experiments.route9_count_joint.collect import integer_targets, realize, signature
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_domain_audit.streams import describe
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.study import compare
from experiments.route9_rd_explore.run import CACHE, Directional, get_grid
from utils.bdrate.io import sha256

from .patch import Patches, apply, bundle, check

OLD = LOG / "route9_rd_explore_20261216"
MODES = ("cross", "repair", "disperse", "parent_drop")
ROLES = dict(
    loot="internal",
    redandblack="fit",
    david="fit",
    phil="calibration",
    BlueBackpack="calibration",
    ElegantDance="internal",
    BlueSquat="internal",
)


def corpus():
    for folder in sorted((OLD / "collapse/cases").glob("*/*")):
        if (folder / "joint.json").is_file():
            yield folder
    for folder in (OLD / "holdout/cases").glob("*/3.0"):
        yield folder


def choose(patches, unit):
    candidates = patches.rank(patches.options(unit, parent_drop=False))
    drops = patches.rank(patches.options(unit, parent_drop=True))
    m = {}
    if candidates:
        m.update(
            cross=bundle(candidates["rate"], [("merge", 4)]),
            repair=bundle(candidates["coverage"], [("merge", 4)]),
            disperse=bundle(
                candidates["coverage"], [("merge", 2), ("replace", 2)], dispersed=True
            ),
        )
    m["parent_drop"] = bundle(drops["coverage"], [("drop", 4)]) if drops else None
    return {k: v for k, v in m.items() if v}, candidates


def secondary(patches, unit, parent_drop=False):
    options = patches.rank(patches.options(unit, parent_drop=parent_drop))
    if not options:
        return {}, {}
    ordered = options["coverage"]
    # 広さの比較と互いに離れた二領域の加算性は同じ配置の部分集合で測る。
    family = "drop" if parent_drop else "merge"
    both = bundle(ordered, [(family, 4)], dispersed=True)
    if both is None:
        return {}, {}
    more = bundle(ordered, [(family, 4)], dispersed=True, prior=both)
    data = {"patch_a": both[:2], "patch_b": both[2:], "patch_ab": both}
    if more:
        data["patch_8"] = more
    return data, options


def distributed(patches, unit):
    merged = patches.rank(patches.options(unit, parent_drop=False))
    added = patches.rank(patches.replacements(unit))
    if not added or not merged:
        return {}, {}
    moves = bundle(
        added["coverage"] + merged["coverage"],
        [("replace", 2), ("merge", 2)],
        dispersed=True,
    )
    return ({"disperse": moves} if moves else {}), {}


def outcome(env, older, entry, candidate, geo, plan, elapsed):
    row = env.encode(candidate)
    before, after = signature(older), signature(row)
    if before["origin"] != after["origin"] or before["width"] != after["width"]:
        raise ValueError("原点または量子化幅の不一致")
    shape = check(get_grid(older), candidate)
    if [shape[f"x{i}"]["after"] for i in range(3)] != [row[f"n{i}"] for i in range(3)]:
        raise ValueError("N0・N1・N2が実際のCodecと不一致")
    low = np.load(row["actual"]["low"])[:, 1:]
    from experiments.route9.array_ops import unique_rows

    orig = np.asarray(after["origin"], dtype=int)
    # 今回の内部コホートは非負整数の原点0契約。
    if np.any(orig != 0) or not np.array_equal(
        unique_rows(low), unique_rows(candidate // 4)
    ):
        raise ValueError("Native X2と論理X2の不一致")
    geometry = geo.evaluate(row)
    after_cloud = decoded(row)
    from models.utils.pointcloud.autonomous_context_arrays import RowIndex

    before_grid = np.rint(geo.before / geo.q).astype(np.int64)
    after_grid = np.rint(after_cloud / geo.q).astype(np.int64)
    affected = RowIndex(before_grid).find(after_grid) < 0
    lost = RowIndex(after_grid).find(before_grid) < 0
    geometry["sr_added"] = int(affected.sum())
    geometry["sr_removed"] = int(lost.sum())
    if affected.any():
        from experiments.route9_d1_geometry.spatial import surface

        _, ids = geo.gt_tree.query(after_cloud[affected], workers=2)
        close = geo.gt[ids]
        normals = surface(geo.gt, close, tree=geo.gt_tree)["normal"]
        diff = after_cloud[affected] - close
        geometry["new_normal_fraction"] = float(
            np.square((diff * normals).sum(axis=1)).sum()
            / max(1e-12, np.square(diff).sum())
        )
    total_cost = shape["x0"]["add"] + shape["x0"]["prune"]
    return dict(
        row=row,
        axes=compare(env.frame.base, older, row),
        geometry=geometry,
        layers=describe(row),
        occupancy=shape,
        cost=total_cost,
        plan=plan,
        order_changed=before["ordered_x2"] != after["ordered_x2"],
        same_main=before["main"] == after["main"],
        seconds_proposal=elapsed,
    )


def process(run, stage, budget):
    my = Foundation(run)
    roster = {r["entry"]["id"]: r for r in my.groups["train"]}
    blue = read_json(OLD / "holdout/holdout.json")["record"]
    roster[blue["entry"]["id"]] = blue
    worker = worker_for(run / f"native_{stage}_{time.time_ns()}")
    envs = Environments(
        run, worker, budget, CACHE + (OLD, OLD / "collapse", OLD / "holdout")
    )
    try:
        for archive in corpus():
            frame, q = archive.parent.name, float(archive.name)
            record = roster[frame]
            if stage == "secondary" and (
                frame.split("_")[1] not in ("loot", "ElegantDance", "phil") or q != 3.0
            ):
                continue
            folder = run / "cases" / frame / str(q)
            folder.mkdir(parents=True, exist_ok=True)
            old, ref = [
                read_json(archive / "baseline.json")[k] for k in ("anchor", "root")
            ]
            x0 = get_grid(old)
            unit = read_json(archive / "proposals.json")["cost"] // 8
            anchor_file = folder / "case.json"
            if not anchor_file.exists():
                atomic_json(
                    anchor_file,
                    dict(
                        frame=frame,
                        q=q,
                        entry=record["entry"],
                        role=ROLES[record["entry"]["sequence"]],
                        archive=str(archive),
                        anchor=old,
                        base_layers=describe(old),
                        root=ref,
                        cost=8 * unit,
                    ),
                )
            env = envs.get(record)
            env.prepare_baseline()
            env.v = q
            start = time.perf_counter()
            with np.load(old["actual"]["native_context"]) as ctx:
                patches = Patches(
                    x0,
                    get_grid(ref),
                    ctx["coords"],
                    ctx["probability"],
                    np.asarray(signature(old)["origin"], dtype=int),
                )
            if stage == "secondary":
                edits, _ = secondary(
                    patches, unit, frame.split("_")[1] in ("loot", "phil")
                )
            else:
                edits, _ = {"primary": choose, "distributed": distributed}[stage](
                    patches, unit
                )
            elapsed = time.perf_counter() - start
            geo = Directional(record["entry"], old)
            atomic_json(folder / f"{stage}_modes.json", sorted(edits))
            print(
                "BANK",
                stage,
                frame,
                q,
                list(edits),
                round(elapsed, 2),
                budget.used,
                flush=True,
            )
            for mode, moves in edits.items():
                path = folder / f"{mode}.json"
                if path.exists():
                    continue
                points = apply(x0, moves)
                plan = [
                    dict(
                        source=m.source.tolist(),
                        target=m.target.tolist(),
                        kind=m.kind,
                        x0=len(m.remove),
                    )
                    for m in moves
                ]
                res = outcome(env, old, record["entry"], points, geo, plan, elapsed)
                assert res["cost"] == len(moves) * unit * 2
                sh = res["occupancy"]
                assert sh["x0"]["after"] == sh["x0"]["before"]
                assert sh["x1"]["after"] == sh["x1"]["before"] and not sh["x1"]["same"]
                assert sh["x2"]["before"] - sh["x2"]["after"] == sum(
                    m.kind != "replace" for m in moves
                )
                assert (
                    sh["x3"]["prune"] == sum(m.kind == "drop" for m in moves)
                    and sh["x3"]["add"] == 0
                )
                atomic_json(path, res)
                print(
                    "RESULT",
                    frame,
                    q,
                    mode,
                    res["row"]["bits"] - old["bits"],
                    res["axes"],
                    budget.used,
                    flush=True,
                )
            if stage == "secondary" and "patch_ab" in edits:
                # 事前指定の両方向を同一構造に適用する。Count費用は構造予算と別に表示する。
                for tag, base in (
                    ("base", x0),
                    ("struct", apply(x0, edits["patch_ab"])),
                ):
                    for sign in (-1, 1):
                        dest = folder / f"count_{tag}_{sign}.json"
                        if dest.exists():
                            continue
                        started = time.perf_counter()
                        y = realize(
                            base, *integer_targets(base, sign, sign, strength=0.5)
                        )
                        if y is None:
                            atomic_json(dest, dict(valid=False))
                            continue
                        delta = check(base, y)
                        if not delta["x2"]["same"]:
                            raise ValueError("CountがX2占有を変更")
                        res = outcome(
                            env,
                            old,
                            record["entry"],
                            y,
                            geo,
                            [],
                            time.perf_counter() - started,
                        )
                        res.update(count_relative=delta, valid=True)
                        atomic_json(dest, res)
                        print(
                            "COUNT",
                            frame,
                            q,
                            tag,
                            sign,
                            res["axes"],
                            budget.used,
                            flush=True,
                        )
    finally:
        envs.close()
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("primary", "secondary", "distributed"), default="primary"
    )
    parser.add_argument("--budget", type=int, default=80)
    a = parser.parse_args()
    with lock(a.run):
        atomic_json(
            a.run / "plan.json",
            dict(
                anchor=sha256(verified_selector()),
                sources=[str(f) for f in corpus()],
                roles=ROLES,
                methods=MODES,
            ),
        )
        process(a.run, a.stage, Budget(a.run / "actual.json", a.budget))


if __name__ == "__main__":
    main()
