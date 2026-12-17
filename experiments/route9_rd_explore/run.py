"""基準Route9の点群を使い、同額の構造編集とCountの相互作用を測る。"""

import argparse
from pathlib import Path
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG, verified_selector
from experiments.route9_count_joint.collect import (
    integer_targets,
    realize,
    signature,
    validate_baseline,
    verify_grid,
)
from experiments.route9_d1_geometry.measure import check_mpeg, decoded
from experiments.route9_d1_geometry.spatial import changes, patch_damage, patch_summary
from experiments.route9_domain_audit.measure import CACHE as DOMAIN_CACHE
from experiments.route9_domain_audit.streams import describe
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.study import compare, execute, snapshot
from experiments.route9_selector.evaluate import Selector, SUPPORTED
from utils.bdrate.io import read_vertices, sha256

from .swaps import apply, options, proposals

DOMAIN = LOG / "route9_domain_audit_20261215"
COUNT = LOG / "route9_count_joint_20261215"
JOINT = LOG / "route9_joint_prediction_20261215"
CACHE = (
    *DOMAIN_CACHE,
    DOMAIN,
    COUNT / "study",
    JOINT / "new_actual",
    LOG / "route9_best_20261215/count",
    LOG / "route9_rankpair_20261214/probe",
)
PRESET = (
    ("diagnostic", "8i_loot_loot_vox10_1102_af0df96b", (2.25, 3.0)),
    ("diagnostic", "8i_redandblack_redandblack_vox10_1650_ad13fd7e", (2.25, 3.0)),
    ("diagnostic", "MVUB_andrew_frame0079_3bac0c8c", (3.0,)),
    (
        "diagnostic",
        "UVG_BlueBackpack_BlueBackpack_UVG_vox9_25_0_250_0125_44d413d1",
        (2.0, 2.25),
    ),
    (
        "heldout",
        "UVG_ElegantDance_ElegantDance_UVG_vox9_25_0_250_0125_97a2aa13",
        (3.0, 4.0),
    ),
    ("heldout", "MVUB_david_frame0054_977e35f8", (2.25, 3.0)),
    ("heldout", "MVUB_phil_frame0061_b93ee99e", (3.0,)),
    ("heldout", "8i_longdress_longdress_vox10_1251_977114fd", (2.25, 3.0)),
    ("heldout", "8i_soldier_soldier_vox10_0638_2eb66676", (2.25, 3.0)),
)


def formal_reference(entry, q):
    name, dataset = entry["id"], entry["dataset"]
    path = DOMAIN / dataset / name / str(q) / "anchor.json"
    if path.exists():
        return read_json(path)["final"]
    path = COUNT / "study/cases" / name / str(q) / "base.json"
    if path.exists():
        return read_json(path)["row"]
    return None


def anchors(folder, foundation, selector, env, q):
    path = folder / "baseline.json"
    if path.exists():
        env.prepare_baseline()
        env.v = q
        return read_json(path)
    initial, pool, plan = foundation.setup(env, q)
    if pool is not None and q in SUPPORTED:
        plan, _ = selector.choose(pool, plan)
    old = execute(env, snapshot(env), plan)
    reference = formal_reference(env.entry, q)
    if reference is not None:
        if sha256(old["grid"]) != sha256(reference["grid"]):
            raise ValueError("基準の整数編集が保存値と不一致")
        # キャッシュへ複製した同一PLYの置き場所だけは比較対象から省く。
        validate_baseline(dict(old, grid=reference["grid"]), reference)
    gt = next(r for r in env.frame.base if r["voxel_size"] == q)
    value = dict(anchor=old, root=initial, native=gt, verified=reference is not None)
    atomic_json(path, value)
    return value


def get_grid(row):
    return read_vertices(row["grid"])[0].astype(np.int64)


class Directional:
    def __init__(self, entry, row):
        self.gt = np.unique(read_vertices(entry["source"])[0], axis=0)
        if len(self.gt) != entry["points"]:
            raise ValueError("評価点数不一致")
        self.gt_tree = cKDTree(self.gt)
        self.q = row["voxel_size"]
        self.origin = np.asarray(signature(row)["origin"])
        self.before = decoded(row)
        self.base_forward, self.base_reverse = self.errors(self.before)
        check_mpeg(row, [self.base_forward.mean(), self.base_reverse.mean()])

    def errors(self, cloud):
        return (
            np.square(cKDTree(cloud).query(self.gt, workers=2)[0]),
            np.square(self.gt_tree.query(cloud, workers=2)[0]),
        )

    def evaluate(self, row):
        cloud = decoded(row)
        forward, reverse = self.errors(cloud)
        base = [float(self.base_forward.mean()), float(self.base_reverse.mean())]
        new = [float(forward.mean()), float(reverse.mean())]
        check_mpeg(row, new)
        _, increase, decrease = patch_damage(
            self.gt, forward - self.base_forward, self.q, self.origin
        )
        return dict(
            baseline=base,
            mse=new,
            governing_axis_before=int(np.argmax(base)),
            governing_axis_after=int(np.argmax(new)),
            coverage_holes=changes(self.base_forward, forward, self.q ** 2),
            patches=patch_summary(increase, decrease),
        )


def freeze_candidates(
    folder,
    anchor,
    reference,
    seed,
    actions,
    max_parents,
    collapse=False,
    dry_context=None,
):
    dest = folder / "proposals.json"
    if dest.exists():
        return read_json(dest)
    before = get_grid(anchor)
    origin = np.asarray(signature(anchor)["origin"], dtype=int)
    with np.load(dry_context or anchor["actual"]["native_context"]) as context:
        pool = options(
            before,
            get_grid(reference),
            context["coords"],
            context["probs" if dry_context else "probability"],
            origin,
            seed,
            max_parents,
            collapse,
        )
    candidates, cost = proposals(pool, seed, actions)
    record = {}
    for mode, edits in candidates.items():
        target = folder / (mode + ".npy")
        np.save(target, apply(before, edits, collapse))
        record[mode] = dict(points=str(target), swaps=[s.audit() for s in edits])
    result = dict(
        candidates=record,
        cost=cost,
        actions=actions,
        seed=seed,
        parent_cap=max_parents,
        options=len(pool),
        full_route9_anchor=anchor["grid"],
        structural_reference=reference["grid"],
    )
    atomic_json(dest, result)
    return result


def verify_swap(base, row, n_removed=0):
    old, new = signature(base), signature(row)
    if any(old[k] != new[k] for k in ("origin", "width", "side", "counts")):
        raise ValueError("同額対照でside・N0/N1または座標条件が変化")
    if old["ordered_x2"] == new["ordered_x2"] or row["n2"] != base["n2"] - n_removed:
        raise ValueError("X2交換が実streamに反映されていない")
    a, b = describe(base), describe(row)
    if (
        a["levels_bits"][1:] != b["levels_bits"][1:]
        or a["coarse_coordinates_bits"] != b["coarse_coordinates_bits"]
    ):
        raise ValueError("同一X3集合の上位階層bitsが変化")
    return a, b


def count_arm(env, folder, base, row, points, sign):
    path = folder / ("count_" + sign + ".json")
    if path.exists():
        return read_json(path)
    direction = 1 if sign == "plus" else -1
    target = integer_targets(points, direction, direction)
    edited = realize(points, *target)
    if edited is None:
        result = dict(valid=False, reason="unrealizable", targets=target)
    else:
        costs = verify_grid(points, edited, *target)
        candidate = env.encode(edited)
        old, new = signature(row), signature(candidate)
        result = dict(
            valid=True,
            row=candidate,
            cost=costs,
            targets=target,
            axes=compare(env.frame.base, base, candidate),
            increment=compare(env.frame.base, row, candidate),
            same_main=old["main"] == new["main"],
            same_ordered_x2=old["ordered_x2"] == new["ordered_x2"],
        )
    atomic_json(path, result)
    return result


def cases(
    run,
    preset,
    actions,
    max_parents,
    seed,
    budget,
    count,
    collapse,
    anchors_run,
    extra_records=(),
):
    foundation = Foundation(run)
    model = Selector(verified_selector(), foundation)
    train = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    for record in extra_records:
        frame = record["entry"]["id"]
        if frame in train:
            raise ValueError("未使用系列と訓練フレームの重複")
        train[frame] = record
    worker = worker_for(run / f"native_{time.time_ns()}")
    envs = Environments(
        run, worker, budget, CACHE + ((anchors_run,) if anchors_run else ())
    )
    try:
        for partition, frame, widths in preset:
            record = train[frame]
            env = envs.get(record)
            for q in widths:
                folder = run / "cases" / frame / str(q)
                folder.mkdir(parents=True, exist_ok=True)
                source = (
                    anchors_run
                    and anchors_run / "cases" / frame / str(q) / "baseline.json"
                )
                if (
                    source
                    and source.is_file()
                    and not (folder / "baseline.json").is_file()
                ):
                    atomic_json(folder / "baseline.json", read_json(source))
                info = anchors(folder, foundation, model, env, q)
                old, root = info["anchor"], info["root"]
                bank = freeze_candidates(
                    folder, old, root, seed, actions, max_parents, collapse
                )
                edits = bank["candidates"]
                print(
                    "BANK",
                    partition,
                    frame,
                    q,
                    bank["options"],
                    bank["cost"],
                    budget.used,
                    flush=True,
                )
                if not edits:
                    continue
                if count:
                    if q != 3.0 and (q != 2.25 or "BlueBackpack" not in frame):
                        continue
                    # 同じ Count 方向を基準と既定の共同候補に適用し、相互作用を測る。
                    swap = read_json(folder / "joint.json")["row"]
                    for name, row, points in (
                        ("base", old, get_grid(old)),
                        ("joint", swap, np.load(edits["joint"]["points"])),
                    ):
                        target = folder / name
                        target.mkdir(exist_ok=True)
                        geometry = Directional(env.entry, old)
                        for sign in ("plus", "minus"):
                            result = count_arm(env, target, old, row, points, sign)
                            if result["valid"]:
                                result["geometry"] = geometry.evaluate(result["row"])
                                atomic_json(
                                    target / ("count_" + sign + ".json"), result
                                )
                            print(
                                "COUNT",
                                frame,
                                q,
                                name,
                                sign,
                                result.get("axes"),
                                budget.used,
                                flush=True,
                            )
                    continue
                geometry = Directional(env.entry, old)
                for mode, candidate in edits.items():
                    if collapse and mode not in ("random", "coverage", "joint"):
                        continue
                    dest = folder / (mode + ".json")
                    if dest.exists():
                        continue
                    row = env.encode(np.load(candidate["points"]))
                    a, b = verify_swap(old, row, actions if collapse else 0)
                    axes = compare(env.frame.base, old, row)
                    value = dict(
                        partition=partition,
                        dataset=env.entry["dataset"],
                        series=env.entry["sequence"],
                        frame=frame,
                        q=q,
                        mode=mode,
                        row=row,
                        geometry=geometry.evaluate(row),
                        anchor_layers=a,
                        layers=b,
                        axes=axes,
                        actual_x0_edits=bank["cost"],
                    )
                    atomic_json(dest, value)
                    print(
                        "SWAP",
                        frame,
                        q,
                        mode,
                        row["bits"] - old["bits"],
                        axes,
                        budget.used,
                        flush=True,
                    )
    finally:
        envs.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget", type=int, default=180)
    p.add_argument("--actions", type=int, default=8)
    p.add_argument("--parents", type=int, default=192)
    p.add_argument("--seed", type=int, default=247)
    p.add_argument("--count", action="store_true")
    p.add_argument("--collapse", action="store_true")
    p.add_argument("--anchors-run", type=Path)
    p.add_argument("--ledger", type=Path)
    args = p.parse_args()
    if min(args.actions, args.parents, args.budget) <= 0:
        p.error("予算・候補数・操作数は正の整数")
    args.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    settings = dict(
        cases=PRESET,
        seed=args.seed,
        actions=args.actions,
        parents=args.parents,
        baseline_sha256=sha256(verified_selector()),
    )
    if args.collapse:
        settings["collapse"] = True
        # 追加対照は最大効果が必要だった系列と、訓練から分離した系列に絞る。
        settings["cases"] = tuple(
            row
            for row in PRESET
            if any(
                series in row[1]
                for series in (
                    "loot",
                    "redandblack",
                    "BlueBackpack",
                    "ElegantDance",
                    "david",
                    "phil",
                )
            )
        )
    with lock(args.run):
        manifest = args.run / "plan.json"
        if not manifest.is_file():
            atomic_json(manifest, settings)
        import json

        if json.loads(json.dumps(settings)) != read_json(manifest):
            raise ValueError("差分診断の条件が変化")
        cases(
            args.run,
            settings["cases"],
            args.actions,
            args.parents,
            args.seed,
            Budget(args.ledger or args.run / "actual.json", args.budget),
            args.count,
            args.collapse,
            args.anchors_run,
        )


if __name__ == "__main__":
    main()
