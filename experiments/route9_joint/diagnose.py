import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch

from experiments.native_rd_search.pilot import header
from experiments.route8.rd import matched
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.geometry import SparseState
from experiments.route9.sampling import choose
from experiments.route9_refine.coverage import LocalCoverage, dispersed_prune
from utils.bdrate.io import read_vertices, save_json
from .common import SETTINGS, initialize, worker_for
from .common import read_json
from .value import restore_counts


def contiguous_match(state, amount, cost):
    cells = state.leaves["Prune"]
    available = {
        tuple(c): state.cell_count[tuple(c)]
        for c in cells
        if state.cell_count[tuple(c)] <= cost - amount + 1
    }
    offsets = tuple(d for d in product((-1, 0, 1), repeat=3) if d != (0, 0, 0))
    for center, count in available.items():
        near = [tuple(a + b for a, b in zip(center, delta)) for delta in offsets]
        neighbors = [cell for cell in near if cell in available]
        for group in combinations(neighbors, amount - 1):
            if count + sum(available[c] for c in group) != cost:
                continue
            remove = np.concatenate([state.group(c) for c in (center, *group)])
            row = state.row(
                "Prune", remove=remove, src=center, dst=group[-1] if group else center
            )
            if row:
                return dict(row, scope=amount, layout="contiguous_exact")
    return None


def quality_delta(base, before, after):
    result = {}
    for metric in ("d1", "d2"):
        a, b = (matched(base, p, metric)["GT_bits_at_quality"] for p in (before, after))
        result[metric] = (
            None
            if a is None or b is None
            else 100 * ((after["bits"] / b) / (before["bits"] / a) - 1)
        )
    return result


def headroom(output):
    output.mkdir(parents=True, exist_ok=False)
    model, config, protocol = initialize()
    selected = [
        next(
            r
            for r in protocol["train"]
            if r["entry"]["dataset"] == "8i" and r["entry"]["sequence"] == name
        )
        for name in ("longdress", "loot", "soldier")
    ]
    worker = worker_for(output / "native")
    results = []
    try:
        for record, q in zip(selected, (1.5, 2.0, 3.0)):
            env = FastEnvironment(output / record["entry"]["id"], record, worker)
            try:
                env.prepare(q)
                original, _ = read_vertices(env.frame.ref.folder / "GT.ply")
                baseline = env.frame.base
                anchor = env.current
                scale_rows = []
                for alpha in (0.97, 1.0, 1.03):
                    env.v = q * alpha
                    grid = env.frame.ref.grid(original, env.v)
                    # q_effを既存64bit voxel幅に格納する。alpha専用のside fieldは不要。
                    row = env.encode(grid)
                    side = header(row["actual"]["streams"][1])
                    if side["voxel"] != env.v:
                        raise ValueError("実効量子化幅が復号sideと不一致")
                    scale_rows.append(
                        dict(
                            alpha=alpha,
                            voxel=env.v,
                            row=row,
                            delta=quality_delta(baseline, anchor, row),
                        )
                    )
                    print(
                        "scaling",
                        record["entry"]["sequence"],
                        q,
                        alpha,
                        scale_rows[-1]["delta"],
                        flush=True,
                    )
                env.prepare(q)
                with torch.no_grad():
                    action, _, _ = choose(model, env, 0, config, SETTINGS, 1024, True)
                root, done = env.transition(action, root=True)
                state = SparseState(env, 1024)
                coverage = LocalCoverage(env.grid)
                matched_rows = []
                if not done:
                    options = dispersed_prune(state, coverage, [4])
                    for dispersed in options:
                        continuous = contiguous_match(state, 4, dispersed["cost"])
                        if continuous is None:
                            continue
                        snapshot = env.points, env.current, env.inp, env.native
                        for candidate in (continuous, dispersed):
                            env.points, env.current, env.inp, env.native = snapshot
                            edited, _ = env.transition(candidate)
                            matched_rows.append(
                                dict(
                                    action=candidate,
                                    row=edited,
                                    delta=quality_delta(baseline, root, edited),
                                )
                            )
                        print(
                            "matched",
                            record["entry"]["sequence"],
                            q,
                            dispersed["cost"],
                            [x["delta"] for x in matched_rows],
                            flush=True,
                        )
                        break
                case = dict(
                    frame=record["entry"]["id"],
                    voxel=q,
                    root=root,
                    scale=scale_rows,
                    exact_matched=matched_rows,
                    new_Actual_calls=env.actual_calls,
                )
                results.append(case)
                save_json(output / (record["entry"]["id"] + ".json"), case)
            finally:
                env.close()
    finally:
        worker.close()
    save_json(output / "summary.json", results)


def compensate(output, source):
    output.mkdir(parents=True, exist_ok=False)
    _, config, protocol = initialize()
    records = {r["entry"]["id"]: r for r in protocol["train"]}
    worker = worker_for(output / "native")
    results = []
    try:
        for case in read_json(source):
            matches = [
                x for x in case["exact_matched"] if x["action"]["layout"] == "dispersed"
            ]
            if not matches:
                continue
            env = FastEnvironment(
                output / case["frame"], records[case["frame"]], worker
            )
            try:
                env.prepare(case["voxel"])
                root = case["root"]
                env.points = read_vertices(root["grid"])[0].astype(np.int64)
                env.current = root
                env.refresh()
                state = SparseState(env, config["structural_budget"])
                trial = matches[0]
                action = restore_counts(state, trial["action"], LocalCoverage(env.grid))
                if action is None:
                    result = dict(
                        frame=case["frame"],
                        voxel=case["voxel"],
                        status="no_legal_count_restoration",
                    )
                else:
                    row, _ = env.transition(action)
                    result = dict(
                        frame=case["frame"],
                        voxel=case["voxel"],
                        action=action,
                        root=root,
                        repaired=row,
                        dispersed=trial,
                        delta_from_root=quality_delta(env.frame.base, root, row),
                        delta_from_dispersed=quality_delta(
                            env.frame.base, trial["row"], row
                        ),
                        new_Actual=env.actual_calls,
                    )
                results.append(result)
                save_json(output / (case["frame"] + ".json"), result)
                print(
                    "compensation",
                    case["frame"],
                    result.get("delta_from_dispersed"),
                    flush=True,
                )
            finally:
                env.close()
    finally:
        worker.close()
    save_json(output / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compensate-from", type=Path)
    args = parser.parse_args()
    if args.compensate_from:
        compensate(args.output, args.compensate_from)
    else:
        headroom(args.output)
