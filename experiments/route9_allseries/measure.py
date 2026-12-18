"""候補を評価前に凍結し、同一基準Planから小規模Actualを行う。"""

import argparse
from pathlib import Path
import time

import numpy as np

from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9_count_joint.collect import signature
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.run import Budget, lock
from experiments.route9_patch_rd.patch import Patches
from experiments.route9_patch_rd.run import outcome
from experiments.route9_rd_explore.run import CACHE, Directional, get_grid
from utils.bdrate.io import sha256

from .actions import assemble, local_count, materialize, pool, simple
from .baseline import CASCADE, DOMAIN, OLD, PREV, freeze

PROBES = (2.25, 3.0)
ACTION_FROM = 1.75
SEED = 854
RULE = dict(
    from_width=ACTION_FROM,
    probe=list(PROBES),
    seed=SEED,
    amount=[1, 4, 12],
    depth=[3, 4, 5, 6],
    phil="保存済み規則を再現",
)


def key(x, orig):
    counts = np.asarray([len(x), len(unique_rows(x // 2))], dtype=np.int64)
    return (unique_rows(x // 4).tobytes(), counts.tobytes(), tuple(orig))


def make_extended(points, root, context, orig, q, bits):
    p, all_moves = pool(points, root, context, orig, SEED)
    plans = {}
    for level, families in all_moves.items():
        for mode, moves in families.items():
            if not moves:
                continue
            for amount in (1, 4, 12):
                cap = min(96, max(16, int(np.ceil(len(p.cells.keys) * 0.009))))
                selected = assemble(moves, level, cap, amount)
                if len(selected) == amount:
                    name = f"{mode}_{level}_{amount}"
                    plans[name] = materialize(p, q, bits, name, selected, level, mode)
    if q in PROBES:
        # 同一Source・同一編集費用で移送先だけを変える追加対照。
        for level in (4, 5, 3):
            families = all_moves.get(level, {})
            left = families.get("merge", [])
            right = {}
            for move in sorted(families.get("restore", []), key=lambda m: m.coverage):
                right.setdefault(tuple(move.source), move)
            paired = [
                (m, right[tuple(m.source)]) for m in left if tuple(m.source) in right
            ]
            if not paired:
                continue
            a, b = min(paired, key=lambda z: z[0].coverage + z[1].coverage)
            for fam, move in (("merge", a), ("restore", b)):
                label = f"matched_{fam}"
                plans[label] = materialize(p, q, bits, label, [move], level, fam)
            if q == 3.0:
                edited, layout = plans["matched_restore"]
                added = local_count(p, edited, [b])
                control = local_count(p, points, [b])
                if (
                    added is not None
                    and control is not None
                    and len(added) - len(edited) == len(control) - len(points)
                ):
                    for label, array, base_cost, moves in (
                        ("local_count_joint", added, layout["cost"], [b]),
                        ("local_count_only", control, 0, []),
                    ):
                        actual_cost = base_cost + len(control) - len(points)
                        plans[label] = (
                            array,
                            dict(
                                name=label,
                                level=level,
                                family="count",
                                amount=1,
                                cost=actual_cost,
                                features=None,
                                sources=[m.source.tolist() for m in moves],
                                destinations=[b.target.tolist()],
                            ),
                        )
            break
    return plans


def freeze_plans(run, series, base_dir, e, q):
    folder = run / "plans" / series / str(q)
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / "plans.json"
    if metadata.exists():
        return read_json(metadata)
    if q < ACTION_FROM:
        result = dict(rule="Keep", plans={}, screen=[])
        atomic_json(metadata, result)
        return result
    base = read_json(base_dir / "baseline.json")
    old = base["anchor"]
    points, reference = get_grid(old), get_grid(base["root"])
    orig = np.asarray(signature(old)["origin"], dtype=np.int64)
    with np.load(old["actual"]["native_context"]) as f:
        context = (f["coords"], f["probability"])
    t = time.perf_counter()
    plans = make_extended(points, reference, context, orig, q, old["bits"])
    if series == "phil":
        prior = CASCADE / "curve9/phil" / str(q)
        reg = read_json(prior / "selection.json")
        if reg["mode"] != "Keep":
            plans["Rule"] = (
                np.load(prior / "selected.npy"),
                dict(
                    name="Rule",
                    family="frozen",
                    amount=2,
                    level=int(reg["mode"][1]),
                    features=None,
                    sources=[],
                    destinations=[],
                    cost=reg["cost"],
                ),
            )
    else:
        moves = simple(points, reference, context, orig, q, e["dataset"])
        if moves:
            # Sourceが最後まで単一の階層を特徴に記録する。
            src = moves[0].source
            x2 = unique_rows(points // 4)
            level = max(
                l
                for l in (3, 4, 5)
                if (np.all(x2 // 2 ** (l - 2) == src // 2 ** (l - 2), axis=1)).sum()
                == 1
            )
            p = Patches(points, reference, *context, orig)
            plans["Rule"] = materialize(
                p, q, old["bits"], "Rule", moves, level, "merge"
            )
    seen = {key(points, orig): "Keep"}
    unique, aliases, names = {}, {}, []
    for name in sorted(
        plans, key=lambda n: (n != "Rule", not n.startswith("matched"), n)
    ):
        x, spec = plans[name]
        id_ = key(x, orig)
        if id_ in seen:
            aliases[name] = seen[id_]
            continue
        seen[id_] = name
        target = folder / (name + ".npy")
        np.save(target, x)
        unique[name] = dict(spec, file=str(target), file_sha256=sha256(target))
        names.append(name)
    chosen = []
    if q in PROBES:
        chosen.extend(n for n in names if n.startswith("matched"))
        # 多数の親を束ねる案を、実測前に幾何コストを基に1件だけ選ぶ。
        for value in (1, 4, 12):
            valid = [
                unique[n]
                for n in names
                if n != "Rule"
                and unique[n]["amount"] == value
                and unique[n]["features"] is not None
                and not n.startswith("matched")
            ]
            if valid:
                chosen.append(
                    min(
                        valid,
                        key=lambda a: a["features"][-2] - 0.08 * a["features"][10],
                    )["name"]
                )
        if e["sequence"] in ("david", "loot", "phil"):
            chosen.extend(n for n in names if n.startswith("local_count"))
    elif q >= 2:
        valid = [
            a
            for a in unique.values()
            if a["features"] is not None and a["name"] != "Rule" and a["amount"] >= 4
        ]
        if valid:
            chosen.append(
                min(valid, key=lambda a: a["features"][-2] - 0.08 * a["features"][10])[
                    "name"
                ]
            )
    rule = aliases.get("Rule", "Rule" if "Rule" in unique else "Keep")
    result = dict(
        rule=rule,
        plans=unique,
        aliases=aliases,
        screen=sorted(set(chosen)),
        proposal_seconds=time.perf_counter() - t,
    )
    atomic_json(metadata, result)
    return result


class Experiment:
    def __init__(self, run, budget, label):
        self.run = run
        self.cohort = read_json(run / "cohort.json")["records"]
        self.budget = Budget(run / f"{label}_actual.json", budget)
        self.worker = worker_for(run / f"native_{label}_{time.time_ns()}")
        self.envs = Environments(
            run, self.worker, self.budget, CACHE + (PREV, OLD, CASCADE, DOMAIN)
        )
        self.geometries = {}

    def close(self):
        self.envs.close()
        self.worker.close()

    def base(self, series, q):
        return read_json(self.run / "baselines" / series / str(q) / "baseline.json")

    def plans(self, series, q):
        return read_json(self.run / "plans" / series / str(q) / "plans.json")

    def evaluate(self, series, q, name):
        dest = self.run / "actual" / series / str(q) / (name + ".json")
        if dest.exists():
            return read_json(dest)
        if name == "Keep":
            return dict(row=self.base(series, q)["anchor"], cost=0, axes=[0.0, 0.0])
        record = self.cohort[series]
        old = self.base(series, q)
        spec = self.plans(series, q)["plans"][name]
        if sha256(spec["file"]) != spec["file_sha256"]:
            raise ValueError("凍結候補の座標が変化")
        env = self.envs.get(record)
        # この候補では標準Actorの再推論をせず、保存した9点のGTだけを使用する。
        env.frame.base = [
            self.base(series, width)["native"] for width in record["entry"]["voxels"]
        ]
        env.ready = True
        env.v = q
        if (series, q) not in self.geometries:
            self.geometries.clear()
            self.geometries[series, q] = Directional(record["entry"], old["anchor"])
        row = outcome(
            env,
            old["anchor"],
            record["entry"],
            np.load(spec["file"]),
            self.geometries[series, q],
            spec,
            0.0,
        )
        if row["cost"] != spec["cost"]:
            raise ValueError("予算と編集集合の差が不一致")
        if spec["family"] != "count" and row["row"]["n1"] != old["anchor"]["n1"]:
            raise ValueError("移送でN1が変化")
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(dest, row)
        print(
            "ACTUAL",
            series,
            q,
            name,
            row["cost"],
            row["axes"],
            self.budget.used,
            flush=True,
        )
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget", type=int, default=145)
    p.add_argument("--stage", choices=("plans", "screen"), default="screen")
    a = p.parse_args()
    run = a.run
    guard = run / "planning" if a.stage == "plans" else run
    guard.mkdir(exist_ok=True)
    with lock(guard):
        freeze(run / "rule.json", RULE)
        records = read_json(run / "cohort.json")["records"]
        roster = [
            (name, q) for name, r in records.items() for q in r["entry"]["voxels"]
        ]
        if a.stage == "plans":
            manifest = {}
            for name, q in roster:
                source = run / "baselines" / name / str(q)
                while not (source / "baseline.json").is_file():
                    time.sleep(1)
                result = freeze_plans(run, name, source, records[name]["entry"], q)
                manifest[f"{name}/{q}"] = sha256(
                    run / "plans" / name / str(q) / "plans.json"
                )
                print(
                    "PLANS", name, q, len(result["plans"]), result["rule"], flush=True
                )
            freeze(run / "frozen_plans.json", manifest)
            return
        frozen = read_json(run / "frozen_plans.json")
        for name, q in roster:
            path = run / "plans" / name / str(q) / "plans.json"
            if sha256(path) != frozen[f"{name}/{q}"]:
                raise ValueError("実測開始前の候補ハッシュと不一致")
        experiment = Experiment(run, a.budget, "screen")
        try:
            for name, q in roster:
                plans = experiment.plans(name, q)
                for mode in sorted(set(plans["screen"] + [plans["rule"]]) - {"Keep"}):
                    experiment.evaluate(name, q, mode)
        finally:
            experiment.close()


if __name__ == "__main__":
    main()
