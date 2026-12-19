"""固定した分割と凍結Route9入力、測定キャッシュの接続。"""

from collections import OrderedDict
from pathlib import Path
import hashlib
import time

import numpy as np

from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9_allseries.baseline import CASCADE, DOMAIN, ROLE, protect, freeze
from experiments.route9_allseries.measure import OLD, PREV
from experiments.route9_best.release import EVIDENCE, LOG, verified_selector
from experiments.route9_count_joint.collect import signature
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_online.run import Budget
from experiments.route9_precision.study import compare
from experiments.route9_rd_explore.run import CACHE, anchors, get_grid
from experiments.route9_selector.evaluate import Selector
from utils.bdrate.io import sha256

from .proposal import Space

SOURCE = LOG / "route9_allseries_20261218"
MIN_WIDTH = 1.75


def split(foundation, cached):
    records = read_json(SOURCE / "cohort.json")["records"]
    result = {role: {} for role in ("train", "calibration", "internal")}
    for name, record in records.items():
        result[ROLE[name]][name] = record
    if not cached:
        train = result["train"]
        hashes = {v["entry"]["source_sha256"] for v in train.values()}
        for record in foundation.groups["train"]:
            e = record["entry"]
            if (
                ROLE.get(e["sequence"]) == "train"
                and e["source_sha256"] not in hashes
                and "test" not in e.get("role", "").lower()
            ):
                train[e["id"]] = record
                hashes.add(e["source_sha256"])
    all_hashes = []
    for group in result.values():
        for r in group.values():
            e = r["entry"]
            if sha256(e["source"]) != e["source_sha256"]:
                raise ValueError("入力点群のhashが不一致")
            all_hashes.append(e["source_sha256"])
    if len(set(all_hashes)) != len(all_hashes):
        raise ValueError("分割間で点群が重複")
    return result


class State:
    def __init__(self, name, record, q, base, gt, seed):
        self.name, self.record, self.q = name, record, q
        self.anchor, self.root, self.gt = base["anchor"], base["root"], gt
        self.sig = signature(self.anchor)
        self.rng_seed = seed
        self.space = None

    def actions(self):
        if self.space is None:
            a = self.anchor
            with np.load(a["actual"]["native_context"]) as f:
                self.space = Space(
                    get_grid(a),
                    get_grid(self.root),
                    (f["coords"], f["probability"]),
                    np.asarray(self.sig["origin"]),
                    self.q,
                    a["bits"],
                    self.rng_seed,
                )
        return self.space


class Corpus:
    state_capacity = 4

    def __init__(self, root, budget, cached, reuse=(), *, worker_factory=worker_for):
        self.root, self.states = root, OrderedDict()
        self.foundation = Foundation(root)
        protect(root)
        self.groups = split(self.foundation, cached)
        freeze(root / "split.json", self.groups)
        self.records = {k: v for g in self.groups.values() for k, v in g.items()}
        # 旧固定・開発Validationは別名で公開し、既定の学習分割から隔離する。
        self.formal = {
            role: [f"{role}/{r['entry']['id']}" for r in self.foundation.groups[role]]
            for role in ("fixed", "development")
        }
        for role, names in self.formal.items():
            self.records.update(zip(names, self.foundation.groups[role]))
        self.selector = Selector(verified_selector(), self.foundation)
        self.budget = Budget(root / "actual_budget.json", budget)
        self.worker = worker_factory(root / f"native_{time.time_ns()}")
        self.envs = Environments(
            root,
            self.worker,
            self.budget,
            tuple(reuse) + CACHE + (SOURCE, PREV, OLD, CASCADE, DOMAIN),
        )
        self.hits = 0

    def close(self):
        self.envs.close()
        self.worker.close()

    def base(self, name, q):
        if "/" in name:
            formal = read_json(EVIDENCE / name / f"q_{q}.json")
            gt = next(
                r for r in baseline_rows(self.records[name]) if r["voxel_size"] == q
            )
            return dict(anchor=formal["final"], root=formal["root"], native=gt)

        path = SOURCE / "baselines" / name / str(q) / "baseline.json"
        if path.is_file():
            return read_json(path)
        path = self.root / "anchors" / name / str(q)
        path.mkdir(parents=True, exist_ok=True)
        saved = path / "baseline.json"
        return (
            read_json(saved)
            if saved.is_file()
            else anchors(
                path,
                self.foundation,
                self.selector,
                self.envs.get(self.records[name]),
                q,
            )
        )

    def state(self, name, q, seed):
        k = (name, q, seed)
        if k not in self.states:
            if len(self.states) >= self.state_capacity:
                self.states.popitem(last=False)
            base = self.base(name, q)
            widths = self.records[name]["entry"]["voxels"]
            if "/" in name:
                gt = baseline_rows(self.records[name])
            elif (SOURCE / "baselines" / name).is_dir():
                gt = [self.base(name, w)["native"] for w in widths]
            else:
                cache = self.root / "anchors" / name / "native_curve.json"
                if not cache.exists():
                    env = self.envs.get(self.records[name])
                    env.prepare_baseline()
                    atomic_json(cache, [r for r in env.frame.base])
                gt = read_json(cache)
            self.states[k] = State(name, self.records[name], q, base, gt, seed)
        self.states.move_to_end(k)
        return self.states[k]

    def measure(self, state, points, preview):
        if points is None:
            return state.anchor, [0.0, 0.0], "keep"
        env = self.envs.get(state.record)
        env.frame.base, env.ready, env.v = state.gt, True, state.q
        before = self.budget.used
        row = env.encode(points)
        if before == self.budget.used:
            self.hits += 1
        sig = signature(row)
        if (
            row["bits"] != preview["bits"]
            or sig["origin"] != state.sig["origin"]
            or sig["counts"] != state.sig["counts"]
            or sig["width"] != state.sig["width"]
            or not np.array_equal(
                np.load(row["actual"]["low"]), np.load(preview["order"])
            )
        ):
            raise ValueError("Actualと確定長、順序またはN0/N1が不一致")
        axes = compare(state.gt, state.anchor, row)
        if axes is None:
            # 共通品質範囲外を利得と誤認しない。罰則は別列に記録する。
            return row, None, "outside"
        return row, axes, "actual"

    def space_digest(self, state, points):
        a = state.actions()
        from experiments.route9_allseries.measure import key

        k = key(points, a.origin)
        return hashlib.sha256(
            k[0] + k[1] + np.asarray(k[2], dtype=np.int64).tobytes()
        ).hexdigest()
