"""固定した訓練候補群だけをActual測定し、途中ファイルから再開できる。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import math
import os
from pathlib import Path
import time

import torch

from experiments.route9.fast_environment import digest
from experiments.route9_joint.common import worker_for, read_json
from experiments.route9_online.learning import candidate_digest
from experiments.route9_online.run import Budget, LimitReached, lock
from experiments.route9_online.foundation import Foundation
from experiments.route9.run import atomic_json
from experiments.route9_precision.study import SharedWorker, compare, execute, snapshot
from experiments.route9_stability.learning import restore, limitation
from experiments.route9_stability.proposal import Proposer, selected_key
from experiments.route9_stability.run import CachedEnvironment
from utils.bdrate.io import sha256

from .candidates import ViewFeatures, SUPPORTED, PROTOCOL

# 旧Onlineで既に触れた訓練フレームを両レート帯から固定する。
TRAIN = (
    ("8i_longdress_longdress_vox10_1251_977114fd", 1.25),
    ("8i_soldier_soldier_vox10_0638_2eb66676", 1.25),
    ("8i_longdress_longdress_vox10_1126_27b6edd4", 1.5),
    ("8i_redandblack_redandblack_vox10_1552_5056b1d1", 1.75),
    ("8i_loot_loot_vox10_1075_2f11215f", 2.25),
    ("8i_loot_loot_vox10_1202_59030e80", 2.5),
    ("8i_soldier_soldier_vox10_0611_713632ad", 3.0),
    ("8i_soldier_soldier_vox10_0737_cd54a4d9", 3.0),
)
EXTRA = (
    ("8i_soldier_soldier_vox10_0611_713632ad", 1.25),
    ("8i_soldier_soldier_vox10_0638_2eb66676", 1.75),
    ("8i_redandblack_redandblack_vox10_1650_ad13fd7e", 3.0),
    ("8i_longdress_longdress_vox10_1156_304a9312", 2.25),
)


def actor_from(path, foundation):
    p = torch.load(path, map_location="cpu")
    if p["bundle"] != foundation.bundle:
        raise ValueError("Actorと基準Planの依存関係が不一致")
    model = Proposer()
    model.load_state_dict(p["actor"])
    return model.eval().requires_grad_(False)


class LockedBudget(Budget):
    def __init__(self, path, limit):
        super().__init__(path, limit)
        self.mutex = Lock()

    def charge(self):
        with self.mutex:
            super().charge()


class BankEnvironment(CachedEnvironment):
    def encode(self, points):
        if self.extra is not None:
            p = (
                self.extra
                / "actual_cache"
                / self.worker.contract
                / self.entry["source_sha256"]
                / str(self.v)
                / digest(points)
                / self.metric_key
                / "row.json"
            )
            if p.is_file():
                self.reused_calls += 1
                return read_json(p)
        return super().encode(points)


def collect(output, actor_path, states, limit, reuse=None):
    output.mkdir(parents=True, exist_ok=True)
    foundation = Foundation(output)
    resolved = actor_path.resolve()
    key = dict(
        checkpoint=str(resolved),
        sha256=sha256(resolved),
        bundle=foundation.bundle,
        proposal=PROTOCOL,
    )
    manifest = output / "actor.json"
    if manifest.exists() and read_json(manifest) != key:
        raise ValueError("測定bankのActorが変化")
    atomic_json(manifest, key)
    actor = actor_from(resolved, foundation)
    roster = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    if not all(k in roster and q in SUPPORTED for k, q in states):
        raise ValueError("検証用フレームの混入")
    bank = output / "bank"
    bank.mkdir(exist_ok=True)
    worker = worker_for(output / f"native_{time.time_ns()}")
    shared = SharedWorker(worker)
    budget = LockedBudget(output / "budget.json", limit)

    def measure(item):
        frame, width = item
        file = bank / f"{frame}_{width}.json"
        if file.exists():
            return
        env = BankEnvironment(output, roster[frame], shared, budget)
        env.extra = reuse
        try:
            before, hits = env.actual_calls, env.reused_calls
            t = time.perf_counter()
            root, pool, action = foundation.setup(env, width)
            if pool is None:
                return
            snap = snapshot(env)
            anchor = execute(env, snap, action)
            restore(env, snap)
            view = ViewFeatures(pool, action)
            try:
                with torch.no_grad():
                    rows = view.shortlist(actor)
                    v = view.vectors(rows)
                rows_out = []
                for i, (row, x) in enumerate(zip(rows, v)):
                    rd = execute(env, snap, row)
                    y = compare(env.frame.base, anchor, rd)
                    rate = 100 * math.log(rd["bits"] / anchor["bits"])
                    rows_out.append(
                        dict(
                            index=i,
                            kind=row.get("proposal"),
                            identity=candidate_digest(selected_key(row)),
                            x=x.tolist(),
                            y=y,
                            rate=rate,
                            reason=limitation(env.frame.base, anchor, rd)
                            if y is None
                            else [],
                            rd=rd,
                            action=row,
                        )
                    )
            finally:
                view.close()
            out = dict(
                frame=frame,
                q=width,
                root=root,
                anchor=anchor,
                samples=rows_out,
                actual=env.actual_calls - before,
                reuse=env.reused_calls - hits,
                seconds=time.perf_counter() - t,
            )
            atomic_json(file, out)
            print(
                "BANK",
                frame,
                width,
                len(rows_out),
                out["actual"],
                sum(s["y"] is not None and max(s["y"]) < 0 for s in rows_out),
                flush=True,
            )
        finally:
            env.close()

    try:
        with ThreadPoolExecutor(max_workers=2) as threads:
            list(threads.map(measure, states))
    finally:
        worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--budget", type=int, default=65)
    s = p.add_mutually_exclusive_group()
    s.add_argument("--extra", action="store_true")
    s.add_argument("--states", type=Path)
    p.add_argument("--reuse", type=Path)
    a = p.parse_args()
    states = (
        [(r["frame"], float(r["voxel"])) for r in read_json(a.states)]
        if a.states is not None
        else EXTRA
        if a.extra
        else TRAIN
    )
    if not states or len(set(states)) != len(states):
        p.error("測定条件のリストは空または重複を含められません")
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        try:
            collect(a.run, a.actor, states, a.budget, a.reuse)
        except LimitReached as error:
            print(error, flush=True)
