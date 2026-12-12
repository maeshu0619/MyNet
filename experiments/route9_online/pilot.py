"""同一の訓練Rootに揃え、4構成を各1更新だけActualで動作比較する。"""
import argparse
import time
from pathlib import Path

import torch

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import worker_for
from experiments.route9_precision.study import execute, snapshot

from .foundation import Environments, Foundation
from .learning import Learner, MODES
from .proposal import View
from .run import DEFAULT, Budget, lock, log_line


def probe(run, seed, limit):
    foundation = Foundation(run)
    cfg = dict(DEFAULT, seed=seed, train_widths=[1.75])
    budget = Budget(run / "pilot_actual.json", limit)
    worker = worker_for(run / f"native_pilot_{time.time_ns()}")
    envs = Environments(run, worker, budget)
    try:
        # 直前の短時間動作確認と同じ訓練形状を用いる。分割外は使わない。
        r = next(x for x in foundation.groups["train"] if "0638" in x["entry"]["id"])
        env = envs.get(r)
        q = 1.75
        _, pool, anchor = foundation.setup(env, q)
        state = snapshot(env)
        rd = execute(env, state, anchor)
        results = {}
        for label in (*MODES, "joint_reference"):
            mode = "joint" if label == "joint_reference" else label
            for key, value in state.items():
                setattr(env, key, value)
            view = View(pool, anchor)
            calls = env.actual_calls
            torch.manual_seed(seed)
            group = Learner(
                dict(cfg, mode=mode, reference_every=int(label == "joint_reference"))
            )
            torch.manual_seed(seed + 7)
            try:
                row = group.step(view, rd)
                row.update(
                    actual=env.actual_calls - calls,
                    actor_parameters=sum(p.numel() for p in group.actor.parameters())
                    if group.learn_generator
                    else 0,
                    score_parameters=sum(p.numel() for p in group.value.parameters()),
                )
                results[label] = row
            finally:
                view.close()
            print("PILOT", label, row["distinct"], row["oracle_reward"], flush=True)
        base, augmented = results["joint"], results["joint_reference"]
        count = base["behavior_count"]
        if (
            base["actions"] != augmented["actions"][:count]
            or base["actor_grad"] != augmented["actor_grad"]
            or base["actor_update"] != augmented["actor_update"]
        ):
            raise AssertionError("非方策候補がActorの勾配を変化させた")
        result = dict(
            seed=seed,
            states=1,
            update_per_arm=1,
            actual=budget.used,
            condition=dict(frame=env.entry["id"], voxel=q, anchor_bits=rd["bits"]),
            records=results,
        )
        import json

        atomic_json(run / "pilot.json", json.loads(log_line(result)))
    finally:
        envs.close()
        worker.close()


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=309)
    parser.add_argument("--actual-budget", type=int, default=8)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "8192")
    with lock(run):
        probe(run, args.seed, args.actual_budget)
