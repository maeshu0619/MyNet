"""学習条件の上位候補を実符号化し、負例も含む比較バンクを保存する。"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.route9.fast_environment import digest
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import initialize, read_json, worker_for
from experiments.route9_joint.value import ValuePolicy, initial_state
from experiments.route9_precision.learner import Ranker
from experiments.route9_precision.plan import DEVELOPMENT_FRAMES
from experiments.route9_precision.plan import RELEASE as OLD_RELEASE
from experiments.route9_precision.study import (
    Budget,
    Observations,
    SharedWorker,
    compare,
    execute,
    snapshot,
)
from utils.bdrate.io import sha256

from . import plan
from .candidates import CandidateSet


class Environment(Observations):
    def encode(self, points):
        path = (
            plan.PREVIOUS
            / "actual_cache"
            / self.worker.contract
            / self.entry["source_sha256"]
            / str(self.v)
            / digest(points)
            / self.metric_key
            / "row.json"
        )
        if path.exists():
            self.reused_calls += 1
            return read_json(path)
        return super().encode(points)


def system(output):
    root, cfg, protocol = initialize()
    copied = plan.protect(output)
    previous = read_json(OLD_RELEASE)
    if sha256(previous["checkpoint"]) != previous["checkpoint_sha256"]:
        raise ValueError("分散Prune比較checkpointの変更")
    older = ValuePolicy().eval()
    older.load_state_dict(
        torch.load(previous["checkpoint"], map_location="cpu")["value"]
    )
    protected = Ranker().eval()
    protected.load_state_dict(
        torch.load(copied / "checkpoint.pth", map_location="cpu")["model"]
    )
    for m in (older, protected):
        m.requires_grad_(False)
    training = [protocol["train"][i] for i, _ in plan.TRAIN + plan.FOLLOW]
    development = [protocol["train"][i] for i in DEVELOPMENT_FRAMES]
    subsets = [training, development, protocol["validation"]]
    hashes = [{row["entry"]["source_sha256"] for row in subset} for subset in subsets]
    if (hashes[0] & hashes[1]) or (hashes[0] & hashes[2]) or (hashes[1] & hashes[2]):
        raise ValueError("訓練・固定・開発Validationで入力hashが重複")
    return root, cfg, protocol, older, protected


def order_rows(rows, x, model=None):
    approximate = -x[:, 43:45].max(1)
    result = []
    options = [i for i, r in enumerate(rows) if i and r["proposer"] == "existing"]
    tail = [i for i, r in enumerate(rows) if i and r["proposer"] != "existing"]
    best = lambda ids: sorted(ids, key=lambda i: (-approximate[i], i))
    # 既存上位、同予算置換、別の構造候補を並べて実測する。悪化候補は残す。
    result.extend(best(options)[:3])
    for kind, count in (
        ("matching_x0", 2),
        ("parent_where", 2),
        ("cover_grid", 2),
        ("repair", 1),
    ):
        result.extend(best([i for i in tail if rows[i]["proposer"] == kind])[:count])
    result += best(tail) + best(options)
    if model is not None:
        with torch.no_grad():
            priority = -model(torch.from_numpy(x)).amax(1).numpy()
        result = (
            list(sorted(range(1, len(x)), key=lambda i: (-priority[i], i))[:4])
            + best([i for i in tail if rows[i]["proposer"] == "parent_where"])[:2]
            + result
        )
    return list(dict.fromkeys(result))


def collect(output, follow=False, active=None):
    root, cfg, protocol, old, base = system(output)
    rows = plan.FOLLOW if follow else plan.TRAIN
    limit = plan.FOLLOW_LIMIT if follow else plan.TRAIN_LIMIT
    directory = output / ("bank_follow" if follow else "bank")
    directory.mkdir(exist_ok=True)
    spent = sum(read_json(f)["new_actual"] for f in directory.glob("*.json"))
    budget = Budget(limit - spent)
    if active:
        from .model import load
    predictor = load(active)[0] if active else None
    native = worker_for(output / f"native_{time.time_ns()}")
    worker = SharedWorker(native)
    try:

        def measured(position):
            i, q = position
            path = directory / f"{i:02d}_{q}.json"
            if path.exists():
                return
            env = Environment(output, protocol["train"][i], worker, budget)
            t = time.perf_counter()
            try:
                initial, done, _ = initial_state(env, root, cfg, q)
                row = dict(
                    frame=env.entry["id"],
                    voxel=q,
                    root=initial,
                    anchor=initial,
                    samples=[],
                )
                if not done:
                    pool = CandidateSet(env, cfg["structural_budget"], old, base)
                    options = pool.generate(parent_moves=follow)
                    x = pool.encode(options)
                    state = snapshot(env)
                    anchor = execute(env, state, pool.anchor)
                    row.update(
                        anchor=anchor,
                        anchor_action=pool.anchor,
                        proposals=len(options),
                        base_scores=pool.anchor_audit,
                    )
                    indices = order_rows(options, x, predictor)
                    for j in indices[: (8 if follow else 9)]:
                        calls = env.actual_calls
                        result = execute(env, state, options[j])
                        row["samples"].append(
                            dict(
                                action=options[j],
                                x=x[j].tolist(),
                                y=compare(env.frame.base, anchor, result),
                                rd=result,
                                new_actual=env.actual_calls - calls,
                            )
                        )
                row.update(
                    new_actual=env.actual_calls,
                    reused=env.reused_calls,
                    seconds=time.perf_counter() - t,
                )
                atomic_json(path, row)
                wins = sum(
                    x["y"] is not None and max(x["y"]) < 0 for x in row["samples"]
                )
                print(
                    "ACTUAL",
                    i,
                    q,
                    len(row["samples"]),
                    wins,
                    row["new_actual"],
                    round(row["seconds"], 1),
                    flush=True,
                )
            finally:
                env.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(measured, rows))
    finally:
        native.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--active", type=Path)
    a = parser.parse_args()
    collect(a.output, a.follow, a.active)
