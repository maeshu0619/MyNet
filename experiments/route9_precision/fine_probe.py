"""細かい量子化幅での編集量拡大を、計画固定後にActualで確かめる。"""
import argparse
import json
import time
from pathlib import Path

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_joint.value import initial_state

from .edits import Edits
from .evaluate import evaluate
from .learner import train
from .study import Budget, Observations, compare, execute, snapshot, system

STATES = ((0, 1.5), (1, 1.75), (3, 1.75), (8, 1.25))
AMOUNTS = (64, 80, 96, 128)
EXTRA_ACTUAL_LIMIT = 32
TRIAL = ("11_fine_plus", 938, "pair", "fine_plus", 0.10)


def probe(output):
    root, config, old, protocol, _ = system(output)
    directory = output / "bank_fine_plus"
    directory.mkdir(exist_ok=True)
    spec = output / "fine_plus_plan.json"
    manifest = dict(
        states=STATES,
        amounts=AMOUNTS,
        actual_limit=EXTRA_ACTUAL_LIMIT,
        reason="細かい幅で64セルのActual改善を確認",
    )
    if spec.exists():
        if read_json(spec) != json.loads(json.dumps(manifest)):
            raise ValueError("追加診断の計画不一致")
    else:
        atomic_json(spec, manifest)
    spent = sum(read_json(p)["new_actual"] for p in directory.glob("*.json"))
    budget = Budget(EXTRA_ACTUAL_LIMIT - spent)
    worker = worker_for(output / f"native_{time.time_ns()}")
    try:
        for i, q in STATES:
            path = directory / f"{i:02d}_{q}.json"
            if path.exists():
                continue
            env = Observations(output, protocol["train"][i], worker, budget)
            t = time.perf_counter()
            try:
                before, done, _ = initial_state(env, root, config, q)
                info = dict(
                    frame=env.entry["id"],
                    voxel=q,
                    root=before,
                    GT=env.frame.base,
                    anchor=before,
                    samples=[],
                )
                if not done:
                    source = snapshot(env)
                    edits = Edits(env, config["structural_budget"], old)
                    options = [
                        a
                        for a in edits.generate("fine_plus")
                        if a["variant"] == "wide" and a["scope"] in AMOUNTS
                    ]
                    x = edits.encode(options)
                    for a, y in zip(options, x):
                        calls = env.actual_calls
                        row = execute(env, source, a)
                        info["samples"].append(
                            dict(
                                action=a,
                                x=y.tolist(),
                                y=compare(env.frame.base, before, row),
                                row=row,
                                phase=1,
                                new_actual=env.actual_calls - calls,
                            )
                        )
                info.update(
                    new_actual=env.actual_calls,
                    reused=env.reused_calls,
                    seconds=time.perf_counter() - t,
                )
                atomic_json(path, info)
                print(
                    "FINE",
                    i,
                    q,
                    [(a["action"]["scope"], a["y"]) for a in info["samples"]],
                    flush=True,
                )
            finally:
                env.close()
    finally:
        worker.close()
    pairs = []
    for path in sorted(directory.glob("*.json")):
        d = read_json(path)
        by = {a["action"]["scope"]: a["y"] for a in d["samples"] if a["y"] is not None}
        if 64 not in by:
            continue
        gains = [
            n
            for n in (80, 96, 128)
            if n in by and all(b < a - 0.025 for a, b in zip(by[64], by[n]))
        ]
        pairs.append(dict(frame=d["frame"], voxel=d["voxel"], gains=gains, labels=by))
    # 複数形状・幅で64セルを上回る実測があった場合だけ採点器を学習する。
    qualified = sum(bool(x["gains"]) for x in pairs) >= 2
    atomic_json(output / "fine_plus_probe.json", dict(cases=pairs, qualified=qualified))
    return qualified


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--probe-only", action="store_true")
    a = p.parse_args()
    if probe(a.output) and not a.probe_only:
        train(a.output, TRIAL, 40)
        evaluate(a.output, [TRIAL[0]], "fixed", "fixed_fine_plus")
        evaluate(a.output, [TRIAL[0]], "development", "development_fine_plus")


if __name__ == "__main__":
    main()
