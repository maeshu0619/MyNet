"""固定・開発それぞれの4形状×9点で、精密化の有無を比較する。"""
import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_joint.value import initial_state
from experiments.route9_precision.evaluate import normalize, same_actual, show_action
from experiments.route9_precision.plan import DEVELOPMENT_FRAMES
from experiments.route9_precision.study import Budget, SharedWorker, execute, snapshot
from utils.bdrate.io import sha256

from . import plan
from .actual import Environment, system
from .candidates import CandidateSet, identity
from .model import choose, load

CONTROLS = ("Root", "Prune", "Protected")


def formal(output, names, force_group=None):
    root, config, protocol, old, protected = system(output)
    models = {}
    hashes = {}
    for n in names:
        file = output / "training" / n / "checkpoint.pth"
        models[n] = load(file)
        hashes[n] = sha256(file)
    parent = output / "evaluation"
    parent.mkdir(exist_ok=True)
    tag = "_".join(names)
    used = sum(read_json(f)["new_actual"] for f in parent.glob("*/*/q_*.json"))
    budget = Budget(plan.FORMAL_LIMIT - used)
    native = worker_for(output / f"native_{time.time_ns()}")
    worker = SharedWorker(native)
    try:
        for group in (force_group,) if force_group else ("fixed", "development"):
            out = parent / f"{group}_{tag}"
            out.mkdir(exist_ok=True)
            source = plan.PREVIOUS / "evaluation" / f"{group}_fine_plus"
            records = (
                protocol["validation"]
                if group == "fixed"
                else [protocol["train"][i] for i in DEVELOPMENT_FRAMES]
            )

            def case(record):
                key = record["entry"]["id"]
                env = Environment(output, record, worker, budget)
                destination = out / key
                destination.mkdir(exist_ok=True)
                widths = []
                try:
                    env.prepare_baseline()
                    for q in record["entry"]["voxels"]:
                        path = destination / f"q_{q}.json"
                        reference = read_json(source / key / f"q_{q}.json")
                        orig = reference["results"]["11_fine_plus"]
                        if path.exists():
                            result = read_json(path)
                            if result["hashes"] != hashes:
                                raise ValueError("検証中にcheckpointが変化")
                        else:
                            t = time.perf_counter()
                            calls, hits = env.actual_calls, env.reused_calls
                            observations = {n: orig for n in names}
                            modes = {
                                n: {"type": "baseline", "scored": 1} for n in names
                            }
                            proposed = {}
                            if 1.25 <= q <= 1.75:
                                root_now, done, _ = initial_state(env, root, config, q)
                                if not same_actual(root_now, reference["root"]):
                                    raise ValueError("RootのActual再現に失敗")
                                if not done:
                                    pool = CandidateSet(
                                        env, config["structural_budget"], old, protected
                                    )
                                    state = snapshot(env)
                                    # 実測前に全モデルの採択を固定する。
                                    for n, (net, trial) in models.items():
                                        a, s = choose(pool, net, *trial[3:])
                                        proposed[n] = a
                                        modes[n] = s
                                    anchor = execute(env, state, pool.anchor)
                                    if not same_actual(anchor, orig["rd"]):
                                        raise ValueError("保護済み精密化Planが不一致")
                                    known = {identity(pool.anchor): anchor}
                                    for n, a in proposed.items():
                                        k = identity(a)
                                        if k not in known:
                                            known[k] = execute(env, state, a)
                                        observations[n] = dict(
                                            rd=known[k],
                                            action=show_action(a, pool.anchor),
                                            changed=k != identity(pool.anchor),
                                            proposal=a.get("proposer", "anchor"),
                                        )
                            measurements = {
                                "Root": reference["root"],
                                "Prune": reference["results"]["Protected"]["rd"],
                                "Protected": orig["rd"],
                                **{n: r["rd"] for n, r in observations.items()},
                            }
                            result = dict(
                                q=q,
                                rd=measurements,
                                choices=observations,
                                modes=modes,
                                hashes=hashes,
                                distinct_selected=len(
                                    {identity(a) for a in proposed.values()}
                                ),
                                new_actual=env.actual_calls - calls,
                                reused=env.reused_calls - hits,
                                seconds=time.perf_counter() - t,
                            )
                            atomic_json(path, result)
                        widths.append(result)
                        print(
                            "VALID",
                            group,
                            record["entry"]["sequence"],
                            q,
                            result["new_actual"],
                            flush=True,
                        )
                    bd = {
                        n: curves(env.frame.base, [r["rd"][n] for r in widths])
                        for n in (*CONTROLS, *names)
                    }
                    return key, widths, bd
                finally:
                    env.close()

            with ThreadPoolExecutor(max_workers=2) as pool:
                points = list(pool.map(case, records))
            total = {}
            for n in (*CONTROLS, *names):
                b = [
                    dict(frame=k, BD={"Network": d[n], "Root_only": d["Root"]})
                    for k, w, d in points
                ]
                stats = aggregate(b)
                recorded = (
                    [item["choices"][n] for _, rows, _ in points for item in rows]
                    if n in names
                    else []
                )
                selected = [a for a in recorded if a.get("changed")]
                total[n] = dict(
                    score=vector(stats),
                    curves=stats,
                    frames=b,
                    points=len(points) * 9,
                    changed=len(selected),
                    amounts=dict(Counter(a["action"]["amount"] for a in recorded)),
                    kinds=dict(
                        Counter(a.get("proposal", "baseline") for a in selected)
                    ),
                    added_positions=sum(a["action"]["new_locations"] for a in selected),
                    restored_positions=sum(
                        a["action"]["restored_locations"] for a in selected
                    ),
                )
                total[n]["pchip"] = normalize(total[n])
            expected = read_json(output / "protected" / f"{group}.json")["models"][
                "11_fine_plus"
            ]["score"]
            if total["Protected"]["score"] != expected:
                raise ValueError("比較基準の9点集計が不一致")
            group_data = dict(
                group=group,
                models=total,
                hashes=hashes,
                test_used=False,
                new_actual=sum(i["new_actual"] for _, r, _ in points for i in r),
                reused=sum(i["reused"] for _, r, _ in points for i in r),
                seconds=sum(i["seconds"] for _, r, _ in points for i in r),
                distinct_selected=sum(
                    i["distinct_selected"] for _, r, _ in points for i in r
                ),
            )
            atomic_json(out / "summary.json", group_data)
            print(
                "FORMAL", group, {n: d["score"] for n, d in total.items()}, flush=True
            )
    finally:
        native.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    formal(args.output, args.names)
