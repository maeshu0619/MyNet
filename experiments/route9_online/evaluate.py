"""同一36点の厳格Akima/PCHIP、公開判定とGT品質を使わない推論。"""

import time
from pathlib import Path

from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.run import atomic_json
from experiments.route9_precision.evaluate import normalize, same_actual, show_action
from experiments.route9_precision.study import execute, snapshot
from experiments.route9_joint.common import read_json
from utils.bdrate.io import sha256

from .foundation import COMPARISON, PRIOR, Environments
from .proposal import View, selected_key

GROUPS = ("fixed", "development")


def baseline_rows(record):
    root = (
        Path(record["folder"])
        / "frames"
        / record["entry"]["id"]
        / "baseline_curve.json"
    )
    if root.exists():
        return read_json(root)
    reuse = record.get("reuse")
    if reuse:
        return read_json(reuse)["baseline"]
    raise FileNotFoundError(f"基準の実測RD点が存在しない: {root}")


def evaluate(run, foundation, learner, checkpoint, worker, budget, groups=GROUPS):
    h = sha256(checkpoint)
    folder = run / "validation" / h[:16]
    folder.mkdir(parents=True, exist_ok=True)
    environments = Environments(run, worker, budget, keep=1)
    try:
        for group in groups:
            out = folder / group
            out.mkdir(exist_ok=True)
            cases = []
            old_eval = PRIOR / "evaluation" / f"{group}_{COMPARISON}"
            for r in foundation.groups[group]:
                key = r["entry"]["id"]
                base = baseline_rows(r)
                frame = out / key
                frame.mkdir(exist_ok=True)
                points = []
                print("VALID_FRAME", group, key, "9 widths", flush=True)
                for q in r["entry"]["voxels"]:
                    path = frame / f"q_{q}.json"
                    if path.exists():
                        points.append(read_json(path))
                        continue
                    prior = read_json(old_eval / key / f"q_{q}.json")
                    protected = prior["rd"]["top_existing"]
                    root = prior["rd"]["Root"]
                    final, action = protected, None
                    exp = dict(evaluated_by_network=1, network_only=True)
                    calls, hits = 0, 0
                    t = time.perf_counter()
                    if learner.history and q >= 1.25:
                        env = environments.get(r)
                        before, reused = env.actual_calls, env.reused_calls
                        actual_root, pool, anchor = foundation.setup(env, q)
                        if not same_actual(actual_root, root):
                            raise ValueError("固定Rootの再現に失敗")
                        if pool is not None:
                            view = View(pool, anchor)
                            try:
                                candidate, exp = learner.select(view)
                                action = show_action(candidate, anchor)
                                if selected_key(candidate) != selected_key(anchor):
                                    final = execute(env, snapshot(env), candidate)
                            finally:
                                view.close()
                        calls, hits = (
                            env.actual_calls - before,
                            env.reused_calls - reused,
                        )
                    result = dict(
                        q=q,
                        root=root,
                        protected=protected,
                        final=final,
                        new_actual=calls,
                        reused=hits,
                        seconds=time.perf_counter() - t,
                        action=action,
                        **exp,
                    )
                    atomic_json(path, result)
                    points.append(result)
                if len(points) != 9:
                    raise ValueError("正式評価では全9点が必要")
                cases.append(
                    dict(
                        frame=key,
                        points=[p["q"] for p in points],
                        BD=dict(
                            Network=curves(base, [p["final"] for p in points]),
                            Root_only=curves(base, [p["root"] for p in points]),
                        ),
                        changed=sum(
                            p["final"]["grid"] != p["protected"]["grid"] for p in points
                        ),
                        new_actual=sum(p["new_actual"] for p in points),
                        reused=sum(p["reused"] for p in points),
                    )
                )
            stats = aggregate(cases)
            info = dict(
                group=group,
                checkpoint=str(checkpoint),
                sha256=h,
                update=len(learner.history),
                score=vector(stats),
                pchip=normalize({"curves": stats}),
                root=vector(stats, "Root_only"),
                curves=stats,
                frames=cases,
                test_used=False,
                changed=sum(c["changed"] for c in cases),
                new_actual=sum(c["new_actual"] for c in cases),
            )
            atomic_json(out / "summary.json", info)
            print(
                "VALID",
                group,
                info["update"],
                info["score"],
                "actual=",
                info["new_actual"],
                flush=True,
            )
    finally:
        environments.close()
    return folder


def no_worse(score, baseline):
    return bool(
        score
        and all(score[m] is not None and score[m] <= baseline[m] for m in ("d1", "d2"))
    )


def select_checkpoint(run, foundation):
    reference = foundation.reference
    candidates = []
    for folder in sorted((run / "validation").glob("*")):
        paths = [folder / group / "summary.json" for group in GROUPS]
        if not all(p.exists() for p in paths):
            continue
        records = [read_json(p) for p in paths]
        if len({r["sha256"] for r in records}) != 1:
            raise ValueError("固定・開発の評価checkpointが不一致")
        scores = {r["group"]: r["score"] for r in records}
        if not all(no_worse(scores[group], reference[group]) for group in GROUPS):
            continue
        gains = [
            reference[group][m] - scores[group][m]
            for group in GROUPS
            for m in ("d1", "d2")
        ]
        # 同値では保護済みNetworkを優先する。
        if max(gains) <= 1e-8:
            continue
        candidates.append(((min(gains), sum(gains)), records))
    if candidates:
        records = max(candidates, key=lambda p: p[0])[1]
        record = records[0]
        original = Path(record["checkpoint"])
        if sha256(original) != record["sha256"]:
            raise ValueError("評価済みcheckpointのhashが変化")
        selected = dict(
            adopted=True,
            checkpoint=str(original),
            sha256=record["sha256"],
            update=record["update"],
            fixed=records[0]["score"],
            development=records[1]["score"],
            bundle=foundation.bundle,
        )
    else:
        selected = dict(
            adopted=False,
            checkpoint=str(run / "protected" / "top.pth"),
            sha256=reference["checkpoint_sha256"],
            update=0,
            fixed=reference["fixed"],
            development=reference["development"],
            bundle=foundation.bundle,
        )
    atomic_json(run / "selected.json", selected)
    return selected
