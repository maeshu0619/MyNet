"""保護済み基準と独立した正式比較。候補確定後に一つだけActualを実行する。"""
import argparse
import os
from pathlib import Path
import shutil
import time

import torch

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import worker_for, read_json
from experiments.route9_online.evaluate import GROUPS, baseline_rows, no_worse
from experiments.route9_online.foundation import (
    COMPARISON,
    PRIOR,
    Foundation,
    Environments,
)
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.evaluate import same_actual, normalize
from experiments.route9_precision.study import execute, snapshot
from utils.bdrate.io import sha256

from .candidates import ViewFeatures, SUPPORTED, PROTOCOL, selected_key
from .collect import actor_from
from .train import Head, MARGIN


class Selector:
    def __init__(self, checkpoint, foundation):
        model = torch.load(checkpoint, map_location="cpu")
        self.actor_meta = model["actor"]
        p = Path(self.actor_meta["checkpoint"])
        if (
            sha256(p) != self.actor_meta["sha256"]
            or self.actor_meta["bundle"] != foundation.bundle
            or self.actor_meta["proposal"] != PROTOCOL
        ):
            raise ValueError("候補生成Actorの署名不一致")
        self.actor = actor_from(p, foundation)
        self.model = Head(model["spec"])
        self.model.load_state_dict(model["model"])
        self.model.eval().requires_grad_(False)
        self.offset = model["offsets"]

    @torch.no_grad()
    def choose(self, pool, anchor):
        v = ViewFeatures(pool, anchor)
        try:
            rows = v.shortlist(self.actor)
            if not rows:
                return anchor, dict(choices=0, margin=MARGIN)
            p, _ = self.model(v.vectors(rows))
            gains = -(p + p.new_tensor(self.offset)).amax(1)
            if not torch.isfinite(gains).all():
                return (
                    anchor,
                    dict(
                        choices=len(rows), margin=MARGIN, reason="nonfinite_prediction"
                    ),
                )
            j = int(gains.argmax())
            chosen = j if float(gains[j]) > MARGIN else None
            return (
                rows[j] if chosen is not None else anchor,
                dict(
                    choices=len(rows),
                    margin=MARGIN,
                    index=chosen,
                    offsets=self.offset,
                    best_prediction=float(gains[j]),
                    predicted_axes=p.tolist(),
                    kinds=[r.get("proposal") for r in rows],
                ),
            )
        finally:
            v.close()


def evaluate(run, checkpoint, foundation, selector, worker, budget):
    h = sha256(checkpoint)
    directory = run / "validation" / h[:16]
    environments = Environments(run, worker, budget, keep=1)
    try:
        for group in GROUPS:
            groups = []
            out = directory / group
            for r in foundation.groups[group]:
                key = r["entry"]["id"]
                print("VALID_FRAME", group, key, flush=True)
                dest = out / key
                dest.mkdir(parents=True, exist_ok=True)
                base = baseline_rows(r)
                points = []
                for q in r["entry"]["voxels"]:
                    path = dest / f"q_{q}.json"
                    if path.exists():
                        points.append(read_json(path))
                        continue
                    prior = read_json(
                        PRIOR
                        / "evaluation"
                        / f"{group}_{COMPARISON}"
                        / key
                        / f"q_{q}.json"
                    )
                    anchor, root = prior["rd"]["top_existing"], prior["rd"]["Root"]
                    final = anchor
                    info = dict(
                        choices=0, margin=MARGIN, reason="outside_training_widths"
                    )
                    calls, reused = 0, 0
                    if q in SUPPORTED:
                        env = environments.get(r)
                        a, b = env.actual_calls, env.reused_calls
                        actual_root, pool, plan = foundation.setup(env, q)
                        if not same_actual(root, actual_root):
                            raise RuntimeError("Rootが保護済み評価と不一致")
                        if pool is not None:
                            chosen, info = selector.choose(pool, plan)
                            if selected_key(chosen) != selected_key(plan):
                                final = execute(env, snapshot(env), chosen)
                        calls, reused = env.actual_calls - a, env.reused_calls - b
                    result = dict(
                        q=q,
                        anchor=anchor,
                        root=root,
                        final=final,
                        selection=info,
                        actual=calls,
                        reuse=reused,
                    )
                    atomic_json(path, result)
                    points.append(result)
                if len(points) != 9:
                    raise ValueError("9点の評価が必要")
                groups.append(
                    dict(
                        frame=key,
                        BD=dict(
                            Network=curves(base, [p["final"] for p in points]),
                            Root_only=curves(base, [p["root"] for p in points]),
                        ),
                        changed=sum(
                            p["final"]["grid"] != p["anchor"]["grid"] for p in points
                        ),
                        actual=sum(p["actual"] for p in points),
                        reuse=sum(p["reuse"] for p in points),
                    )
                )
            curveset = aggregate(groups)
            report = dict(
                group=group,
                score=vector(curveset),
                root=vector(curveset, "Root_only"),
                pchip=normalize({"curves": curveset}),
                curves=curveset,
                frames=groups,
                checkpoint_sha256=h,
                test_used=False,
                changed=sum(p["changed"] for p in groups),
                actual=sum(p["actual"] for p in groups),
            )
            atomic_json(out / "summary.json", report)
            print(
                "VALID",
                group,
                report["score"],
                "changed",
                report["changed"],
                "actual",
                report["actual"],
                flush=True,
            )
    finally:
        environments.close()
    return directory


def publish(run, folder, cp, foundation, audit):
    checkpoint_sha = sha256(cp)
    results = {g: read_json(folder / g / "summary.json") for g in GROUPS}
    if any(value["checkpoint_sha256"] != checkpoint_sha for value in results.values()):
        raise ValueError("正式評価とcheckpointの署名が不一致")
    score = {g: value["score"] for g, value in results.items()}
    status = run / "selected.json"
    previous = read_json(status) if status.is_file() else None
    released = bool(previous and previous["adopted"])
    ref = previous if released else foundation.reference
    if released and sha256(Path(previous["checkpoint"])) != previous["sha256"]:
        raise ValueError("公開済みcheckpointの署名不一致")
    valid = all(no_worse(score[g], ref[g]) for g in GROUPS)
    improved = valid and any(
        score[g][d] < ref[g][d] - 1e-8 for g in GROUPS for d in ("d1", "d2")
    )
    screening = read_json(audit)
    candidate = torch.load(cp, map_location="cpu")
    certificate = (
        screening["chosen"] == candidate["spec"]
        and screening["bank"] == candidate["bank"]
        and screening["actor"] == candidate["actor"]
        and screening["updates"] == len(candidate["history"])
        and screening.get("calibration_method", "split")
        == candidate.get("calibration_method", "split")
    )
    accept = bool(improved and certificate)
    if accept:
        src = cp
    elif released:
        src = Path(previous["checkpoint"])
    else:
        src = run / "protected/top.pth"
    atomic_json(
        status,
        dict(
            adopted=accept or released,
            trial_adopted=accept,
            checkpoint=str(src),
            sha256=sha256(src),
            trial=str(cp),
            trial_sha256=checkpoint_sha,
            trial_score=score,
            audit_matches_checkpoint=certificate,
            passes_audit=screening["passes_audit"],
            fixed=score["fixed"] if accept else ref["fixed"],
            development=score["development"] if accept else ref["development"],
        ),
    )


def freeze_trial(run, checkpoint):
    key = sha256(checkpoint)
    path = run / "trials" / (key + ".pth")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".tmp")
        shutil.copyfile(checkpoint, temp)
        if sha256(temp) != key:
            raise ValueError("比較開始中にcheckpointが更新されました")
        temp.chmod(0o444)
        temp.replace(path)
    if sha256(path) != key:
        raise ValueError("比較用checkpointの署名不一致")
    return path


def infer(run, cp, input_path, width, output, foundation, trial):
    ref = read_json(run / "selected.json") if cp is None else None
    path = cp or Path(ref["checkpoint"])
    if ref and sha256(path) != ref["sha256"]:
        raise ValueError("公開checkpointの署名不一致")
    selector = (
        Selector(path, foundation)
        if trial or (ref is not None and ref["adopted"])
        else None
    )
    output.mkdir(parents=True, exist_ok=False)
    record = entry(input_path, "custom", input_path.parent.name, "inference", 1023.0)
    record["voxels"] = [width]
    dict_record = dict(entry=record, folder=str(output / "observations"), reuse=None)
    frame = Frame(dict_record["folder"], record, evaluate_quality=False)
    try:
        frame.inputs(width)
    finally:
        frame.close()
    worker = worker_for(output / "native")
    try:
        env = FastEnvironment(output / "actual", dict_record, worker, quality=False)
        env.global_root = (
            output / "actual_cache" / worker.contract / record["source_sha256"]
        )
        try:
            _, pool, action = foundation.setup(env, width)
            audit = dict(choices=0)
            if selector and pool is not None and width in SUPPORTED:
                action, audit = selector.choose(pool, action)
            rd = execute(env, snapshot(env), action)
            atomic_json(
                output / "result.json",
                dict(rd, selection=audit, checkpoint_sha256=sha256(path)),
            )
            print("STREAM", rd["bits"], flush=True)
        finally:
            env.close()
    finally:
        worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("validate")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--audit", type=Path, required=True)
    s.add_argument("--budget", type=int, default=100)
    s = commands.add_parser("infer")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--checkpoint", type=Path)
    s.add_argument("--input", type=Path, required=True)
    s.add_argument("--voxel-size", type=float, required=True)
    s.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(args.run):
        f = Foundation(args.run)
        if args.command == "validate":
            checkpoint = freeze_trial(args.run, args.checkpoint.resolve())
            model = Selector(checkpoint, f)
            w = worker_for(args.run / f"native_{time.time_ns()}")
            try:
                result = evaluate(
                    args.run,
                    checkpoint,
                    f,
                    model,
                    w,
                    Budget(args.run / "validation_actual.json", args.budget),
                )
                publish(args.run, result, checkpoint, f, args.audit)
            finally:
                w.close()
        else:
            infer(
                args.run,
                args.checkpoint,
                args.input,
                args.voxel_size,
                args.output,
                f,
                args.checkpoint is not None,
            )
