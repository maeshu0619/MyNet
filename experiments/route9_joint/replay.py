"""過去の訓練Actualを教師あり回帰に再利用する。方策のon-policy履歴には加えない。"""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.route9.fast_environment import FastEnvironment, digest
from experiments.route9.geometry import SparseState
from experiments.route9.run import atomic_json
from experiments.route9_refine.coverage import LocalCoverage
from utils.bdrate.io import read_vertices
from .common import PREVIOUS, SOURCE, read_json, worker_for
from .run import Study, log_rate
from .value import features


def archived_edits():
    for path in sorted((PREVIOUS / "stratified/steps").glob("*/measurement.json")):
        for trial in read_json(path)["rollouts"]:
            action = trial["actions"][1]["action"]
            if (
                action.get("layout") == "dispersed"
                and not trial["actions"][1]["invalid"]
            ):
                yield trial["source"], trial["voxel"], trial[
                    "root_result"
                ], action, trial["final"]
    for folder in ("dispersed_diagnostic", "dispersed_larger_diagnostic"):
        path = PREVIOUS / folder / "summary.json"
        for trial in read_json(path)["results"]:
            if trial["action"].get("layout") == "dispersed":
                yield trial["frame"], trial["voxel"], trial["root"], trial[
                    "action"
                ], trial["edited"]


def replay(study):
    contract = read_json(SOURCE / "native_contract.json")["contract"]
    worker = SimpleNamespace(contract=contract)
    train = {
        r["entry"][k]: r for r in study.protocol["train"] for k in ("source", "id")
    }
    envs, seen, rows = {}, set(), []
    try:
        for key, q, root, action, final in archived_edits():
            if (
                root["native_contract"] != contract
                or final["native_contract"] != contract
            ):
                raise ValueError("教師のNative契約が不一致")
            record = train[key]
            frame = record["entry"]["id"]
            signature = frame, q, root["grid"], final["grid"]
            if signature in seen:
                continue
            seen.add(signature)
            if frame not in envs:
                env = FastEnvironment(
                    study.output / "reference" / frame, record, worker
                )
                env.encode = lambda x, env=env: read_json(
                    env.global_root
                    / str(env.v)
                    / digest(x)
                    / env.metric_key
                    / "row.json"
                )
                envs[frame] = env
            env = envs[frame]
            env.prepare(q)
            env.points = read_vertices(root["grid"])[0].astype(np.int64)
            env.current = root
            env.refresh()
            a, b = log_rate(env.frame.base, root), log_rate(env.frame.base, final)
            if a is None or b is None:
                continue
            state = SparseState(env, study.config["structural_budget"])
            x = features(env, state, LocalCoverage(env.grid), action)
            rows.append(
                dict(
                    frame=frame,
                    voxel=q,
                    action=action,
                    label=(b - a).tolist(),
                    bits_delta=final["bits"] - root["bits"],
                    features=x,
                    actual=final["grid"],
                    root=root["grid"],
                )
            )
            print("archived", frame, q, action["scope"], (b - a).tolist(), flush=True)
    finally:
        for env in envs.values():
            env.close()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--min-edit-voxel", type=float, default=0.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = Study(args.output, False, 938, root_anchor=True)
    path = args.output / "observations.json"
    if study.step < 8:
        rows = read_json(path) if path.exists() else replay(study)
        if not rows:
            raise ValueError("訓練用のActual観測がありません")
        if not path.exists():
            atomic_json(path, rows)
        study.bank = [(x["features"], x["label"]) for x in rows]
        x = torch.tensor(np.array([r["features"] for r in rows]), dtype=torch.float32)
        trace_path = args.output / "optimization.json"
        trace = read_json(trace_path)[: study.step] if trace_path.exists() else []
        while study.step < 8:
            loss, norm = study.optimize()
            study.step += 1
            with torch.no_grad():
                score = -study.policy(x).amax(1)
            trace.append(
                dict(
                    update=study.step,
                    loss=loss,
                    gradient_l2=norm,
                    positive=int((score > 0).sum()),
                    score_mean=float(score.mean()),
                )
            )
            atomic_json(trace_path, trace)
            study.save()
    if args.validate:
        worker = worker_for(args.output / f"native_{time.time_ns()}")
        try:
            study.validate(worker, args.min_edit_voxel)
        finally:
            worker.close()


if __name__ == "__main__":
    main()
