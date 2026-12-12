"""独立出力でオンラインActual訓練、正式評価、再開、推論を実行する。"""

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.monitor import console_log
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_precision.learner import save
from experiments.route9_precision.study import execute, snapshot
from utils.bdrate.io import sha256

from .evaluate import GROUPS, evaluate, select_checkpoint
from .foundation import Environments, Foundation
from .learning import Learner, MODES
from .monitor import Monitor, stamp
from .proposal import View

DEFAULT = dict(
    seed=309,
    mode="joint",
    actor_lr=0.0005,
    value_lr=0.001,
    exploration=0.30,
    broad_floor=0.06,
    temperature=2.0,
    proposals=2,
    reference_every=4,
    state_repeat=3,
    window=16,
    regret_target=0.05,
    margin=0.04,
    clip=2.0,
    replay_size=256,
    inference_candidates=5,
    outside_penalty=1.0,
    train_widths=[1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0],
)


class LimitReached(RuntimeError):
    pass


class Budget:
    def __init__(self, path, limit):
        self.path = path
        self.limit = limit
        self.used = read_json(path)["used"] if path.exists() else 0
        if limit < self.used:
            raise ValueError(f"Actual上限が消費済み件数未満: {path}")

    def charge(self):
        if self.used >= self.limit:
            raise LimitReached(f"Actual上限に到達: {self.path}, {self.used}/{self.limit}")
        self.used += 1
        atomic_json(self.path, {"used": self.used})


@contextmanager
def lock(run):
    with (run / ".lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def locate(run, path):
    path = path or (run / "last.pth")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def load_learner(path, foundation):
    p = torch.load(path, map_location="cpu")
    if p.get("bundle") != foundation.bundle:
        raise ValueError("checkpointと凍結依存重みが一致しない")
    learner = Learner(p["config"])
    learner.load(p)
    return learner


def write_checkpoint(run, learner, foundation, keep=False):
    payload = dict(learner.payload(), bundle=foundation.bundle)
    path = run / "last.pth"
    save(path, payload)
    if keep:
        fixed = run / "steps" / f"{len(learner.history):06d}.pth"
        fixed.parent.mkdir(exist_ok=True)
        if not fixed.exists():
            save(fixed, payload)
        return fixed
    return path


def log_line(record):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"ログに変換できない値: {type(value)}")

    return json.dumps(record, allow_nan=False, default=scalar) + "\n"


def task(learner, records):
    order = learner.scheduler
    widths = learner.cfg["train_widths"]
    if not order["left"]:
        if not order["queue"]:
            all_states = [
                (i, q)
                for i, r in enumerate(records)
                for q in widths
                if q in r["entry"]["voxels"]
            ]
            if not all_states:
                raise ValueError("訓練に使用できるVoxel Sizeがありません")
            order["queue"] = [all_states[i] for i in torch.randperm(len(all_states))]
        order["current"] = order["queue"].pop()
        order["left"] = learner.cfg["state_repeat"]
    order["left"] -= 1
    i, q = order["current"]
    return records[i], q


def train(a, foundation):
    run = a.run
    monitor = Monitor(run, a.steps_per_episode)
    existing = run / "last.pth"
    overrides = {
        field: getattr(a, field) for field in DEFAULT if getattr(a, field) is not None
    }
    if a.resume:
        path = locate(run, a.resume)
        if existing.exists() and sha256(path) != sha256(existing):
            raise ValueError("過去stepから分岐する場合は新しい--runを指定してください")
        learner = load_learner(path, foundation)
        if any(learner.cfg[k] != value for k, value in overrides.items()):
            raise ValueError("再開時の学習設定はcheckpointから復元します")
    else:
        if existing.exists():
            raise ValueError("既存runです。--resumeまたは新しい--runを指定してください")
        cfg = dict(DEFAULT, **overrides)
        if (
            min(
                cfg["actor_lr"],
                cfg["value_lr"],
                cfg["clip"],
                cfg["temperature"],
                cfg["outside_penalty"],
            )
            <= 0
            or min(
                cfg["proposals"],
                cfg["state_repeat"],
                cfg["window"],
                cfg["replay_size"],
                cfg["inference_candidates"],
            )
            <= 0
            or not 0 <= cfg["broad_floor"] <= cfg["exploration"] <= 1
            or cfg["reference_every"] < 0
            or any(
                v < 1.25 or v not in DEFAULT["train_widths"]
                for v in cfg["train_widths"]
            )
        ):
            raise ValueError("学習引数が範囲外")
        torch.manual_seed(cfg["seed"])
        learner = Learner(cfg)
    if a.updates <= len(learner.history):
        raise ValueError("--updatesは再開stepより大きい総更新数を指定してください")
    atomic_json(run / "config.json", learner.cfg)
    progress = run / "training.jsonl"
    recovery = run / "training.jsonl.tmp"
    with recovery.open("w") as file:
        file.writelines(log_line(r) for r in learner.history)
    recovery.replace(progress)
    monitor.write(learner.history, render=bool(learner.history), strict=False)
    print(f"{stamp()} | Route9 Online ログ・図の保存先 {run}", flush=True)
    checkpoint = write_checkpoint(run, learner, foundation, keep=True)
    budget = Budget(run / "train_actual.json", a.actual_budget)
    validation_budget = Budget(run / "validation_actual.json", a.validation_budget)
    worker = worker_for(run / f"native_{time.time_ns()}")
    environments = Environments(run, worker, budget)
    try:
        while len(learner.history) < a.updates:
            t = time.perf_counter()
            r, q = task(learner, foundation.groups["train"])
            env = environments.get(r)
            calls, hits = env.actual_calls, env.reused_calls
            ep, n = monitor.position(len(learner.history) + 1)
            print(
                f"Epi{ep}/Step{n} 準備 | {stamp()} | {r['entry']['id']} q={q:g}",
                flush=True,
            )
            _, pool, anchor = foundation.setup(env, q)
            if pool is None:
                raise RuntimeError("選択条件で整数後続編集を開始できません")
            view = View(pool, anchor)
            try:
                state = snapshot(env)
                ref = execute(env, state, anchor)
                for key, val in state.items():
                    setattr(env, key, val)
                record = learner.step(view, ref)
            finally:
                view.close()
            record.update(
                seconds=time.perf_counter() - t,
                new_actual=env.actual_calls - calls,
                reused=env.reused_calls - hits,
                spent=budget.used,
                episode=ep,
                step_in_episode=n,
                recorded_at_jst=stamp(),
            )
            step = len(learner.history)
            log = log_line(record)
            checkpoint = write_checkpoint(
                run,
                learner,
                foundation,
                keep=step % a.save_every == 0
                or step == a.updates
                or (a.validate_every and step % a.validate_every == 0),
            )
            with progress.open("a") as f:
                f.write(log)
            monitor.record(learner.history, a.updates, budget.limit)
            if a.validate_every and step % a.validate_every == 0:
                evaluate(
                    run, foundation, learner, checkpoint, worker, validation_budget
                )
                select_checkpoint(run, foundation)
                monitor.write(learner.history, render=True, strict=False)
    finally:
        environments.close()
        worker.close()


def inference(a, foundation):
    manifest_path = a.release or (a.run / "selected.json")
    m = read_json(manifest_path)
    checkpoint = Path(m["checkpoint"])
    if sha256(checkpoint) != m["sha256"] or m["bundle"] != foundation.bundle:
        raise ValueError("公開manifestのhash不一致")
    learner = load_learner(checkpoint, foundation) if m["adopted"] else None
    a.output.mkdir(parents=True, exist_ok=False)
    e = entry(a.input, "custom", a.input.parent.name, "inference", a.peak)
    e["voxels"] = [a.voxel_size]
    r = dict(entry=e, folder=str(a.output / "observations"), reuse=None)
    frame = Frame(r["folder"], e, evaluate_quality=False)
    try:
        frame.inputs(a.voxel_size)
    finally:
        frame.close()
    worker = worker_for(a.output / "native")
    env = None
    try:
        env = FastEnvironment(a.output / "actual", r, worker, quality=False)
        env.global_root = (
            a.output / "actual_cache" / worker.contract / e["source_sha256"]
        )
        _, pool, action = foundation.setup(env, a.voxel_size)
        audit = dict(evaluated_by_network=1, network_only=True)
        if pool is not None and learner is not None:
            view = View(pool, action)
            try:
                action, audit = learner.select(view)
            finally:
                view.close()
        final = execute(env, snapshot(env), action)
        atomic_json(
            a.output / "result.json",
            dict(
                checkpoint_sha256=m["sha256"],
                action=action,
                selection=audit,
                actual_calls=env.actual_calls,
                **final,
            ),
        )
        print("STREAM", final["bits"], final["actual"]["streams"], flush=True)
    finally:
        if env is not None:
            env.close()
        worker.close()


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("protect", "train", "evaluate", "plot", "select", "infer"):
        s = sub.add_parser(cmd)
        s.add_argument("--run", type=Path, required=True)
        if cmd == "train":
            s.add_argument("--updates", type=int, required=True)
            s.add_argument("--resume", type=Path)
            s.add_argument("--save-every", type=int, default=16)
            s.add_argument("--steps-per-episode", type=int)
            s.add_argument("--validate-every", type=int, default=128)
            s.add_argument("--actual-budget", type=int, default=1800)
            s.add_argument("--validation-budget", type=int, default=600)
            for key, value in DEFAULT.items():
                params = (
                    {"nargs": "+", "type": float}
                    if isinstance(value, list)
                    else {"type": type(value)}
                )
                if key == "mode":
                    params["choices"] = tuple(MODES)
                s.add_argument("--" + key.replace("_", "-"), **params)
        if cmd in ("plot", "evaluate"):
            s.add_argument("--checkpoint", type=Path)
        if cmd == "plot":
            s.add_argument("--steps-per-episode", type=int)
        if cmd == "evaluate":
            s.add_argument("--group", choices=(*GROUPS, "both"), default="both")
            s.add_argument("--validation-budget", type=int, default=600)
        if cmd == "infer":
            s.add_argument("--release", type=Path)
            s.add_argument("--input", type=Path, required=True)
            s.add_argument("--output", type=Path, required=True)
            s.add_argument("--voxel-size", type=float, required=True)
            s.add_argument("--peak", type=float, default=1023.0)
    return p.parse_args()


def main():
    a = cli()
    a.run = a.run.resolve()
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "8192")
    with lock(a.run), (console_log(a.run) if a.cmd == "train" else nullcontext()):
        try:
            if a.cmd == "plot":
                cp = locate(a.run, a.checkpoint)
                Monitor(a.run, a.steps_per_episode).write(
                    torch.load(cp, map_location="cpu")["history"], render=True
                )
                return
            f = Foundation(a.run)
            if a.cmd == "train":
                if (
                    min(a.save_every, a.actual_budget) < 1
                    or min(a.validate_every, a.validation_budget) < 0
                ):
                    raise ValueError("保存・評価間隔またはActual上限が範囲外")
                train(a, f)
            elif a.cmd == "evaluate":
                cp = locate(a.run, a.checkpoint)
                learner = load_learner(cp, f)
                # last.pthは更新で変わるため、採用可能な評価の参照先を固定する。
                if cp.name == "last.pth":
                    cp = write_checkpoint(a.run, learner, f, keep=True)
                budget = Budget(a.run / "validation_actual.json", a.validation_budget)
                worker = (
                    worker_for(a.run / f"native_{time.time_ns()}")
                    if learner.history
                    else None
                )
                try:
                    evaluate(
                        a.run,
                        f,
                        learner,
                        cp,
                        worker,
                        budget,
                        GROUPS if a.group == "both" else (a.group,),
                    )
                    Monitor(a.run).write(learner.history, render=True, strict=False)
                finally:
                    if worker is not None:
                        worker.close()
            elif a.cmd == "select":
                print(json.dumps(select_checkpoint(a.run, f), indent=2), flush=True)
            elif a.cmd == "infer":
                inference(a, f)
        except LimitReached as exc:
            print(f"{exc}。前回の完了stepから再開できます。", flush=True)
        except Exception:
            with (a.run / "errors.log").open("a") as log:
                traceback.print_exc(file=log)
            raise


if __name__ == "__main__":
    main()
