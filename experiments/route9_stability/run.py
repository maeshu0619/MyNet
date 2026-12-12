"""独立した短期・長期学習、正式検証、推論の入口。"""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

import torch

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.fast_environment import FastEnvironment, digest
from experiments.route9.monitor import console_log
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.evaluate import GROUPS, evaluate, select_checkpoint
from experiments.route9_online.foundation import Foundation, Environment, Environments
from experiments.route9_online.monitor import Monitor as OnlineMonitor, stamp
from experiments.route9_online.run import (
    DEFAULT as ONLINE_DEFAULT,
    Budget,
    LimitReached,
    locate,
    lock,
    log_line,
    task,
    write_checkpoint,
)
from experiments.route9_precision.study import execute, snapshot
from utils.bdrate.io import sha256

from .learning import Learner, restore
from .proposal import View
from .scoring import SPECS, MARGIN

OLD = Path("/data/maejima/log/independent_experiments/route9_online_20261210_163910")
DEFAULT = dict(
    ONLINE_DEFAULT,
    scorer="rank_full",
    packing="legal",
    actor_update="stable",
    curriculum="paired",
    start_phase=1,
    trace_grad=0,
    risk=1,
    warm_archive=0,
    invalid_penalty=0.2,
    margin=MARGIN,
    train_frames=[],
)


class Monitor(OnlineMonitor):
    def plot(self, data, episodes, validations):
        # 曲線の外側に落ちた更新は、表示上も欠測として扱う。
        points = [
            {
                k: float("nan")
                if v is None and k in ("average_reward", "regret")
                else v
                for k, v in d.items()
            }
            for d in data
        ]
        super().plot(points, episodes, validations)

    def record(self, data, target, limit):
        row = data[-1]
        ep, n = self.position(row["update"])
        reward = row["average_reward"]
        rd = "n/a" if reward is None else f"{reward:+.5f}"
        print(
            f"Epi{ep}/Step{n}:{row['seconds']:.3f}s | {stamp()} | UPDATE {row['update']}/{target} "
            f"q={row['voxel']:g} RD={rd} Actual={row['average_rate']:+.4f}% "
            f"phase={row['settings']['phase']}->{row['next_phase']} "
            f"new={row['novel']} dual={row['positives']} Actual件数={row['spent']}/{limit}",
            flush=True,
        )
        self.write(
            data, render=n == self.steps or row["update"] in (1, target), strict=False
        )


class CachedEnvironment(Environment):
    def encode(self, points):
        if self.run_cache is not None:
            p = (
                self.run_cache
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

    def __init__(self, run, record, worker, budget):
        super().__init__(run, record, worker, budget)
        self.run_cache = OLD


class TrainingEnvironments(Environments):
    def get(self, record):
        key = record["entry"]["id"]
        env = self.items.pop(key, None)
        if env is None:
            env = CachedEnvironment(self.run, record, self.worker, self.budget)
        self.items[key] = env
        if len(self.items) > self.keep:
            self.items.popitem(last=False)[1].close()
        return env


def load_checkpoint(path, foundation):
    p = torch.load(path, map_location="cpu")
    if p.get("bundle") != foundation.bundle:
        raise ValueError("凍結依存の署名が不一致")
    learner = Learner(p["config"])
    learner.load(p)
    return learner


def scheduled_task(learner, roster):
    if (
        learner.cfg["curriculum"] == "paired"
        and learner.phase > 1
        and (len(learner.history) + 1) % 4 == 0
    ):
        by_hash = {r["entry"]["source_sha256"]: r for r in roster}
        ranked = [
            key
            for key in sorted(learner.archive)
            if key[0] in by_hash
            and key[1] in learner.cfg["train_widths"]
            and key[1] in by_hash[key[0]]["entry"]["voxels"]
        ]
        if ranked:
            i = learner.scheduler.get("archive_turn", 0)
            learner.scheduler["archive_turn"] = i + 1
            h, q = ranked[i % len(ranked)]
            return by_hash[h], q, True
    return (*task(learner, roster), False)


def train(a, f):
    run = a.run
    cp = run / "last.pth"
    overrides = {k: getattr(a, k) for k in DEFAULT if getattr(a, k) is not None}
    if a.resume:
        resume = locate(run, a.resume)
        if cp.exists() and sha256(cp) != sha256(resume):
            raise ValueError("過去stepからの分岐は新しい--runを指定してください")
        if a.warm_actor or a.init_scorer:
            raise ValueError("再開時は初期化元を指定しないでください")
        learner = load_checkpoint(resume, f)
        if any(learner.cfg[k] != v for k, v in overrides.items()):
            raise ValueError("再開時の学習設定はcheckpointから復元します")
    else:
        if cp.exists():
            raise ValueError("既存runです。--resumeを指定してください")
        cfg = dict(DEFAULT, **overrides)
        if (
            min(
                cfg["proposals"],
                cfg["state_repeat"],
                cfg["window"],
                cfg["replay_size"],
                cfg["inference_candidates"],
                cfg["actor_lr"],
                cfg["value_lr"],
                cfg["temperature"],
                cfg["clip"],
                cfg["invalid_penalty"],
                cfg["outside_penalty"],
            )
            <= 0
            or cfg["reference_every"] < 0
            or cfg["margin"] < MARGIN
            or not 0 <= cfg["broad_floor"] <= cfg["exploration"] <= 1
            or not set(cfg["train_widths"]) <= set(DEFAULT["train_widths"])
        ):
            raise ValueError("学習引数が契約範囲外")
        torch.manual_seed(cfg["seed"])
        learner = Learner(cfg)
        prior = torch.load(a.warm_actor, map_location="cpu") if a.warm_actor else None
        scorer = (
            torch.load(a.init_scorer, map_location="cpu") if a.init_scorer else None
        )
        if prior is not None and prior["bundle"] != f.bundle:
            raise ValueError("初期Actorの依存関係が一致しない")
        learner.initialize(prior, scorer)
        atomic_json(
            run / "initialization.json",
            {
                k: dict(path=str(p.resolve()), sha256=sha256(p))
                for k, p in (("actor", a.warm_actor), ("scorer", a.init_scorer))
                if p is not None
            },
        )
    if (
        a.updates <= len(learner.history)
        or min(a.save_every, a.actual_budget) < 1
        or a.validate_every < 0
    ):
        raise ValueError("更新数は完了済みstepより大きい値を指定してください")
    roster = f.groups["train"]
    if learner.cfg["train_frames"]:
        train_keys = set(learner.cfg["train_frames"])
        roster = [r for r in roster if r["entry"]["id"] in train_keys]
        if {r["entry"]["id"] for r in roster} != train_keys:
            raise ValueError("指定フレームは全て訓練分割に必要")
    monitor = Monitor(run, a.steps_per_episode)
    atomic_json(run / "config.json", learner.cfg)
    prog = run / "training.jsonl"
    tmp = prog.with_suffix(".tmp")
    tmp.write_text("".join(log_line(r) for r in learner.history))
    tmp.replace(prog)
    write_checkpoint(run, learner, f, keep=True)
    train_budget = Budget(run / "train_actual.json", a.actual_budget)
    val_budget = Budget(run / "validation_actual.json", a.validation_budget)
    print(f"{stamp()} | Route9 Stability {run}", flush=True)
    worker = worker_for(run / f"native_{time.time_ns()}")
    envs = TrainingEnvironments(run, worker, train_budget)
    try:
        while len(learner.history) < a.updates:
            t = time.perf_counter()
            r, w, revisit = scheduled_task(learner, roster)
            env = envs.get(r)
            calls, hits = env.actual_calls, env.reused_calls
            ep, n = monitor.position(len(learner.history) + 1)
            print(f"Epi{ep}/Step{n} 準備 | {r['entry']['id']} q={w:g}", flush=True)
            _, p, anchor = f.setup(env, w)
            if p is None:
                raise ValueError("編集対象となるRootがありません")
            state = snapshot(env)
            start = execute(env, state, anchor)
            restore(env, state)
            view = View(p, anchor)
            try:
                row = learner.step(view, start)
            finally:
                view.close()
            row.update(
                episode=ep,
                step_in_episode=n,
                recorded_at_jst=stamp(),
                seconds=time.perf_counter() - t,
                new_actual=env.actual_calls - calls,
                reused=env.reused_calls - hits,
                spent=train_budget.used,
                scheduled_archive=revisit,
            )
            step = row["update"]
            val = a.validate_every and step % a.validate_every == 0
            log = log_line(row)
            cp = write_checkpoint(
                run,
                learner,
                f,
                keep=bool(val or step == a.updates or step % a.save_every == 0),
            )
            with prog.open("a") as stream:
                stream.write(log)
            monitor.record(learner.history, a.updates, train_budget.limit)
            if val:
                evaluate(run, f, learner, cp, worker, val_budget)
                select_checkpoint(run, f)
                monitor.write(learner.history, render=True, strict=False)
    finally:
        envs.close()
        worker.close()


def infer(a, f):
    m = read_json(a.release or a.run / "selected.json") if not a.checkpoint else None
    path = a.checkpoint or Path(m["checkpoint"])
    if m is not None and (sha256(path) != m["sha256"] or m["bundle"] != f.bundle):
        raise ValueError("公開manifestと依存関係の不一致")
    model = load_checkpoint(path, f) if a.checkpoint or m["adopted"] else None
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
    try:
        env = FastEnvironment(a.output / "actual", r, worker, quality=False)
        env.global_root = (
            a.output / "actual_cache" / worker.contract / e["source_sha256"]
        )
        try:
            _, pool, action = f.setup(env, a.voxel_size)
            audit = {"network_only": True, "proposal": "protected"}
            if pool is not None and model is not None:
                view = View(pool, action)
                try:
                    action, audit = model.select(view)
                finally:
                    view.close()
            rd = execute(env, snapshot(env), action)
            atomic_json(
                a.output / "result.json",
                dict(
                    rd,
                    checkpoint_sha256=sha256(path),
                    action=action,
                    selection=audit,
                    actual_calls=env.actual_calls,
                ),
            )
            print("STREAM", rd["bits"], rd["actual"]["streams"], flush=True)
        finally:
            env.close()
    finally:
        worker.close()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "evaluate", "plot", "select", "infer"):
        s = sub.add_parser(name)
        s.add_argument("--run", type=Path, required=True)
        if name in ("evaluate", "plot", "infer"):
            s.add_argument("--checkpoint", type=Path)
        if name in ("train", "plot"):
            s.add_argument("--steps-per-episode", type=int)
        if name in ("train", "evaluate"):
            s.add_argument("--validation-budget", type=int, default=640)
        if name == "train":
            s.add_argument("--updates", type=int, required=True)
            s.add_argument("--resume", type=Path)
            s.add_argument("--warm-actor", type=Path)
            s.add_argument("--init-scorer", type=Path)
            s.add_argument("--actual-budget", type=int, default=2500)
            s.add_argument("--save-every", type=int, default=16)
            s.add_argument("--validate-every", type=int, default=128)
            enums = dict(
                scorer=SPECS,
                packing=("legacy", "legal"),
                actor_update=("legacy", "stable"),
                curriculum=("legacy", "paired"),
                mode=("joint", "structure", "generator", "fixed"),
                start_phase=(1, 2, 3),
                trace_grad=(0, 1),
                risk=(0, 1),
                warm_archive=(0, 1),
            )
            for k, v in DEFAULT.items():
                settings = dict(type=type(v))
                if isinstance(v, list):
                    settings = dict(
                        nargs="+", type=str if k == "train_frames" else float
                    )
                if k in enums:
                    settings["choices"] = enums[k]
                s.add_argument("--" + k.replace("_", "-"), **settings)
        if name == "evaluate":
            s.add_argument("--group", choices=(*GROUPS, "both"), default="both")
        if name == "infer":
            s.add_argument("--release", type=Path)
            s.add_argument("--input", type=Path, required=True)
            s.add_argument("--voxel-size", type=float, required=True)
            s.add_argument("--peak", type=float, default=1023.0)
            s.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    a = arguments()
    a.run = a.run.resolve()
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        try:
            if a.cmd == "plot":
                Monitor(a.run, a.steps_per_episode).write(
                    torch.load(locate(a.run, a.checkpoint), map_location="cpu")[
                        "history"
                    ],
                    render=True,
                )
                return
            foundation = Foundation(a.run)
            if a.cmd == "train":
                with console_log(a.run):
                    train(a, foundation)
            elif a.cmd == "evaluate":
                cp = locate(a.run, a.checkpoint)
                learner = load_checkpoint(cp, foundation)
                if cp.name == "last.pth":
                    cp = write_checkpoint(a.run, learner, foundation, keep=True)
                worker = worker_for(a.run / f"native_{time.time_ns()}")
                try:
                    evaluate(
                        a.run,
                        foundation,
                        learner,
                        cp,
                        worker,
                        Budget(a.run / "validation_actual.json", a.validation_budget),
                        GROUPS if a.group == "both" else (a.group,),
                    )
                finally:
                    worker.close()
                result = select_checkpoint(a.run, foundation)
                print(json.dumps(result), flush=True)
                Monitor(a.run).write(learner.history, render=True, strict=False)
            elif a.cmd == "infer":
                infer(a, foundation)
            else:
                print(json.dumps(select_checkpoint(a.run, foundation), indent=2))
        except LimitReached as err:
            print(f"{err}。完了checkpointから再開できます。", flush=True)
        except Exception:
            with (a.run / "errors.log").open("a") as log:
                traceback.print_exc(file=log)
            raise


if __name__ == "__main__":
    main()
