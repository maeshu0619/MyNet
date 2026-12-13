"""学習・保存再開・正式評価・推論を独立したrunで実行する。"""

import argparse
from contextlib import suppress
import os
from pathlib import Path
import random
import signal
import time
import traceback

import numpy as np
import torch

from experiments.route9.fast_environment import digest
from experiments.route9.monitor import console_log, preserve_rng
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import (
    Budget,
    LimitReached,
    locate,
    lock,
    write_checkpoint,
)
from experiments.route9_precision.study import execute, snapshot
from experiments.route9_selector.candidates import SUPPORTED, ViewFeatures
from experiments.route9_selector.train import bank_signature, data
from experiments.route9_stability.run import (
    DEFAULT as OLD_DEFAULT,
    CachedEnvironment,
    TrainingEnvironments,
    scheduled_task,
)

from .learning import Learner, restore
from .log_paths import LOG_ROOT, new_run, publish_logs
from .monitor import Monitor
from .release import (
    BASE,
    SHA,
    choose_best,
    evaluation_waiting,
    inference,
    pin_checkpoint,
    protect,
    validate,
    validation_lock,
)


DEFAULT = dict(
    OLD_DEFAULT,
    actor_lr=0.00015,
    value_lr=0.00010,
    state_repeat=2,
    trace_grad=1,
    train_widths=list(SUPPORTED),
    replay_batch=8,
    diagnostic_every=8,
)


class Environment(CachedEnvironment):
    prepared = None

    def training_view(self, foundation, q):
        if self.prepared is not None and self.prepared[0] == q:
            _, view, baseline, state = self.prepared
            restore(self, state)
            return view, baseline, True
        if self.prepared is not None:
            self.prepared[1].close()
            self.prepared = None
        _, pool, anchor = foundation.setup(self, q)
        if pool is None:
            raise RuntimeError("初期Rootから合法な候補環境を生成できません")
        state = snapshot(self)
        baseline = execute(self, state, anchor)
        restore(self, state)
        view = ViewFeatures(pool, anchor)
        self.prepared = q, view, baseline, state
        return view, baseline, False

    def close(self):
        if self.prepared is not None:
            self.prepared[1].close()
            self.prepared = None
        super().close()

    def encode(self, points):
        relative = (
            Path(self.worker.contract)
            / self.entry["source_sha256"]
            / str(self.v)
            / digest(points)
            / self.metric_key
            / "row.json"
        )
        for root in self.caches:
            p = root / "actual_cache" / relative
            if p.exists():
                self.reused_calls += 1
                return read_json(p)
        return super().encode(points)


class Environments(TrainingEnvironments):
    def __init__(self, run, worker, budget, caches):
        super().__init__(run, worker, budget, keep=2)
        self.caches = caches

    def get(self, record):
        name = record["entry"]["id"]
        env = self.items.pop(name, None)
        if env is None:
            env = Environment(self.run, record, self.worker, self.budget)
            env.caches = self.caches
        self.items[name] = env
        if len(self.items) > self.keep:
            self.items.popitem(last=False)[1].close()
        return env


def seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value % (2 ** 32))
    torch.manual_seed(seed_value)


def initialize(cfg, model, actor, foundation):
    seed(cfg["seed"])
    learner = Learner(cfg, model["spec"])
    if actor["bundle"] != foundation.bundle:
        raise ValueError("初期Actorの依存関係が不一致")
    learner.actor.load_state_dict(actor["actor"], strict=True)
    learner.value.load_state_dict(model["model"], strict=True)
    learner.offsets = list(model["offsets"])
    source = BASE / "matched"
    if model["bank"] != bank_signature(source):
        raise ValueError("初期replayのActual署名が一致しない")
    train_ids = {r["entry"]["id"] for r in foundation.groups["train"]}
    rows = data(source)
    if any(r["frame"] not in train_ids for r in rows):
        raise ValueError("初期replayに学習以外の形状が含まれています")
    learner.value_groups = [{k: r[k] for k in ("x", "y", "rate")} for r in rows]
    return learner


def load(path, foundation):
    p = torch.load(path, map_location="cpu")
    if p.get("base_sha256") != SHA or p.get("bundle") != foundation.bundle:
        raise ValueError("統合元Selectorまたは凍結依存重みが不一致")
    learner = Learner(p["config"], p["spec"])
    learner.load(p)
    return learner


def store(run, learner, foundation, keep):
    # 既存の原子的保存を使い、統合元の署名をpayloadにも追加する。
    learner.base_sha256 = SHA
    return write_checkpoint(run, learner, foundation, keep=keep)


def validate_config(cfg):
    if not cfg["train_widths"] or not set(cfg["train_widths"]) <= set(SUPPORTED):
        raise ValueError("指定Voxel SizeはSelectorの配備幅に合わせてください")
    if len(set(cfg["train_widths"])) != len(cfg["train_widths"]):
        raise ValueError("量子化幅に重複があります")
    if not 0 <= cfg["broad_floor"] <= cfg["exploration"] <= 1:
        raise ValueError("探索率が範囲外")
    if not all(
        np.isfinite(cfg[k]) and cfg[k] > 0
        for k in ("actor_lr", "value_lr", "temperature", "clip")
    ):
        raise ValueError("学習率・温度・勾配clipは正の有限値が必要")
    if cfg["proposals"] < 2 or cfg["diagnostic_every"] < 0 or cfg["state_repeat"] < 1:
        raise ValueError("候補数は2以上、診断間隔は0以上、形状の繰返しは1以上")


def get_roster(cfg, f):
    allowed = cfg["train_frames"]
    roster = [
        r
        for r in f.groups["train"]
        if (r["entry"]["id"] in allowed if allowed else r["entry"]["dataset"] == "8i")
    ]
    if not roster or (allowed and set(allowed) != {r["entry"]["id"] for r in roster}):
        raise ValueError("指定フレームは凍結された訓練分割に必要")
    return roster


def next_state(learner, roster):
    cfg = learner.cfg
    if (
        cfg["diagnostic_every"]
        and (len(learner.history) + 1) % cfg["diagnostic_every"] == 0
    ):
        for r in roster:
            for q in cfg["train_widths"]:
                if q in r["entry"]["voxels"]:
                    return r, q, False, True
    r, q, revisit = scheduled_task(learner, roster)
    return r, q, revisit, False


def train(a, f, initial, actor):
    run = a.run
    last = run / "last.pth"
    monitor = Monitor(run, a.steps_per_episode)
    overrides = {k: getattr(a, k) for k in DEFAULT if getattr(a, k, None) is not None}
    if a.resume is not None:
        src = locate(run, None if a.resume == "last" else Path(a.resume))
        if last.exists() and src != last.resolve():
            raise ValueError("途中stepからの分岐は新規--runを使用します")
        learner = load(src, f)
        if any(learner.cfg[k] != v for k, v in overrides.items()):
            raise ValueError("再開時の学習設定は保存時と合わせてください")
    else:
        if last.exists():
            raise ValueError("既存runの再開には--resumeが必要")
        cfg = dict(DEFAULT, **overrides)
        validate_config(cfg)
        learner = initialize(cfg, initial, actor, f)
    if a.updates <= len(learner.history) or a.save_every < 1 or a.validate_every < 0:
        raise ValueError("更新数は現在より大きく、保存間隔は正、評価間隔は0以上")
    roster = get_roster(learner.cfg, f)
    atomic_json(run / "config.json", learner.cfg)
    if not last.exists():
        store(run, learner, f, keep=True)
    monitor.restore_log(learner.history)
    monitor.render(learner.history, bool(learner.history))
    budget = Budget(run / "train_actual.json", a.actual_budget)
    caches = [BASE / "extended", BASE / "matched", *a.cache_from]
    worker = envs = None
    current = {}
    print(f"ROUTE9_INTEGRATED logs={run} target={a.updates}", flush=True)
    try:
        while len(learner.history) < a.updates:
            if worker is None:
                worker = worker_for(run / f"train_native_{time.time_ns()}")
                envs = Environments(run, worker, budget, caches)
            started = time.perf_counter()
            record, q, revisit, diagnostic = next_state(learner, roster)
            update = len(learner.history) + 1
            current = dict(update=update, frame=record["entry"]["id"], voxel=q)
            print(f"BEGIN update={update} frame={current['frame']} q={q}", flush=True)
            env = envs.get(record)
            encodes, hits = env.actual_calls, env.reused_calls
            view, rd, state_cached = env.training_view(f, q)
            row = learner.step_online(view, rd)
            ep, step = monitor.position(update)
            row.update(
                episode=ep,
                step_in_episode=step,
                seconds=time.perf_counter() - started,
                spent=budget.used,
                new_actual=env.actual_calls - encodes,
                reused=env.reused_calls - hits,
                scheduled_archive=revisit,
                state_cached=state_cached,
                fixed_diagnostic=diagnostic,
                epsilon=row["settings"]["epsilon"],
                discovery_rate=row["positives"] / max(1, row["novel"]),
                legal_rate=row["legal"] / row["behavior_count"],
            )
            periodic = bool(a.validate_every and update % a.validate_every == 0)
            cp = store(
                run,
                learner,
                f,
                keep=periodic
                or step == monitor.steps
                or update in (a.updates,)
                or update % a.save_every == 0,
            )
            monitor.append(learner.history, a.updates, budget.limit)
            if periodic or evaluation_waiting(run):
                envs.close()
                worker.close()
                worker = envs = None
                with validation_lock(run), preserve_rng():
                    if periodic:
                        validate(run, cp, f, a.validation_budget)
                        choose_best(run)
                monitor.render(learner.history, True)
    except BaseException as exc:
        atomic_json(
            run / "last_event.json",
            dict(
                current,
                type=type(exc).__name__,
                error=str(exc),
                traceback=traceback.format_exc(),
                last_committed=len(torch.load(last, map_location="cpu")["history"]),
            ),
        )
        if not isinstance(exc, (KeyboardInterrupt, LimitReached)):
            raise
        print("TRAIN_STOP", type(exc).__name__, str(exc), flush=True)
    finally:
        if envs is not None:
            envs.close()
        if worker is not None:
            worker.close()
        history = torch.load(last, map_location="cpu")["history"]
        monitor.restore_log(history)
        monitor.render(history, True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    choices = p.add_subparsers(dest="cmd", required=True)
    for name in (
        "train",
        "init",
        "validate",
        "plot",
        "infer",
        "select",
        "publish-logs",
    ):
        s = choices.add_parser(name)
        s.add_argument(
            "--run",
            type=lambda v: Path(v).expanduser().resolve(),
            required=name != "train",
        )
        if name in ("train", "publish-logs"):
            s.add_argument("--log-root", type=Path, default=LOG_ROOT)
        if name in ("validate", "infer"):
            s.add_argument("--checkpoint", type=Path)
        if name in ("train", "validate"):
            s.add_argument("--validation-budget", type=int, default=500)
        if name in ("train", "init"):
            for k in ("seed", "proposals", "state_repeat", "diagnostic_every"):
                s.add_argument("--" + k.replace("_", "-"), type=int)
            for k in ("actor_lr", "value_lr", "exploration", "temperature", "clip"):
                s.add_argument("--" + k.replace("_", "-"), type=float)
            s.add_argument("--train-widths", type=float, nargs="+")
            s.add_argument("--train-frames", nargs="+")
        if name == "train":
            s.add_argument("--updates", type=int, required=True)
            s.add_argument("--resume", nargs="?", const="last")
            s.add_argument("--actual-budget", type=int, default=1000)
            s.add_argument("--save-every", type=int, default=16)
            s.add_argument("--validate-every", type=int, default=32)
            s.add_argument("--steps-per-episode", type=int)
            s.add_argument("--cache-from", type=Path, action="append", default=[])
        if name == "infer":
            s.add_argument("--input", type=Path, required=True)
            s.add_argument("--voxel-size", type=float, required=True)
            s.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "train" and a.resume is not None and a.run is None:
        p.error("再開時は既存の --run を指定してください")
    return a


def train_command(a):
    def stop(_signal, _frame):
        raise KeyboardInterrupt("SIGTERM")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with console_log(a.run):
            dated, log = publish_logs(a.run, a.log_root, remember_start=True)
            print(f"日付フォルダ: {dated}\n訓練ログ: {log}\n実保存先: {a.run}", flush=True)
            f = Foundation(a.run)
            initial, actor = protect(a.run, f)
            train(a, f, initial, actor)
    finally:
        signal.signal(signal.SIGTERM, previous)


def main():
    a = arguments()
    if a.cmd == "publish-logs":
        if not (a.run / "monitor/console.log").is_file():
            raise FileNotFoundError(a.run / "monitor/console.log")
        dated, log = publish_logs(a.run, a.log_root)
        print(f"日付フォルダ: {dated}\n訓練ログ: {log}", flush=True)
        return
    if a.run is None:
        a.run = new_run(a.log_root)
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    if (
        a.cmd in ("validate", "plot", "select", "infer")
        and not (a.run / "last.pth").exists()
    ):
        raise FileNotFoundError(a.run / "last.pth")
    if a.cmd == "validate":
        with validation_lock(a.run):
            f = Foundation(a.run)
            cp = pin_checkpoint(a.run, locate(a.run, a.checkpoint))
            validate(a.run, cp, f, a.validation_budget)
            print(choose_best(a.run), flush=True)
        with suppress(BlockingIOError), lock(a.run):
            h = torch.load(a.run / "last.pth", map_location="cpu")["history"]
            Monitor(a.run).render(h, True, strict=True)
        return
    with lock(a.run):
        if a.cmd == "plot":
            h = torch.load(a.run / "last.pth", map_location="cpu")["history"]
            m = Monitor(a.run)
            m.restore_log(h)
            m.render(h, True, strict=True)
        elif a.cmd == "select":
            with validation_lock(a.run):
                print(choose_best(a.run), flush=True)
        elif a.cmd == "train":
            train_command(a)
        else:
            f = Foundation(a.run)
            initial, actor = protect(a.run, f)
            if a.cmd == "infer":
                inference(a.run, a.checkpoint, a.input, a.voxel_size, a.output, f)
            elif a.cmd == "init":
                if (a.run / "last.pth").exists():
                    raise FileExistsError(a.run / "last.pth")
                cfg = dict(
                    DEFAULT,
                    **{
                        k: getattr(a, k)
                        for k in DEFAULT
                        if getattr(a, k, None) is not None
                    },
                )
                validate_config(cfg)
                get_roster(cfg, f)
                store(a.run, initialize(cfg, initial, actor, f), f, keep=True)


if __name__ == "__main__":
    main()
