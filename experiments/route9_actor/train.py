"""配置のcreditを比較する学習入口。評価・推論はIntegratedと互換。"""

import argparse
import os
from pathlib import Path
import signal
import time
import traceback

import torch

from experiments.route9.monitor import console_log, preserve_rng
from experiments.route9.run import atomic_json
from experiments.route9_integrated import run as common
from experiments.route9_integrated.log_paths import LOG_ROOT, new_run, publish_logs
from experiments.route9_integrated.monitor import Monitor
from experiments.route9_integrated.release import BASE, SHA
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, LimitReached, lock
from experiments.route9_joint.common import read_json, worker_for
from utils.bdrate.io import sha256

from .learning import Learner
from .probe import ORIGINAL


def initialize(a, f):
    last = a.run / "last.pth"
    init, actor = common.protect(a.run, f)
    if a.resume:
        if a.archive or any(getattr(a, k) is not None for k in OVERRIDES):
            raise ValueError("再開時は学習設定とArchiveをcheckpointから復元する")
        p = torch.load(last, map_location="cpu")
        if (
            p["bundle"] != f.bundle
            or p["base_sha256"] != SHA
            or "strategy" not in p["config"]
        ):
            raise ValueError("異なる実験形式のcheckpoint")
        model = Learner(p["config"], p["spec"])
        model.load(p)
        return model
    if last.exists():
        raise FileExistsError(last)
    cfg = dict(common.DEFAULT, strategy="bounded", paired_schedule=False)
    cfg.update({k: getattr(a, k) for k in OVERRIDES if getattr(a, k) is not None})
    common.validate_config(cfg)
    old = common.initialize(cfg, init, actor, f)
    old.base_sha256 = SHA
    model = Learner(cfg, old.spec)
    model.load(old.payload())
    if a.archive:
        data = torch.load(a.archive, map_location="cpu")
        if data["bundle"] != f.bundle or data["base_sha256"] != SHA:
            raise ValueError("開始Archiveの基準が不一致")
        train = {r["entry"]["source_sha256"] for r in f.groups["train"]}
        if any(k[0] not in train for k in data["archive"]):
            raise ValueError("開始Archiveに訓練外の形状を含む")
        model.archive = data["archive"]
        model.seen = {sample for sample in data["seen"] if sample[0][0] in train}
        atomic_json(
            a.run / "archive_source.json",
            dict(path=str(a.archive.resolve()), sha256=sha256(a.archive)),
        )
    return model


def scheduled(model, roster):
    if not model.cfg["paired_schedule"]:
        return common.next_state(model, roster)
    states = [
        (r, q)
        for r in roster
        for q in model.cfg["train_widths"]
        if q in r["entry"]["voxels"]
    ]
    i = len(model.history) // model.cfg["state_repeat"]
    r, q = states[i % len(states)]
    return r, q, False, False


def train(a, f):
    run = a.run
    last = run / "last.pth"
    model = initialize(a, f)
    if a.updates <= len(model.history) or a.save_every < 1 or a.validate_every < 0:
        raise ValueError("更新数・保存間隔・評価間隔を確認")
    roster = common.get_roster(model.cfg, f)
    monitor = Monitor(run)
    budget = Budget(run / "train_actual.json", a.actual_budget)
    if not last.exists():
        common.store(run, model, f, True)
        atomic_json(run / "config.json", model.cfg)
    if not (run / "selected.json").exists():
        atomic_json(
            run / "selected.json", read_json(run / "protected/selector_reference.json")
        )
    monitor.restore_log(model.history)
    worker = envs = None
    current = {}
    try:
        while len(model.history) < a.updates:
            if worker is None:
                worker = worker_for(run / f"native_{time.time_ns()}")
                envs = common.Environments(
                    run,
                    worker,
                    budget,
                    [ORIGINAL, BASE / "extended", BASE / "matched", *a.cache_from],
                )
            t = time.perf_counter()
            r, q, revisit, diagnostic = scheduled(model, roster)
            update = len(model.history) + 1
            current = dict(update=update, frame=r["entry"]["id"], voxel=q)
            print("BEGIN", current, flush=True)
            env = envs.get(r)
            before, hits = env.actual_calls, env.reused_calls
            view, rd, cached = env.training_view(f, q)
            row = model.step_online(view, rd)
            ep, step = monitor.position(update)
            row.update(
                episode=ep,
                step_in_episode=step,
                seconds=time.perf_counter() - t,
                spent=budget.used,
                new_actual=env.actual_calls - before,
                reused=env.reused_calls - hits,
                scheduled_archive=revisit,
                state_cached=cached,
                fixed_diagnostic=diagnostic,
                epsilon=row["settings"]["epsilon"],
                discovery_rate=row["positives"] / max(1, row["novel"]),
                legal_rate=row["legal"] / row["behavior_count"],
            )
            periodic = bool(a.validate_every and update % a.validate_every == 0)
            cp = common.store(
                run,
                model,
                f,
                keep=periodic
                or step == monitor.steps
                or update % a.save_every == 0
                or update == a.updates,
            )
            monitor.append(model.history, a.updates, budget.limit)
            if periodic or common.evaluation_waiting(run):
                envs.close()
                worker.close()
                worker = envs = None
                with common.validation_lock(run), preserve_rng():
                    if periodic:
                        common.validate(run, cp, f, a.validation_budget)
                monitor.render(model.history, True)
    except BaseException as e:
        atomic_json(
            run / "last_event.json",
            dict(
                current,
                type=type(e).__name__,
                error=str(e),
                traceback=traceback.format_exc(),
                last_committed=len(torch.load(last, map_location="cpu")["history"]),
            ),
        )
        if not isinstance(e, (KeyboardInterrupt, LimitReached)):
            raise
        print("TRAIN_STOP", type(e).__name__, str(e), flush=True)
    finally:
        if envs is not None:
            envs.close()
        if worker is not None:
            worker.close()
        history = torch.load(last, map_location="cpu")["history"]
        monitor.restore_log(history)
        monitor.render(history, True)


OVERRIDES = (
    "strategy",
    "seed",
    "actor_lr",
    "value_lr",
    "exploration",
    "train_frames",
    "train_widths",
    "start_phase",
    "paired_schedule",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path)
    p.add_argument("--log-root", type=Path, default=LOG_ROOT)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--strategy", choices=("legacy", "robust", "bounded", "control"))
    p.add_argument("--seed", type=int)
    p.add_argument("--actor-lr", type=float)
    p.add_argument("--value-lr", type=float)
    p.add_argument("--exploration", type=float)
    p.add_argument("--train-frames", nargs="+")
    p.add_argument("--train-widths", type=float, nargs="+")
    p.add_argument("--start-phase", type=int, choices=(1, 2, 3))
    p.add_argument("--paired-schedule", action="store_true", default=None)
    p.add_argument("--archive", type=Path)
    p.add_argument("--actual-budget", type=int, default=1200)
    p.add_argument("--validation-budget", type=int, default=500)
    p.add_argument("--validate-every", type=int, default=32)
    p.add_argument("--save-every", type=int, default=16)
    p.add_argument("--cache-from", type=Path, action="append", default=[])
    a = p.parse_args()
    if a.resume and a.run is None:
        p.error("--resumeには--runが必要")
    a.run = (a.run or new_run(a.log_root)).resolve()
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")

    def stop(_signal, _frame):
        raise KeyboardInterrupt("SIGTERM")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with lock(a.run), console_log(a.run):
            dated, log = publish_logs(a.run, a.log_root, remember_start=True)
            print(f"日付フォルダ: {dated}\n訓練ログ: {log}\n実保存先: {a.run}", flush=True)
            train(a, Foundation(a.run))
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
