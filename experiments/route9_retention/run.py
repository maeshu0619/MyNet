"""Route9 Actorの独立試験。fit、正式Validation、学習済み推論を実行する。"""
import argparse
import os
import random
from pathlib import Path
import shutil
import time

import torch

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.monitor import console_log, preserve_rng
from experiments.route9.run import atomic_json
from experiments.route9_integrated.learning import rng_state, restore_rng
from experiments.route9_integrated.log_paths import LOG_ROOT, publish_logs
from experiments.route9_integrated.monitor import Monitor as ExistingMonitor
from experiments.route9_integrated.run import Environments, seed
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, LimitReached, lock
from experiments.route9_precision.study import execute, snapshot
from experiments.route9_selector.candidates import SUPPORTED
from experiments.route9_selector.evaluate import evaluate
from experiments.route9_selector.train import Head
from experiments.route9_stability.proposal import Proposer
from utils.bdrate.io import sha256

from .learning import Learning
from .policy import LegalActor, Planner

LOG = Path("/data/maejima/log/independent_experiments")
SOURCE = LOG / "route9_actor_long_U1VRvO"
AUDIT = LOG / "route9_attribution_20261213"
FORMAL = LOG / "route9_selector_20261212" / "formal"
SHA64 = "a6a933458874dc59b8e9c14245b34844726e8d8e653c36ceb9f1d90fb5148def"
BASELINE = AUDIT / "protected_originals/steps/000064.pth"
CASES = (
    ("8i_longdress_longdress_vox10_1126_27b6edd4", 1.75),
    ("8i_loot_loot_vox10_1102_af0df96b", 3.0),
    ("8i_redandblack_redandblack_vox10_1552_5056b1d1", 2.5),
    ("8i_soldier_soldier_vox10_0737_cd54a4d9", 1.5),
)
CACHES = [SOURCE, SOURCE/"validation_work", AUDIT/"matrix", AUDIT/"probe",
          AUDIT/"archive", FORMAL, LOG/"route9_actor_20261213"/"control"]


class Monitor(ExistingMonitor):
    def episode_rows(self, data):
        groups = super().episode_rows(data)
        for i, g in enumerate(groups):
            group = data[i*self.steps:(i+1)*self.steps]
            for k in ("retained", "reference_positive", "new_success"):
                g["total_" + k] = sum(row[k] for row in group)
            n = g["total_reference_positive"]
            g["retention"] = g["total_retained"] / n if n else None
            behavior = sum(r["behavior_count"] for r in group)
            g["where_amount_match"] = sum(r["legal"] for r in group) / behavior if behavior else None
        return groups

    def append(self, history, target, limit):
        super().append(history, target, limit)
        row = history[-1]
        print("RETENTION", row["retained"], "/", row["reference_positive"],
              "new_dual", row["new_success"], "where_amount", row["where_amount_match"], flush=True)


def overwrite_checkpoint(destination, value):
    temp = destination.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(destination)


def reference(run, f):
    backup = run / "protected/actor64.pth"
    if not backup.exists():
        if sha256(BASELINE) != SHA64:
            raise ValueError("64更新の参照重みが不一致")
        temp = backup.with_suffix(".tmp")
        shutil.copy2(BASELINE, temp)
        temp.chmod(0o444)
        temp.replace(backup)
    if sha256(backup) != SHA64:
        raise ValueError("作業用参照重みが不一致")
    original = torch.load(backup, map_location="cpu")
    if f.bundle != original["bundle"] or len(original["history"]) != 64:
        raise ValueError("64更新のRoot依存関係が不一致")
    return original


def planner_for(run, foundation, cfg, checkpoint=None):
    original = reference(run, foundation)
    source = Proposer().eval().requires_grad_(False)
    source.load_state_dict(original["actor"], strict=True)
    value = Head(original["spec"]).eval().requires_grad_(False)
    value.load_state_dict(original["value"], strict=True)
    actor = LegalActor()
    if checkpoint:
        if checkpoint["bundle"] != foundation.bundle or checkpoint["reference"] != SHA64:
            raise ValueError("Checkpointの参照署名が不一致")
        actor.load_state_dict(checkpoint["actor"], strict=True)
    planner = Planner(actor, source, value, original["offsets"], cfg, len(checkpoint["history"]) if checkpoint else 0)
    return planner, original


def payload(planner, optimizer, memory, history, cfg, f):
    return dict(
        format=1, reference=SHA64, bundle=f.bundle, config=cfg, history=history, memory=memory,
        actor=planner.actor.state_dict(), opt_actor=optimizer.state_dict(), rng=rng_state(),
        curriculum=dict(updates=len(history), phase=history[-1]["next_phase"] if history else 1),
    )


def save(run, value, checkpoint=True):
    overwrite_checkpoint(run / "last.pth", value)
    if checkpoint:
        destination = run / "steps" / f"{len(value['history']):06d}.pth"
        stage = destination.with_suffix(".tmp")
        shutil.copyfile(run / "last.pth", stage)
        stage.replace(destination)


def read_checkpoint(path):
    p = torch.load(path, map_location="cpu")
    if p.get("format") != 1 or p["curriculum"]["updates"] != len(p["history"]):
        raise ValueError("Checkpoint形式が不一致")
    return p


def register_trial(run, cp, dirname):
    baseline = read_json(AUDIT/"performance_best_trial.json")["akima"]
    groups = {g: read_json(dirname/g/"summary.json") for g in baseline}
    checkpoint_sha = sha256(cp)
    if any(row["checkpoint_sha256"] != checkpoint_sha or row["test_used"] for row in groups.values()):
        raise ValueError("正式評価の重みまたはデータ分割が不一致")
    values = {g: row["score"] for g,row in groups.items()}
    previous = run/"performance_best_trial.json"
    comparison = read_json(previous)["akima"] if previous.exists() else baseline
    if not all(v is not None for v in values.values()):
        return
    differences = [values[g][m] - comparison[g][m] for g in baseline for m in ("d1","d2")]
    if max(differences) <= 0 and min(differences) < 0:
        atomic_json(previous, dict(
            role="performance_best_trial", checkpoint=str(cp.resolve()), sha256=checkpoint_sha,
            akima=values, pchip={g: row["pchip"] for g,row in groups.items()}
        ))


def formal(run, cp, foundation, actual_budget, cache_origins):
    data = read_checkpoint(cp)
    planner, _ = planner_for(run, foundation, data["config"], data)
    dirname = run / "validation" / sha256(cp)[:16]
    if all((dirname/g/"summary.json").is_file() for g in ("fixed", "development")):
        register_trial(run, cp, dirname)
        return dirname
    # 既存Selectorの正式評価器を使う。キャッシュキーはNative契約・量子化・座標・MPEG契約。
    working = run / "validation_work"
    working.mkdir(exist_ok=True)
    for parent in cache_origins:
        for src in (parent/"actual_cache").glob("*/*/*/*/*/row.json"):
            dst = working/"actual_cache"/src.relative_to(parent/"actual_cache")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
    w = worker_for(run/f"validation_native_{time.time_ns()}")
    try:
        evaluated = evaluate(working, cp, foundation, planner, w,
                             Budget(run/"validation_actual.json", actual_budget))
    finally:
        w.close()
    for g in ("fixed","development"):
        p = evaluated/g/"summary.json"
        atomic_json(p, dict(read_json(p), update=len(data["history"])))
    dirname.parent.mkdir(exist_ok=True)
    evaluated.rename(dirname)
    register_trial(run, cp, dirname)
    return dirname


def step_phase(update):
    return 1 if update <= 4 else 2 if update <= 24 else 3


def train(a, f):
    run = a.run
    monitor = Monitor(run, a.steps_per_episode)
    (run/"steps").mkdir(exist_ok=True)
    budget = Budget(run/"train_actual.json", a.actual_budget)
    if a.resume:
        loaded = read_checkpoint(run/"last.pth")
        cfg, memory, history = (loaded[k] for k in ("config","memory","history"))
        if a.variant is not None or a.seed is not None or a.actor_lr is not None or a.pareto_gate:
            raise ValueError("再開時は学習設定をcheckpointから復元する")
    else:
        if (run/"last.pth").exists():
            raise FileExistsError(run/"last.pth")
        cfg = dict(variant=a.variant or "paired", seed=a.seed if a.seed is not None else 309,
                   actor_lr=a.actor_lr if a.actor_lr is not None else 0.001,
                   keep_reference=True, catalog=48, teacher_weight=0.015, pareto_gate=a.pareto_gate)
        seed(cfg["seed"])
        loaded, history = None, []
        memory = dict(archive={}, replay=[], seen=set())
    planner, original = planner_for(run, f, cfg, loaded)
    optimizer = torch.optim.AdamW(planner.actor.parameters(), lr=cfg["actor_lr"])
    if cfg["actor_lr"] <= 0:
        raise ValueError("actor-lrは正の値が必要")
    if loaded:
        optimizer.load_state_dict(loaded["opt_actor"])
        restore_rng(loaded["rng"])
    else:
        # Archiveは元の訓練分割を照合して引き継ぐ。推論・Validationからは参照しない。
        train_hashes = {r["entry"]["source_sha256"] for r in f.groups["train"]}
        memory["archive"] = {k: v for k,v in original["archive"].items() if k[0] in train_hashes}
        atomic_json(run/"config.json", cfg)
        save(run, payload(planner, optimizer, memory, history, cfg, f))
    monitor.restore_log(history)
    learner = Learning(planner, cfg, optimizer, memory)
    if a.updates <= len(history) or a.save_every < 1 or a.validate_every < 0:
        raise ValueError("更新数、保存間隔、評価間隔を確認")
    roster = {r["entry"]["id"]: r for r in f.groups["train"]}
    long_states = [(name, width) for name, r in roster.items() if r["entry"]["dataset"] == "8i"
                   for width in SUPPORTED if width in r["entry"]["voxels"]]
    random.Random(cfg["seed"]).shuffle(long_states)
    worker = envs = None
    caches = [*CACHES, *a.cache_from]
    try:
        while len(history) < a.updates:
            if worker is None:
                worker = worker_for(run/f"native_{time.time_ns()}")
                envs = Environments(run, worker, budget, caches)
            t = time.perf_counter()
            update = len(history) + 1
            # 短期対照の順序を固定し、その後は訓練分割の形状・量子化を一巡する。
            frame, q = (CASES[(update-1) % len(CASES)] if update <= 8
                        else long_states[(update-9) % len(long_states)])
            phase = step_phase(update)
            epsilon = (0.35, 0.22, 0.12)[phase-1]
            print("BEGIN", update, frame, q, flush=True)
            env = envs.get(roster[frame])
            calls, hits = env.actual_calls, env.reused_calls
            view, rd, _ = env.training_view(f, q)
            row = learner.step(view, rd, phase, epsilon, update % 3 == 0)
            ep, n = monitor.position(update)
            row.update(update=update, frame=frame, voxel=q, settings=dict(phase=phase,epsilon=epsilon),
                       next_phase=step_phase(update+1), episode=ep, step_in_episode=n, epsilon=epsilon,
                       seconds=time.perf_counter()-t, spent=budget.used, new_actual=env.actual_calls-calls,
                       reused=env.reused_calls-hits)
            history.append(row)
            planner.updates = update
            periodic = bool(a.validate_every and update % a.validate_every == 0)
            keep = periodic or n == monitor.steps or update % a.save_every == 0 or update == a.updates
            save(run, payload(planner, optimizer, memory, history, cfg, f), keep)
            monitor.append(history, a.updates, budget.limit)
            if periodic:
                envs.close()
                worker.close()
                envs = worker = None
                with preserve_rng():
                    formal(run, run/"steps"/f"{update:06d}.pth", f, a.validation_budget, caches)
                monitor.render(history, True)
    except (KeyboardInterrupt, LimitReached) as e:
        print("TRAIN_STOP", str(e), flush=True)
    finally:
        if envs is not None:
            envs.close()
        if worker is not None:
            worker.close()
        committed = read_checkpoint(run/"last.pth")["history"]
        monitor.restore_log(committed)
        if committed:
            monitor.render(committed, True, strict=True)


def infer(run, cp, input_path, q, f):
    data = read_checkpoint(cp)
    planner, _ = planner_for(run, f, data["config"], data)
    record = entry(input_path, "custom", input_path.parent.name, "inference", 1023.0)
    record["voxels"] = [q]
    output = run/f"inference_{time.time_ns()}"
    observations = Frame(output/"observations", record, evaluate_quality=False)
    try:
        observations.inputs(q)
    finally:
        observations.close()
    worker = worker_for(run/f"inference_native_{time.time_ns()}")
    env = FastEnvironment(output, dict(entry=record, folder=str(output/"observations")), worker, quality=False)
    try:
        _, pool, anchor = f.setup(env, q)
        plan, audit = planner.choose(pool, anchor) if pool is not None and q in SUPPORTED else (anchor, {})
        rd = execute(env, snapshot(env), plan)
        atomic_json(output/"result.json", dict(rd, selection=audit, checkpoint_sha256=sha256(cp)))
        print(output, rd["bits"], flush=True)
    finally:
        env.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train","validate","infer","plot"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--variant", choices=("pg","paired","calibrated"))
    p.add_argument("--seed", type=int)
    p.add_argument("--pareto-gate", action="store_true")
    p.add_argument("--actor-lr", type=float)
    p.add_argument("--updates", type=int, default=128)
    p.add_argument("--actual-budget", type=int, default=1500)
    p.add_argument("--validation-budget", type=int, default=200)
    p.add_argument("--save-every", type=int, default=16)
    p.add_argument("--steps-per-episode", type=int)
    p.add_argument("--validate-every", type=int, default=32)
    p.add_argument("--cache-from", type=Path, action="append", default=[])
    p.add_argument("--log-root", type=Path, default=LOG_ROOT)
    p.add_argument("--input", type=Path)
    p.add_argument("--voxel-size", type=float)
    a = p.parse_args()
    a.run = a.run.resolve()
    a.run.mkdir(parents=True, exist_ok=True)
    cp = a.checkpoint or a.run/"last.pth"
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        if a.command == "train":
            with console_log(a.run):
                dated, log = publish_logs(a.run, a.log_root, remember_start=True)
                print("日付フォルダ", dated, "訓練ログ", log, flush=True)
                train(a, Foundation(a.run))
        elif a.command == "plot":
            history = read_checkpoint(cp)["history"]
            mon = Monitor(a.run)
            mon.restore_log(history)
            mon.render(history, True, strict=True)
        elif a.command == "validate":
            f = Foundation(a.run)
            print("VALIDATION", formal(a.run, cp, f, a.validation_budget, [*CACHES, *a.cache_from]), flush=True)
            Monitor(a.run).render(read_checkpoint(cp)["history"], True, strict=True)
        else:
            if a.input is None or a.voxel_size is None:
                p.error("inferには--inputと--voxel-sizeが必要")
            infer(a.run, cp, a.input, a.voxel_size, Foundation(a.run))


if __name__ == "__main__":
    main()
