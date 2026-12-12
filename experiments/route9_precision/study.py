"""共通Actualバンクと非破壊の評価環境。"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
import torch

from experiments.route9.cached_metric import CachedMetric
from experiments.route9.fast_environment import FastEnvironment, digest
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import initialize, read_json, worker_for
from experiments.route9_joint.run import log_rate
from experiments.route9_joint.value import ValuePolicy, initial_state
from utils.bdrate.io import sha256

from .edits import Edits, identity
from . import plan


class Budget:
    def __init__(self, limit):
        self.remaining = limit
        self.lock = Lock()

    def charge(self):
        with self.lock:
            if self.remaining <= 0:
                raise RuntimeError("計画した新規Actual上限に到達")
            self.remaining -= 1


class SharedWorker:
    def __init__(self, native):
        self.native = native
        self.contract = native.contract
        self.lock = Lock()

    def request(self, *args, **kwargs):
        # Native応答の対応を保ちつつ別フレームのMPEG測定を重ねる。
        with self.lock:
            return self.native.request(*args, **kwargs)


class Observations(FastEnvironment):
    def __init__(self, output, record, worker, budget):
        super().__init__(
            output / "work" / record["entry"]["id"], record, worker, quality=False
        )
        self.quality = True
        self.budget = budget
        self.legacy = self.global_root
        self.global_root = (
            output / "actual_cache" / worker.contract / self.entry["source_sha256"]
        )
        self.metric = CachedMetric(
            self.frame.ref, self.entry, self.global_root / "metric_inputs", 2
        )
        import hashlib

        self.metric_key = hashlib.sha256(
            json.dumps(self.metric.signature, sort_keys=True).encode()
        ).hexdigest()

    def encode(self, points):
        path = self.legacy / str(self.v) / digest(points) / self.metric_key / "row.json"
        if path.exists():
            self.reused_calls += 1
            return read_json(path)
        return super().encode(points)

    def _encode_one(self, rows, folder):
        if not (folder / "row.json").exists():
            self.budget.charge()
        return super()._encode_one(rows, folder)


def system(output):
    root, config, protocol = initialize()
    release = read_json(plan.RELEASE)
    if (
        release["checkpoint_sha256"] != plan.BASE_SHA
        or sha256(release["checkpoint"]) != plan.BASE_SHA
    ):
        raise ValueError("指定された分散Prune checkpointと一致しません")
    old = ValuePolicy()
    old.load_state_dict(torch.load(release["checkpoint"], map_location="cpu")["value"])
    old.eval().requires_grad_(False)
    manifest = dict(
        checkpoint=release["checkpoint"],
        hash=plan.BASE_SHA,
        train=plan.TRAIN_STATES,
        development=plan.DEVELOPMENT_FRAMES,
        extension=plan.EXTENSION_STATES,
        trials=plan.TRIALS,
        train_budget=plan.TRAIN_ACTUAL_BUDGET,
        validation_budget=plan.VALIDATION_ACTUAL_BUDGET,
        extension_budget=plan.EXTENSION_ACTUAL_BUDGET,
        short_updates=plan.SHORT_UPDATES,
    )
    file = output / "plan.json"
    if file.exists():
        if read_json(file) != json.loads(json.dumps(manifest)):
            raise ValueError("実験計画が変更されています")
    else:
        atomic_json(file, manifest)
    return root, config, old, protocol, release


def snapshot(env):
    return {
        k: getattr(env, k)
        for k in ("points", "current", "inp", "native", "invalid", "before_reward")
    }


def execute(env, state, action):
    for k, v in state.items():
        setattr(env, k, v)
    result, _ = env.transition(action)
    if env.invalid:
        raise ValueError("候補の合法な整数編集に失敗")
    return result


def score(base, value):
    try:
        return log_rate(base, value)
    except ValueError:
        return None


def compare(base, anchor, row):
    a, b = score(base, anchor), score(base, row)
    if a is None or b is None:
        return None
    return (b - a).tolist()


def sample_items(rows, width):
    # 広域、異なる並べ方、細かな位置交換と形状補正を順に計測する。
    by = {(r["variant"], r.get("scope", 0)): r for r in rows}
    keys = [
        ("stop", 0),
        ("wide", 16),
        ("wide", 48),
        ("wide", 96),
        ("risk", 64),
        ("risk", 160),
        ("wide", 224),
        ("wide", 320),
        ("where", 64),
        ("amount", 72),
        ("add", 64),
        ("count", 64),
    ]
    if width < 2:
        keys = [
            ("wide", 8),
            ("wide", 16),
            ("wide", 32),
            ("wide", 48),
            ("risk", 32),
            ("risk", 64),
            ("where", 32),
            ("amount", 36),
        ]
    return [by[k] for k in keys if k in by]


def collect_state(env, root, config, old, v, limit, active=None):
    t = time.perf_counter()
    calls, hits = env.actual_calls, env.reused_calls
    start, done, _ = initial_state(env, root, config, v)
    info = dict(frame=env.entry["id"], voxel=v, root=start, GT=env.frame.base)
    if done:
        return dict(
            info,
            anchor=start,
            samples=[],
            new_actual=env.actual_calls - calls,
            reused=env.reused_calls - hits,
            seconds=time.perf_counter() - t,
            phases={},
        )
    edits = Edits(env, config["structural_budget"], old)
    at_root = snapshot(env)
    anchor = execute(env, at_root, edits.anchor)
    for k, val in at_root.items():
        setattr(env, k, val)
    family = "fine" if v < 2 else "all"
    candidates = edits.generate(family)
    samples = []
    seen = {identity(edits.anchor)}
    phases = Counter()

    def run(seq, phase, cap):
        filled = 0
        for action in seq:
            if filled >= cap or len(samples) >= limit:
                break
            key = identity(action)
            if key in seen:
                continue
            seen.add(key)
            for k, val in at_root.items():
                setattr(env, k, val)
            x = edits.encode([action])[0].tolist()
            before = env.actual_calls
            row = execute(env, at_root, action)
            obs = dict(
                action=action,
                x=x,
                y=compare(env.frame.base, anchor, row),
                row=row,
                phase=phase,
                new_actual=env.actual_calls - before,
            )
            samples.append(obs)
            filled += 1
            phases[phase] += 1

    if active is not None:
        from .learner import select

        model, trial = active
        _, seed, _, mode, margin = trial
        best, audit = select(model, edits, mode, margin)
        options = list(edits.generate(mode, around=best))[1:]
        if options:
            with torch.no_grad():
                utility = -model.head(torch.from_numpy(edits.encode(options))).amax(1)
            p = (0.75 * (utility / 0.35).softmax(0) + 0.25 / len(options)).numpy()
            rng = np.random.default_rng(
                seed + int(v * 100) + sum(map(ord, env.entry["id"]))
            )
            picked = rng.choice(
                len(options), size=min(3, len(options)), replace=False, p=p / p.sum()
            )
            run([best] + [options[j] for j in picked], 4, 4)
            info["network_proposals"] = dict(
                selected=audit, sample_prior=[float(p[j]) for j in picked]
            )
    run(sample_items(candidates, v), 1, 3 if active is not None else 7)
    supported = [
        s
        for s in samples
        if s["y"] is not None and max(s["y"]) < 0 and s["action"].get("scope", 0)
    ]
    # 追加観測の中心にだけ実測を使う。評価/推論環境ではモデルで中心を選ぶ。
    for k, val in at_root.items():
        setattr(env, k, val)
    focus = (
        min(supported, key=lambda s: max(s["y"]))["action"]
        if supported
        else edits.anchor
    )
    local = edits.generate(family, around=focus)
    # 同予算Whereを優先し、候補の順序は状態ごとに回転する。
    where = [a for a in local if a["variant"] == "where"]
    nearby = [a for a in local if a["variant"] == "amount"]
    order = (int(v * 100) + sum(ord(c) for c in env.entry["id"])) % max(len(nearby), 1)
    nearby = nearby[order:] + nearby[:order]
    run(where[:2] + nearby, 2, 3)
    run([a for a in local if a["variant"] in ("add", "count")] + candidates, 3, limit)
    return dict(
        info,
        anchor=anchor,
        anchor_action=edits.anchor,
        samples=samples,
        new_actual=env.actual_calls - calls,
        reused=env.reused_calls - hits,
        seconds=time.perf_counter() - t,
        phases=dict(phases),
    )


def collect(output, extension=False, from_model=None):
    root, config, old, protocol, _ = system(output)
    active = None
    if from_model is not None:
        from .learner import Ranker

        path = output / "training" / from_model / "checkpoint.pth"
        learned = torch.load(path, map_location="cpu")
        if not extension or learned["reference"] != plan.BASE_SHA:
            raise ValueError("追加観測の開始モデルが不正です")
        model = Ranker().eval()
        model.load_state_dict(learned["model"])
        active = (model, learned["trial"])
    states = plan.EXTENSION_STATES if extension else plan.TRAIN_STATES
    directory = output / ("bank_extension" if extension else "bank")
    directory.mkdir(exist_ok=True)
    spent = sum(read_json(f)["new_actual"] for f in directory.glob("*.json"))
    budget = Budget(
        (plan.EXTENSION_ACTUAL_BUDGET if extension else plan.TRAIN_ACTUAL_BUDGET)
        - spent
    )
    worker = worker_for(output / f"native_{time.time_ns()}")
    try:
        for i, q in states:
            name = f"{i:02d}_{q}"
            path = directory / f"{name}.json"
            if path.exists():
                continue
            env = Observations(output, protocol["train"][i], worker, budget)
            try:
                value = collect_state(
                    env,
                    root,
                    config,
                    old,
                    q,
                    plan.EXTENSION_MEASUREMENTS_PER_STATE
                    if extension
                    else plan.TRAIN_MEASUREMENTS_PER_STATE,
                    active,
                )
                atomic_json(path, value)
                gains = sum(
                    s["y"] is not None and max(s["y"]) < 0 for s in value["samples"]
                )
                print(
                    "BANK",
                    name,
                    len(value["samples"]),
                    gains,
                    value["new_actual"],
                    round(value["seconds"], 2),
                    flush=True,
                )
            finally:
                env.close()
    finally:
        worker.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extension", action="store_true")
    p.add_argument("--from-model")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    collect(args.output, args.extension, args.from_model)


if __name__ == "__main__":
    main()
