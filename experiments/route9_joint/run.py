import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from experiments.route8.rd import curves, matched
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.run import atomic_json, sample_record
from utils.bdrate.io import save_json, sha256
from .common import INITIAL, REFERENCE, initialize, read_json, worker_for
from .value import ValuePolicy, candidates, initial_state, select_follow


def observation(env, action):
    row, _ = env.transition(action)
    return row, env.invalid


def log_rate(base, row):
    rates = [matched(base, row, m)["GT_bits_at_quality"] for m in ("d1", "d2")]
    if any(x is None for x in rates):
        return None
    return np.log(row["bits"] / np.asarray(rates)) * 100


class Study:
    def __init__(
        self,
        output,
        compound,
        seed,
        root_anchor=False,
        coarse=False,
        min_training_voxel=0.0,
        warm_start=None,
    ):
        self.output = output
        self.reference, self.config, self.protocol = initialize()
        self.compound = compound
        self.seed = seed
        self.root_anchor = root_anchor
        self.coarse = coarse
        self.train_widths = tuple(
            v for v in (1.5, 2.0, 3.0, 2.5, 2.25) if v >= min_training_voxel
        )
        if min_training_voxel and (not coarse or not self.train_widths):
            raise ValueError("学習用の最小量子化幅は有効な粗量子化設定と組み合わせてください")
        if not min_training_voxel:
            self.train_widths = self.train_widths[:4]
        self.step = 0
        self.bank = []
        torch.manual_seed(seed)
        self.policy = ValuePolicy()
        self.opt = torch.optim.AdamW(
            self.policy.parameters(), lr=0.008, weight_decay=0.01
        )
        self.checkpoint = output / "checkpoint.pth"
        frozen = dict(
            source=str(INITIAL),
            sha256=sha256(INITIAL),
            compound=compound,
            seed=seed,
            root_anchor=root_anchor,
            coarse=coarse,
            validation=read_json(REFERENCE)["score"],
        )
        if min_training_voxel:
            frozen["min_training_voxel"] = min_training_voxel
        if warm_start is not None:
            frozen["warm_start"] = dict(path=str(warm_start), sha256=sha256(warm_start))
        settings = output / "settings.json"
        if settings.exists():
            if read_json(settings) != frozen:
                raise ValueError("再開には同一実験設定が必要です")
        else:
            save_json(settings, frozen)
        source = self.checkpoint if self.checkpoint.exists() else warm_start
        if source is not None:
            saved = torch.load(source, map_location="cpu")
            if (
                saved["reference_sha256"] != frozen["sha256"]
                or saved["compound"] != compound
                or saved["seed"] != seed
            ):
                raise ValueError("初期値の基準モデル・候補構成またはseedが不一致")
            self.policy.load_state_dict(saved["value"])
            self.opt.load_state_dict(saved["optimizer"])
            if source == self.checkpoint:
                self.step = saved["step"]
            self.bank = saved["bank"]
            torch.set_rng_state(saved["torch_rng"])

    def save(self):
        tmp = self.checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                value=self.policy.state_dict(),
                optimizer=self.opt.state_dict(),
                step=self.step,
                bank=self.bank,
                torch_rng=torch.get_rng_state(),
                reference_sha256=sha256(INITIAL),
                compound=self.compound,
                seed=self.seed,
            ),
            tmp,
        )
        tmp.replace(self.checkpoint)

    def proposal(self, env):
        return candidates(
            env, self.reference, self.config, self.compound, self.root_anchor
        )

    def optimize(self):
        norm = 0.0
        loss = None
        if self.bank:
            x, y = (torch.tensor(z, dtype=torch.float32) for z in zip(*self.bank))
            for _ in range(4):
                self.opt.zero_grad()
                loss = smooth_l1_loss(self.policy(x), y, beta=0.25)
                loss.backward()
                norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(), 2.0, error_if_nonfinite=True
                    )
                )
                self.opt.step()
        return None if loss is None else float(loss.detach()), norm

    def record(self, env, row, anchor):
        scores = log_rate(env.frame.base, row)
        return (
            (scores - anchor).tolist()
            if scores is not None and anchor is not None and not env.invalid
            else None
        )

    def train(self, worker, limit):
        envs = {}
        try:
            while self.step < limit:
                record, v = sample_record(self.protocol, self.step, self.seed)
                if self.coarse:
                    records = self.protocol["train"][:4]
                    record = records[self.step % len(records)]
                    v = self.train_widths[
                        (self.step + self.step // len(records)) % len(self.train_widths)
                    ]
                key = record["entry"]["id"]
                if key not in envs:
                    envs[key] = FastEnvironment(
                        self.output / "observations" / key, record, worker
                    )
                env = envs[key]
                t = time.perf_counter()
                calls = env.actual_calls
                root, done, _ = initial_state(env, self.reference, self.config, v)
                traces = []
                norm = 0.0
                loss = None
                if not done:
                    rows, x = self.proposal(env)
                    snapshot = {
                        k: getattr(env, k)
                        for k in ("points", "current", "inp", "native", "invalid")
                    }
                    baseline, _ = observation(env, rows[0])
                    anchor = log_rate(env.frame.base, baseline)
                    probabilities = 0.7 * (
                        self.policy.scores(x).detach() / 0.4
                    ).softmax(0) + 0.3 / len(rows)
                    if len(rows) > 1:
                        # 少数候補を実測。既存方策が低確率の編集も均一探索の成分から観測できる。
                        ids = (
                            torch.multinomial(
                                probabilities[1:],
                                min(2, len(rows) - 1),
                                replacement=False,
                            )
                            + 1
                        ).tolist()
                        remaining = probabilities[1:].sum()
                        for i in ids:
                            for key_, value in snapshot.items():
                                setattr(env, key_, value)
                            row, invalid = observation(env, rows[i])
                            target = self.record(env, row, anchor)
                            traces.append(
                                dict(
                                    action=rows[i],
                                    target=target,
                                    measured=row,
                                    p_before=float(probabilities[i]),
                                    sampling_probability=float(
                                        probabilities[i] / remaining
                                    ),
                                    invalid=invalid,
                                )
                            )
                            remaining = remaining - probabilities[i]
                            if target is not None:
                                self.bank.append((x[i].tolist(), target))
                    self.bank = self.bank[-256:]
                    loss, norm = self.optimize()
                    after = 0.7 * (self.policy.scores(x).detach() / 0.4).softmax(
                        0
                    ) + 0.3 / len(rows)
                    for i, item in zip(ids if len(rows) > 1 else [], traces):
                        item["p_after"] = float(after[i])
                self.step += 1
                out = dict(
                    step=self.step,
                    frame=record["entry"]["id"],
                    voxel=v,
                    root=root,
                    actions=traces,
                    new_Actual=env.actual_calls - calls,
                    score_calls=len(traces),
                    seconds=time.perf_counter() - t,
                    gradient_l2=norm,
                    loss=loss,
                )
                atomic_json(self.output / f"update_{self.step:04d}.json", out)
                self.save()
                print(
                    "update",
                    self.step,
                    "new Actual",
                    out["new_Actual"],
                    "observations",
                    len(self.bank),
                    "gradient",
                    norm,
                    flush=True,
                )
        finally:
            for env in envs.values():
                env.close()

    def validate(self, worker, min_edit_voxel=0.0):
        suffix = "" if min_edit_voxel == 0.0 else f"_local_from_{min_edit_voxel}"
        output = self.output / f"validation_{self.step:04d}{suffix}"
        output.mkdir(exist_ok=True)
        comparisons = []
        with torch.no_grad():
            for record in self.protocol["validation"]:
                entry = record["entry"]
                folder = output / entry["id"]
                folder.mkdir(exist_ok=True)
                env = FastEnvironment(folder, record, worker)
                points = []
                try:
                    for v in entry["voxels"]:
                        path = folder / f"point_{v}.json"
                        if path.exists():
                            value = read_json(path)
                            if value["checkpoint_sha256"] != sha256(self.checkpoint):
                                raise ValueError("中断した評価のcheckpointが変化しています")
                            env.prepare(v)
                        else:
                            r, done, root_action = initial_state(
                                env, self.reference, self.config, v
                            )
                            if done:
                                action = None
                                row = r
                                scores = []
                                p = 1.0
                            else:
                                action, scores, p = select_follow(
                                    self.policy,
                                    env,
                                    self.reference,
                                    self.config,
                                    self.compound,
                                    self.root_anchor,
                                    min_edit_voxel,
                                )
                                row, _ = observation(env, action)
                            value = dict(
                                root=r,
                                final=row,
                                action=action,
                                root_action=root_action,
                                scores=scores,
                                score_softmax_mass=p,
                                checkpoint_sha256=sha256(self.checkpoint),
                                voxel=v,
                                invalid=env.invalid,
                            )
                            save_json(path, value)
                        points.append(value)
                        print(
                            "validation",
                            entry["sequence"],
                            v,
                            (value["action"] or {}).get("layout", "reference"),
                            flush=True,
                        )
                    methods = dict(
                        Network=[r["final"] for r in points],
                        Root_only=[r["root"] for r in points],
                    )
                    comparison = dict(
                        entry=entry,
                        baseline=env.frame.base,
                        methods=methods,
                        points=points,
                        BD={k: curves(env.frame.base, v) for k, v in methods.items()},
                        new_Actual=env.actual_calls,
                    )
                    atomic_json(folder / "completed.json", comparison)
                    comparisons.append(comparison)
                finally:
                    env.close()
        totals = aggregate(comparisons)
        score = vector(totals)
        baseline = read_json(REFERENCE)["score"]
        keys = ("bits", "n0", "n1", "n2", "d1_psnr", "d2_psnr")
        roots_equal = 0
        for case in comparisons:
            saved = read_json(REFERENCE.parent / case["entry"]["id"] / "completed.json")
            for old, new in zip(
                saved["methods"]["Root_only"], case["methods"]["Root_only"]
            ):
                roots_equal += all(old[k] == new[k] for k in keys)
        invalid = sum(p["invalid"] for case in comparisons for p in case["points"])
        eligible = (
            roots_equal == 36
            and not invalid
            and score is not None
            and all(score[m] <= baseline[m] for m in baseline)
            and any(score[m] < baseline[m] for m in baseline)
        )
        result = dict(
            summary=totals,
            score=score,
            reference=baseline,
            adoption_eligible=eligible,
            root_equal_points=roots_equal,
            invalid_actions=invalid,
            checkpoint=str(self.checkpoint),
            checkpoint_sha256=sha256(self.checkpoint),
            validation_Actual=sum(x["new_Actual"] for x in comparisons),
            test_used=False,
            min_edit_voxel=min_edit_voxel,
        )
        atomic_json(output / "summary.json", result)
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compound", action="store_true")
    parser.add_argument("--root-anchor", action="store_true")
    parser.add_argument("--coarse-training", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--min-edit-voxel", type=float, default=0.0)
    parser.add_argument("--min-training-voxel", type=float, default=0.0)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--seed", type=int, default=938)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = Study(
        args.output,
        args.compound,
        args.seed,
        args.root_anchor,
        args.coarse_training,
        args.min_training_voxel,
        args.warm_start,
    )
    worker = worker_for(args.output / f"native_{time.time_ns()}")
    try:
        study.train(worker, args.updates)
        if not args.train_only:
            study.validate(worker, args.min_edit_voxel)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
