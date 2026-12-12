"""同じ訓練形状でScaling・Root・構造編集の組合せを測定する。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.route4_frozen_rd.common import canonical, compose
from experiments.route9.array_ops import unique_rows
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.feature_cache import structural_context
from experiments.route9.sampling import choose
from experiments.route9_refine.rollout import choose as choose_follow
from models.route6.model import DEFAULT_CHECKPOINT, configuration, forward, load_model
from models.route7.features import context_features
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from models.utils.pointcloud.autonomous_context_proposals import canonical_voxel_sha
from utils.bdrate.io import read_vertices, save_json, sha256
from .common import SETTINGS, initialize, read_json, worker_for
from .diagnose import quality_delta
from .scaling import ScaledInputs
from .value import ValuePolicy, candidates, initial_state


def legacy_context(path, baseline, grid):
    raw = baseline["actual"]
    with np.load(raw["native_context"]) as data:
        coords = data["coords"]
        # Nativeの2値CDFと同じ16bit丸めで、旧42.pthが使う確率質量へ写す。
        p = data["probability"].astype(np.float32)
    mass = (65535.0 - np.rint((1.0 - p) * np.float32(65534.0))) / 65536.0
    cells = unique_rows(grid // 4)
    ordered_x2 = unique_rows(np.load(raw["low"])[:, 1:])
    if not np.array_equal(cells, ordered_x2):
        raise ValueError("SOPA観測の座標系がX2と一致しません")
    occupied = RowIndex(cells).find(coords) >= 0
    if int(occupied.sum()) != len(cells):
        raise ValueError("SOPA観測の占有symbolがX2と不一致")
    metadata = dict(
        schema="native_cdf_context_v1",
        input_voxel_sha256=canonical_voxel_sha(grid),
        scale=4,
        codec_fingerprint=baseline["native_contract"],
    )
    np.savez_compressed(
        path,
        coords=coords,
        probability=mass,
        occupied=occupied,
        metadata=json.dumps(metadata, sort_keys=True),
    )
    return path


class ScaledRoot:
    def __init__(self, output):
        self.output = output
        self.model = None

    def prepare(self, inputs, index):
        env = inputs.env
        if inputs.alphas[index] == 1.0:
            env.prepare(inputs.nominal)
            return
        baseline = inputs.encode(index)
        env.v = inputs.nominal * inputs.alphas[index]
        env.grid = inputs.grids[index]
        from experiments.route9.fast_environment import digest

        env.grid_key = digest(env.grid)
        self.output.mkdir(parents=True, exist_ok=True)
        context_path = legacy_context(
            self.output / (env.grid_key + ".npz"), baseline, env.grid
        )
        if self.model is None:
            args = configuration(self.output, "cpu")
            args.route6_allow_adjust = True
            args._global_train_step = 0
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                self.model = load_model(DEFAULT_CHECKPOINT, args, legacy=True)
            self.model.requires_grad_(False)
        ordered, debug, _ = forward(
            self.model, env.grid, baseline["grid"], context_path, env.v, False
        )
        edits = debug["single_plan_shadow_teacher"]["candidates"]
        original, _ = compose(env.grid, edits)
        if not np.array_equal(canonical(ordered), canonical(original)):
            raise ValueError("実効格子における凍結42.pthのPlan再現が不一致")
        env.pruned, _ = compose(env.grid, edits, 1.0, ("Prune",))
        env.prune_key = digest(env.pruned)
        prune = env.encode(env.pruned)
        n0, n1, n2 = [prune[key] for key in ("n0", "n1", "n2")]
        low, logits = [prune["actual"][key] for key in ("low", "logits")]
        cells = unique_rows(env.pruned // 4)
        with np.load(logits) as data:
            context = context_features(
                np.load(low), n0, n1, env.v, env.grid, data["logits"]
            )
        context[0] = np.log(env.v / env.entry["nearest_median"])
        inp = dict(
            context=context,
            low=low,
            logits=logits,
            n0=n0,
            n1=n1,
            n2=n2,
            baseline=baseline,
            prune=prune,
        )
        inp["context"] = structural_context(inp, cells, n0, n1, logits, len(env.grid))
        with np.load(baseline["actual"]["native_context"]) as data:
            env.native = dict(
                zip(map(tuple, data["coords"]), map(float, data["probability"]))
            )
        env.initial = env.inp = inp
        env.current, env.points = baseline, env.grid
        env.invalid, env.last_operations, env.before_reward = False, {}, 0.0


def experiment(output, diagnosis, checkpoint, reuse_root=None):
    output.mkdir(parents=True, exist_ok=True)
    reference, config, protocol = initialize()
    records = {r["entry"]["id"]: r for r in protocol["train"]}
    selector = None
    if checkpoint:
        selector = ValuePolicy()
        selector.load_state_dict(torch.load(checkpoint, map_location="cpu")["value"])
        selector.eval()
    if reuse_root is not None and selector is None:
        raise ValueError("保存済みRoot再利用には後続Policyが必要です")
    worker = worker_for(output / f"native_{time.time_ns()}")
    scaled_root = ScaledRoot(output / "frozen42")
    try:
        for case in read_json(diagnosis):
            key, q = case["frame"], case["voxel"]
            if (output / (key + ".json")).exists():
                continue
            env = FastEnvironment(output / key, records[key], worker)
            try:
                env.prepare(q)
                inputs = ScaledInputs(env, q)
                # 予備実験で両指標を改善した倍率だけを同じ訓練フレームで再確認する。
                options = [
                    x
                    for x in case["scale"]
                    if x["alpha"] != 1
                    and all(v is not None and v < 0 for v in x["delta"].values())
                ]
                if not options:
                    continue
                chosen = min(options, key=lambda x: max(x["delta"].values()))
                index = inputs.alphas.index(chosen["alpha"])
                if reuse_root is not None:
                    previous = read_json(reuse_root / (key + ".json"))
                    if previous["alpha"] != chosen["alpha"]:
                        raise ValueError("対照と実効量子化幅が一致しません")
                    row = previous["root"]
                    env.v = row["voxel_size"]
                    env.grid = inputs.grids[index]
                    env.points = read_vertices(row["grid"])[0].astype(np.int64)
                    env.initial = dict(
                        env.initial,
                        baseline=chosen["row"],
                        context=env.initial["context"].copy(),
                    )
                    env.initial["context"][0] = np.log(
                        env.v / env.entry["nearest_median"]
                    )
                    env.current = row
                    env.refresh()
                    rows, x = candidates(
                        env, reference, config, compound=True, root_anchor=True
                    )
                    with torch.no_grad():
                        follow = rows[int(selector.scores(x).argmax())]
                    after, _ = env.transition(follow)
                    result = dict(
                        previous,
                        full=after,
                        follow=follow,
                        follow_delta=quality_delta(env.frame.base, row, after),
                        full_delta=quality_delta(
                            env.frame.base, previous["reference"], after
                        ),
                        follow_checkpoint_sha256=sha256(checkpoint),
                        new_Actual=env.actual_calls,
                    )
                    save_json(output / (key + ".json"), result)
                    print(
                        "joint learned follow",
                        key,
                        result["follow_delta"],
                        result["full_delta"],
                        flush=True,
                    )
                    continue
                anchor, done, _ = initial_state(env, reference, config, q)
                if not done:
                    action, _, _ = choose_follow(
                        reference,
                        env,
                        1,
                        config,
                        SETTINGS,
                        config["structural_budget"],
                        True,
                    )
                    nominal_full, _ = env.transition(action)
                else:
                    nominal_full = anchor
                with torch.no_grad():
                    scaled_root.prepare(inputs, index)
                    action, _, _ = choose(
                        reference,
                        env,
                        0,
                        config,
                        SETTINGS,
                        config["structural_budget"],
                        True,
                    )
                row, done = env.transition(action, root=True)
                after = row
                follow = None
                if not done:
                    if selector is None:
                        with torch.no_grad():
                            follow, _, _ = choose_follow(
                                reference,
                                env,
                                1,
                                config,
                                SETTINGS,
                                config["structural_budget"],
                                True,
                            )
                    else:
                        rows, x = candidates(
                            env, reference, config, compound=True, root_anchor=True
                        )
                        with torch.no_grad():
                            follow = rows[int(selector.scores(x).argmax())]
                    after, _ = env.transition(follow)
                result = dict(
                    frame=key,
                    voxel=q,
                    alpha=chosen["alpha"],
                    reference=nominal_full,
                    root=row,
                    full=after,
                    follow=follow,
                    scale_only=chosen["row"],
                    root_delta=quality_delta(env.frame.base, anchor, row),
                    full_delta=quality_delta(env.frame.base, nominal_full, after),
                    new_Actual=env.actual_calls,
                    base_checkpoint_sha256=sha256(DEFAULT_CHECKPOINT),
                )
                save_json(output / (key + ".json"), result)
                print(
                    "joint",
                    key,
                    chosen["alpha"],
                    result["root_delta"],
                    result["full_delta"],
                    flush=True,
                )
            finally:
                env.close()
    finally:
        worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--follow-checkpoint", type=Path)
    parser.add_argument("--reuse-root", type=Path)
    args = parser.parse_args()
    experiment(args.output, args.diagnosis, args.follow_checkpoint, args.reuse_root)
