"""採用済みのPolicyで一つの編集Planを選び、streamを保存する。"""
import argparse
import time
from pathlib import Path

import torch

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_joint.value import initial_state
from utils.bdrate.io import sha256

from .edits import Edits, active_width
from .combine import FINE_PLUS, low_width
from .learner import Ranker, select
from .study import system


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voxel-size", type=float, required=True)
    p.add_argument("--peak", type=float, default=1023.0)
    a = p.parse_args()
    manifest = read_json(a.release)
    path = Path(manifest["checkpoint"])
    if sha256(path) != manifest["checkpoint_sha256"]:
        raise ValueError("公開checkpointの検証に失敗")
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    root, config, old, _, _ = system(a.output)
    model = None
    if manifest["name"] != "Protected":
        ckpt = torch.load(path, map_location="cpu")
        if ckpt["reference"] != manifest["protected_checkpoint_sha256"]:
            raise ValueError("初期モデルのhashが一致しません")
        if "specialists" in ckpt:
            key = ckpt["fine"] if a.voxel_size < ckpt["threshold"] else ckpt["coarse"]
            if FINE_PLUS in ckpt["specialists"] and low_width(a.voxel_size):
                key = FINE_PLUS
            ckpt = ckpt["specialists"][key]
        model = Ranker().eval()
        model.load_state_dict(ckpt["model"])
        family, margin = ckpt["trial"][3:]
    meta = entry(a.input, "custom", a.input.parent.name, "inference", a.peak)
    meta["voxels"] = [a.voxel_size]
    record = dict(entry=meta, folder=str(a.output / "observations"), reuse=None)
    frame = Frame(record["folder"], meta, evaluate_quality=False)
    try:
        frame.inputs(a.voxel_size)
        observation_calls = frame.calls
    finally:
        frame.close()
    native = worker_for(a.output / "native")
    env = None
    try:
        env = FastEnvironment(a.output / "actual", record, native, quality=False)
        base, done, audit = initial_state(env, root, config, a.voxel_size)
        action = dict(family="Stop")
        detail = dict(scored=1)
        if not done and (
            a.voxel_size >= 2
            or (model is not None and active_width(family, a.voxel_size))
        ):
            edits = Edits(env, config["structural_budget"], old)
            if model is None:
                action = edits.anchor
            else:
                action, detail = select(model, edits, family, margin)
            env.transition(action)
        if env.invalid:
            raise ValueError("整数編集が実現できません")
        atomic_json(
            a.output / "result.json",
            dict(
                checkpoint_sha256=manifest["checkpoint_sha256"],
                root=base,
                root_action=audit,
                action=action,
                selection=detail,
                final=env.current,
                streams=env.current["actual"]["streams"],
                quality_used_for_selection=False,
                actual_calls=observation_calls + env.actual_calls,
                seconds=time.perf_counter() - start,
            ),
        )
    finally:
        if env is not None:
            env.close()
        native.close()


if __name__ == "__main__":
    main()
