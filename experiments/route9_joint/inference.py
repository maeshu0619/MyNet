"""公開済み局所Policyから復号可能なstreamを1本生成する。"""
import argparse
import time
from pathlib import Path

import torch

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.fast_environment import FastEnvironment
from utils.bdrate.io import save_json, sha256
from .common import INITIAL, initialize, read_json, worker_for
from .value import ValuePolicy, initial_state, select_follow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-size", type=float, required=True)
    parser.add_argument("--peak", type=float, default=1023.0)
    args = parser.parse_args()
    release = read_json(args.release)
    checkpoint = Path(release["checkpoint"])
    if sha256(checkpoint) != release["checkpoint_sha256"]:
        raise ValueError("公開checkpointのhash不一致")
    reference, config, _ = initialize()
    saved = torch.load(checkpoint, map_location="cpu")
    if saved["reference_sha256"] != sha256(INITIAL):
        raise ValueError("基準checkpointのhash不一致")
    policy = ValuePolicy().eval().requires_grad_(False)
    policy.load_state_dict(saved["value"])

    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    meta = entry(args.input, "custom", args.input.parent.name, "inference", args.peak)
    meta["voxels"] = [args.voxel_size]
    record = dict(entry=meta, folder=str(args.output / "observations"), reuse=None)
    frame = Frame(record["folder"], meta, evaluate_quality=False)
    try:
        frame.inputs(args.voxel_size)
        preparation_calls = frame.calls
    finally:
        frame.close()
    worker = worker_for(args.output / "native")
    env = None
    try:
        env = FastEnvironment(args.output / "actual", record, worker, quality=False)
        root, done, audit = initial_state(env, reference, config, args.voxel_size)
        action, scores = None, []
        if not done:
            action, scores, _ = select_follow(
                policy,
                env,
                reference,
                config,
                saved["compound"],
                release.get("root_anchor", True),
                release["min_edit_voxel"],
            )
            env.transition(action)
        if env.invalid:
            raise ValueError("整数編集が実現できません")
        save_json(
            args.output / "result.json",
            dict(
                root_action=audit,
                follow=action,
                scores=scores,
                root=root,
                final=env.current,
                decoder_inputs=env.current["actual"]["streams"],
                Actual_calls=preparation_calls + env.actual_calls,
                preparation_Actual_calls=preparation_calls,
                fast_Actual_calls=env.actual_calls,
                seconds=time.perf_counter() - start,
                checkpoint_sha256=release["checkpoint_sha256"],
                quality_used_for_selection=False,
                Teacher_search=False,
            ),
        )
    finally:
        if env is not None:
            env.close()
        worker.close()


if __name__ == "__main__":
    main()
