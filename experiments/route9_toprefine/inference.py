"""公開manifestに従い、一つの編集Planを採択してstreamを保存する。"""
import argparse
import time
from pathlib import Path

from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_joint.value import initial_state
from utils.bdrate.io import sha256

from .actual import system
from .candidates import CandidateSet
from .model import choose, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voxel-size", type=float, required=True)
    p.add_argument("--peak", type=float, default=1023.0)
    a = p.parse_args()
    selected = read_json(a.release)
    checkpoint = Path(selected["checkpoint"])
    if sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("公開checkpointのhash不一致")
    start = time.perf_counter()
    a.output.mkdir(parents=True, exist_ok=False)
    root, config, _, old, base = system(a.output)
    model, trial = load(checkpoint) if selected["adopted_new"] else (None, None)
    e = entry(a.input, "custom", a.input.parent.name, "inference", a.peak)
    e["voxels"] = [a.voxel_size]
    record = dict(entry=e, folder=str(a.output / "observations"), reuse=None)
    frame = Frame(record["folder"], e, evaluate_quality=False)
    try:
        frame.inputs(a.voxel_size)
        preparation = frame.calls
    finally:
        frame.close()
    native = worker_for(a.output / "native")
    env = None
    try:
        env = FastEnvironment(a.output / "actual", record, native, quality=False)
        root_result, done, audit = initial_state(env, root, config, a.voxel_size)
        action = {"family": "Stop"}
        count = {"type": "none", "scored": 1}
        if not done and a.voxel_size >= 1.25:
            choices = CandidateSet(env, config["structural_budget"], old, base)
            action = choices.anchor
            if model is not None and 1.25 <= a.voxel_size <= 1.75:
                action, count = choose(choices, model, *trial[3:])
            env.transition(action)
        if env.invalid:
            raise ValueError("整数格子で編集を実現できない")
        atomic_json(
            a.output / "result.json",
            dict(
                checkpoint_sha256=selected["checkpoint_sha256"],
                root=root_result,
                root_action=audit,
                action=action,
                selection=count,
                result=env.current,
                streams=env.current["actual"]["streams"],
                quality_used_for_selection=False,
                actual_calls=preparation + env.actual_calls,
                seconds=time.perf_counter() - start,
            ),
        )
    finally:
        if env is not None:
            env.close()
        native.close()


if __name__ == "__main__":
    main()
