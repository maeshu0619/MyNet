"""Actor試験checkpointを正式4×9点で測定し、既存の選定は保持する。"""

import argparse
import os
from pathlib import Path

import torch

from experiments.route9_integrated.monitor import Monitor
from experiments.route9_integrated.release import (
    pin_checkpoint,
    protect,
    validate,
    validation_lock,
)
from experiments.route9_joint.common import read_json
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import locate, lock
from experiments.route9.run import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--validation-budget", type=int, default=500)
    a = p.parse_args()
    a.run = a.run.resolve()
    source = locate(a.run, a.checkpoint)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with validation_lock(a.run):
        f = Foundation(a.run)
        protect(a.run, f)
        selected = a.run / "selected.json"
        if not selected.exists():
            atomic_json(
                selected, read_json(a.run / "protected/selector_reference.json")
            )
        p = pin_checkpoint(a.run, source)
        result = validate(a.run, p, f, a.validation_budget)
        print("VALIDATION", result, flush=True)
    try:
        with lock(a.run):
            h = torch.load(a.run / "last.pth", map_location="cpu")["history"]
            Monitor(a.run).render(h, True)
    except BlockingIOError:
        # 学習側が次のStepで図を更新する。
        pass


if __name__ == "__main__":
    main()
