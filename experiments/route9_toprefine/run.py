"""先行仮説を比較し、別の配置を追加実測して再検証する。"""
import argparse
from pathlib import Path

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json

from . import plan
from .actual import collect
from .evaluate import formal
from .model import TRIALS, run


def initial(output):
    if len(list((output / "bank").glob("*.json"))) != len(plan.TRAIN):
        raise ValueError("初期実測バンクが未完了")
    for trial in TRIALS:
        run(output, trial, plan.SHORT)
    formal(output, [r[0] for r in TRIALS])


def follow(output):
    candidates = [r for r in TRIALS if r[3]]
    inspected = [
        (r, read_json(output / "training" / r[0] / "fit.json")) for r in candidates
    ]
    # 学習から外した形状の選択Regretだけを使い、Validationを追加教師にしない。
    trial, fit = min(
        inspected, key=lambda pair: (pair[1]["heldout"]["regret"], pair[0][0])
    )
    parent = Path(fit["checkpoint"])
    atomic_json(
        output / "follow_plan.json",
        dict(
            parent=trial[0],
            active_checkpoint=str(parent),
            criterion="leave-one-shape actual selection regret",
            seed=trial[1],
            updates=73,
            extra_proposal="same X3 parent and same X0 count",
            actual_cap=plan.FOLLOW_LIMIT,
        ),
    )
    collect(output, True, parent)
    if len(list((output / "bank_follow").glob("*.json"))) != len(plan.FOLLOW):
        raise ValueError("追加実測バンクが未完了")
    new = ("follow_parent", *trial[1:], True)
    near = ("follow_boundary", trial[1], "local_rank", trial[3], True)
    for candidate in (new, near):
        run(output, candidate, 73, parent)
    replicate = ("top_existing_seed", 1171, "top", False)
    run(output, replicate, plan.SHORT)
    formal(output, [new[0], near[0], replicate[0]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("short", "follow"), required=True)
    a = parser.parse_args()
    (initial if a.stage == "short" else follow)(a.output)
