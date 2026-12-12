"""幅2.0で二つの学習済みPolicyを切り替え、既存の実streamで検証する。"""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import SOURCE, read_json
from utils.bdrate.io import sha256

from . import plan
from .evaluate import normalize
from .learner import save
from .study import Budget, Observations

NAME = "12_width_specialists"
FINE = "08_fine"
COARSE = "01_huber"
THRESHOLD = 2.0
FINE_PLUS = "11_fine_plus"
LOW_WIDTH_NAME = "13_fine_125"


def low_width(q):
    return 1.25 <= q < 1.5


def score(output, protocol, contract, group, low=False):
    records = (
        protocol["validation"]
        if group == "fixed"
        else [protocol["train"][i] for i in plan.DEVELOPMENT_FRAMES]
    )
    cases = []
    choices = []
    origin = output / "evaluation" / group
    tag = "low_width" if low else "specialists"
    name = LOW_WIDTH_NAME if low else NAME
    destination = output / "evaluation" / f"{group}_{tag}"
    destination.mkdir(parents=True, exist_ok=True)
    for record in records:
        key = record["entry"]["id"]
        src = origin / key
        env = Observations(
            output, record, SimpleNamespace(contract=contract), Budget(0)
        )
        try:
            env.prepare_baseline()
            points = [read_json(src / f"q_{q}.json") for q in record["entry"]["voxels"]]
            selected = []
            for p in points:
                q = p["v"]
                if low and low_width(q):
                    measured = (
                        output
                        / "evaluation"
                        / f"{group}_fine_plus"
                        / key
                        / f"q_{q}.json"
                    )
                    selected.append(read_json(measured)["results"][FINE_PLUS])
                else:
                    selected.append(p["results"][FINE if q < THRESHOLD else COARSE])
            choices.extend(selected)
            bd = curves(env.frame.base, [r["rd"] for r in selected])
            control = curves(env.frame.base, [r["root"] for r in points])
            cases.append(dict(frame=key, BD={"Network": bd, "Root_only": control}))
        finally:
            env.close()
    details = aggregate(cases)
    edited = [r for r in choices if r["action"]["amount"] or r["action"]["added"]]
    changed = [r for r in choices if not r["reference_plan"]]
    model = dict(
        score=vector(details),
        root=vector(details, "Root_only"),
        curves=details,
        per_frame=cases,
        chosen_amount=dict(Counter(r["action"]["amount"] for r in edited)),
        changed_points=len(changed),
        where_new=sum(r["action"]["new_locations"] for r in changed),
        where_restored=sum(r["action"]["restored_locations"] for r in changed),
        actual_first_union=0,
        edits_by_variant=dict(Counter(r["action"]["variant"] for r in changed)),
    )
    model["pchip"] = normalize(model)
    atomic_json(
        destination / "summary.json",
        dict(
            group=group,
            models={name: model},
            new_actual=0,
            distinct_nonroot=len(edited),
            reused_streams=len(choices),
            test_used=False,
        ),
    )
    return model


def combine(output, low=False):
    name = LOW_WIDTH_NAME if low else NAME
    folder = output / "training" / name
    folder.mkdir(parents=True, exist_ok=True)
    protocol = read_json(SOURCE / "protocol.json")
    contract = read_json(SOURCE / "native_contract.json")["contract"]
    children = {}
    for child in (FINE, COARSE, FINE_PLUS) if low else (FINE, COARSE):
        cp = output / "training" / child / "checkpoint.pth"
        state = torch.load(cp, map_location="cpu")
        if state["reference"] != plan.BASE_SHA:
            raise ValueError("参照checkpointの不一致")
        children[child] = state
    path = folder / "checkpoint.pth"
    if not path.exists():
        save(
            path,
            dict(
                reference=plan.BASE_SHA,
                specialists=children,
                threshold=THRESHOLD,
                fine=FINE,
                coarse=COARSE,
            ),
        )
    fixed = score(output, protocol, contract, "fixed", low)
    dev = score(output, protocol, contract, "development", low)
    unavailable = dict(rank=None, positive_prob=None)
    atomic_json(
        folder / "training.json",
        dict(
            trial=(name, "—", "width_heads", "fixed_width_split", 0.0),
            updates=0,
            train_states=0,
            measured=0,
            seconds=0.0,
            before=unavailable,
            after=unavailable,
            clipped=0,
            checkpoint=str(path),
            checkpoint_sha256=sha256(path),
        ),
    )
    print("SPECIALISTS", fixed["score"], dev["score"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--include-125", action="store_true")
    a = p.parse_args()
    combine(a.output, a.include_125)
