"""Compare actor and scorer checkpoints on the same already-measured candidates."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .data import SOURCE, State
from .plan_policy import PlanNet, choose, measured_losses
from .plan_run import PlanCorpus


def available_mean(values):
    known = [x for x in values if x is not None]
    return mean(known) if known else None


def fixed_states(run, cfg):
    split = json.loads((run / "split.json").read_text())["internal"]
    for path in sorted((run / "probe_bank").glob("*/*/actual.json")):
        name, width = path.parent.parent.name, path.parent.name
        base = json.loads((SOURCE / "baselines" / name / width / "baseline.json").read_text())
        state = State(name, split[name], float(width), base, (), cfg["seed"])
        bank = PlanCorpus.bank(None, state, cfg["pool"] == "expanded", cfg["standalone"])
        actual = json.loads(path.read_text())
        expected = json.loads((path.parent / "candidates.json").read_text())
        plans = [bank[row["id"]] for row in actual]
        if [p.row() for p in plans] != expected:
            raise ValueError(f"Candidate bank differs from the measured bank: {path}")
        rows = [
            dict(
                x=plan.vector,
                gain=row["gain"],
                rate=float(100 * np.log(row["bits"] / state.anchor["bits"])),
                id=row["id"],
            )
            for plan, row in zip(plans, actual)
        ]
        yield f"{name}/{width}", rows, plans


def measures(model, label, rows, plans=None):
    y = np.array([r["gain"] if r["gain"] is not None else [np.nan] * 2 for r in rows])
    reward = y.min(axis=1)
    rates = [r.get("rate", 0.0) for r in rows]
    fixed_probe = plans is not None
    if plans is None:
        from types import SimpleNamespace

        plans = [SimpleNamespace(vector=row["x"]) for row in rows]
    with torch.no_grad():
        selected, top, prediction = choose(model, plans, lambda _: rates)
        rank, regression = measured_losses(
            model, [r for r in rows if r["gain"] is not None], "plan_pair"
        )
    good = set(np.flatnonzero(reward > 1e-6))
    finalists = good.intersection(top)
    prediction = np.asarray(prediction, dtype=float)
    valid_edits = np.isfinite(reward) & (np.arange(len(rows)) > 0)
    mae = (np.abs(prediction[valid_edits] - y[valid_edits]).mean(axis=0).tolist()
           if valid_edits.any() else [None, None])
    accuracy = []
    for axis in range(2):
        correct = y[:, axis, None] - y[:, axis] > 1e-6
        order = prediction[:, axis, None] - prediction[:, axis]
        accuracy.append(float((order[correct] > 0).mean()) if correct.any() else None)
    result = dict(
        state=label, count=len(rows), positives=len(good),
        selected=rows[selected].get("id", selected),
        top2=[rows[i].get("id", i) for i in top],
        positive_top2=[rows[i].get("id", i) for i in sorted(finalists)],
        best=float(np.nanmax(reward)), oracle_top2=float(np.nanmax(reward[[0, *top]])),
        gain=float(reward[selected]) if np.isfinite(reward[selected]) else None,
        regret=float(np.nanmax(reward) - reward[selected]) if np.isfinite(reward[selected]) else None,
        selected_improved=selected in good,
        false_accept=bool(selected and np.isfinite(reward[selected]) and reward[selected] < -1e-6),
        missed=bool(good and selected not in good), mae=mae,
        ordering_accuracy=accuracy, fixed_rank=float(rank), fixed_regression=float(regression),
    )
    if fixed_probe:
        result["predictions"] = [
            dict(id=row["id"], actual=row["gain"], estimate=p, rate=rate)
            for row, p, rate in zip(rows, prediction.tolist(), rates)
        ]
    return result


def summary(rows, reference):
    return dict(
        regret=available_mean(r["regret"] for r in rows),
        proposal_regret=mean(r["best"] - r["oracle_top2"] for r in rows),
        acceptance_regret=available_mean(
            r["oracle_top2"] - r["gain"] if r["gain"] is not None else None for r in rows
        ),
        gain=available_mean(r["gain"] for r in rows),
        coverage=sum(len(r["positive_top2"]) for r in rows) / max(1, sum(r["positives"] for r in rows)),
        retained=sum(len(set(r["top2"]).intersection(b["positive_top2"])) for r, b in zip(rows, reference))
        / max(1, sum(len(b["positive_top2"]) for b in reference)),
        positive=sum(r["selected_improved"] for r in rows),
        false_accept=sum(r["false_accept"] for r in rows),
        missed=sum(r["missed"] for r in rows),
        mae=[available_mean(r["mae"][m] for r in rows) for m in range(2)],
        order=[available_mean(r["ordering_accuracy"][m] for r in rows) for m in range(2)],
        fixed_rank=mean(r["fixed_rank"] for r in rows),
        fixed_regression=mean(r["fixed_regression"] for r in rows),
        states=rows,
    )


def distribution(archive):
    result = {}
    for label, bank in sorted(archive.items()):
        reward = np.asarray([min(r["gain"]) for r in bank.values()])
        gaps = reward[:, None] - reward
        weights = np.maximum(gaps, 0)
        top = np.argsort(-reward)[:2]
        result[label] = dict(
            count=len(reward), positive=int((reward > 0).sum()),
            minimum=float(reward.min()), maximum=float(reward.max()),
            winning_top2_pair_weight=float(weights[top].sum() / weights.sum())
            if weights.any() else None,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagonal", action="store_true")
    args = parser.parse_args()
    saved = [torch.load(f, map_location="cpu") for f in args.checkpoint]
    cfg = saved[0]["config"]
    fields = ("pool", "seed", "standalone", "exact_rate", "reference_gain", "widths")
    if not cfg["exact_rate"] or not all(
        all(s["config"][key] == cfg[key] for key in fields) for s in saved
    ):
        raise ValueError("Checkpoint candidate banks and model formats must match")
    torch.set_num_threads(2)
    model = PlanNet(exact_rate=True, reference_gain=cfg["reference_gain"])
    held_out = list(fixed_states(args.source, cfg))
    archive = max(saved, key=lambda s: len(s["archive"]))["archive"]
    training = [[name, [dict(r, id=i) for i, r in state.items()], None]
                for name, state in sorted(archive.items())]
    result = dict(checkpoints=[str(p) for p in args.checkpoint],
                  steps=[len(s["history"]) for s in saved],
                  distribution=[distribution(s["archive"]) for s in saved],
                  held_out={}, training={})
    for label, states in (("held_out", held_out), ("training", training)):
        model.load_state_dict(saved[0]["model"])
        reference = [measures(model, *row) for row in states]
        grid = range(len(saved))
        combinations = zip(grid, grid) if args.diagonal else itertools.product(grid, repeat=2)
        for a, b in combinations:
            weights = dict(saved[b]["model"])
            weights.update({k: v for k, v in saved[a]["model"].items() if k.startswith("actor.")})
            model.load_state_dict(weights)
            result[label][f"{a}/{b}"] = summary([measures(model, *row) for row in states], reference)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
