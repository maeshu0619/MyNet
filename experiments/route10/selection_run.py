"""Controlled Actual comparisons for the completed-plan selector."""

import copy
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from utils.bdrate.io import sha256

from . import plan_run
from .plan_policy import measured_losses


SCHEMA = "route10-plan-selection-v1"


def add_arguments(parser):
    parser.add_argument(
        "--selection", choices=("baseline", "actor", "scorer", "joint"),
        default="joint",
    )
    parser.add_argument(
        "--controlled-collection", action="store_true",
        help="Use the same initial actor to collect Actual labels in all ablations.",
    )
    parser.add_argument(
        "--selection-replay", type=Path,
        help="Import measured training labels from a matching original Plan checkpoint.",
    )
    parser.add_argument(
        "--selection-start", type=Path,
        help="Start from verified original Plan weights with a new optimizer and schedule.",
    )


def configuration(args):
    if args.objective != "plan_pair":
        raise ValueError("The selection comparison requires --objective plan_pair")
    if args.selection_replay and args.experience_run:
        raise ValueError("Specify only one source of measured replay labels")
    result = dict(selection=args.selection, controlled_collection=args.controlled_collection)
    if args.selection_start:
        source = args.selection_start.resolve()
        result.update(selection_start=str(source), selection_start_sha=sha256(source))
    if args.selection_replay:
        source = args.selection_replay.resolve()
        result.update(
            selection_replay=str(source),
            selection_replay_sha=sha256(source),
            selection_replay_split_sha=sha256(source.parent / "split.json"),
        )
    return result


def initialize_model(model, cfg):
    if not cfg.get("selection_start"):
        return
    path = Path(cfg["selection_start"])
    if sha256(path) != cfg["selection_start_sha"]:
        raise ValueError("Starting checkpoint differs from the verified source")
    saved = torch.load(path, map_location="cpu")
    source = saved["config"]
    if source.get("schema") != plan_run.SCHEMA or any(
        source.get(k) != cfg.get(k) for k in ("exact_rate", "reference_gain")
    ):
        raise ValueError("Starting checkpoint uses a different Plan model contract")
    model.load_state_dict(saved["model"])


def collection_actor(model, cfg):
    if cfg["controlled_collection"]:
        return copy.deepcopy(model.actor).eval().requires_grad_(False)
    return None


def load_replay(corpus, cfg):
    if not cfg.get("selection_replay"):
        return {}
    path = Path(cfg["selection_replay"])
    if (
        sha256(path) != cfg["selection_replay_sha"]
        or sha256(path.parent / "split.json") != cfg["selection_replay_split_sha"]
        or sha256(corpus.root / "split.json") != cfg["selection_replay_split_sha"]
    ):
        raise ValueError("Replay checkpoint or split differs from the verified source")
    saved = torch.load(path, map_location="cpu")
    source = saved["config"]
    keys = ("seed", "pool", "standalone", "exact_rate", "reference_gain", "backend")
    if (
        source.get("schema") != plan_run.SCHEMA
        or any(source.get(k) != cfg.get(k) for k in keys)
        or not set(source["widths"]).issubset(cfg["widths"])
    ):
        raise ValueError("Replay must use the same Plan bank and measurement contract")
    records = json.loads((corpus.root / "split.json").read_text())["train"]
    allowed = {f"{n}/{q}" for n in records for q in cfg["widths"]}
    if not saved["archive"].keys() <= allowed:
        raise ValueError("Replay can only contain training states")
    return saved["archive"]


def proposal_loss(logits, reward):
    """Contrast up to two best improving edits with the edits occupying their slots."""
    edits = torch.arange(1, len(reward), device=reward.device)
    winners = edits[reward[1:] > 1e-6]
    winners = winners[reward[winners].argsort(descending=True)[:2]]
    # Keep never consumes one of the two proposal slots.
    rivals = edits[logits.detach()[1:].argsort(descending=True)[:2]]
    regret = reward[winners, None] - reward[rivals]
    mask = regret > 1e-6
    weights = regret[mask].sqrt()
    delta = (logits[rivals] - logits[winners, None])[mask]
    return (weights * F.softplus(delta)).sum() / weights.sum().clamp_min(1e-6)


def acceptance_loss(quality, target):
    """Fit the two axes and emphasize errors that would pass the Keep gate."""
    actual = target.min(dim=1).values
    predicted = quality.min(dim=1).values
    wrong = ((predicted.detach() > 0) != (actual > 0)).to(quality.dtype)
    weights = 1 + wrong[1:]
    residual = F.smooth_l1_loss(quality[1:], target[1:], reduction="none").mean(dim=1)
    regression = (weights * residual).sum() / weights.sum()
    order = actual[:, None] - actual
    pairs = (order > 1e-6) & (
        (actual[:, None] > 0)
        & ((predicted.detach() > 0) | (torch.arange(len(actual), device=actual.device) == 0))[None, :]
    )
    gaps = order[pairs].clamp(max=1)
    errors = (predicted - predicted[:, None] + order.clamp(max=0.25))[pairs]
    ranking = (gaps * F.relu(errors)).sum() / gaps.sum().clamp_min(1e-6)
    return regression + ranking


def loss(model, rows, cfg):
    rank, pred = measured_losses(model, rows, cfg["objective"])
    if cfg["selection"] == "baseline":
        return rank, pred
    features = torch.tensor([row["x"] for row in rows], dtype=torch.float32)
    target = features.new_tensor([row["gain"] for row in rows])
    rates = features.new_tensor([row.get("rate", 0.0) for row in rows])
    logits, quality = model(features, rates)
    if cfg["selection"] in ("actor", "joint"):
        rank = rank + proposal_loss(logits, target.min(dim=1).values)
    if cfg["selection"] in ("scorer", "joint"):
        pred = pred + acceptance_loss(quality, target)
    return rank, pred


if __name__ == "__main__":
    plan_run.main(sys.argv[1:], selection=sys.modules[__name__])
