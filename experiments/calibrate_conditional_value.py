"""CPU-only, cross-frame regression check using previously measured streams.

No codec/model training data is fabricated. Three seeds, matched sample count
and optimizer updates; within-frame/condition action ranking is scored apart
from cross-frame correlation. This is a small calibration, not a BD result.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.modules.conditional_plan_value import ConditionalPlanValue
from models.utils.loss.surrogate import _CompressionSurrogateNet


def metrics(prediction, target, identities):
    actual = target[:, :3].sum(1)
    total = prediction[:, :3].sum(1) if prediction.shape[1] > 1 else prediction[:, 0]

    def score(a, b):
        return dict(
            mae=float(np.abs(a - b).mean()),
            correlation=float(np.corrcoef(a, b)[0, 1])
            if a.std() > 1e-9 and b.std() > 1e-9 and len(a) > 2
            else None,
            sign_accuracy=float(((a < 0) == (b < 0)).mean()),
            target_negative_count=int((b < 0).sum()),
            samples=len(b),
        )

    result = score(total, actual)
    result["conditions"] = {}
    for condition in sorted({(r["ae"], r["sr"]) for r in identities}):
        indices = [i for i, r in enumerate(identities) if (r["ae"], r["sr"]) == condition]
        result["conditions"][str(condition)] = score(total[indices], actual[indices])
    pairs = []
    for i, j in itertools.combinations(range(len(identities)), 2):
        a, b = identities[i], identities[j]
        if (a["frame"], a["ae"], a["sr"]) != (b["frame"], b["ae"], b["sr"]):
            continue
        if abs(actual[i] - actual[j]) < 1e-10:
            continue
        pairs.append(bool((total[i] - total[j]) * (actual[i] - actual[j]) > 0))
    result["matched_ranking_accuracy"] = float(np.mean(pairs)) if pairs else None
    result["matched_pairs"] = len(pairs)
    if prediction.shape[1] > 1:
        result["component_mae"] = np.abs(prediction - target).mean(0).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=300)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    with np.load(opt.samples, allow_pickle=False) as data:
        features = {k: torch.tensor(data[k], dtype=torch.float32) for k in ("paired", "legacy")}
        target = torch.tensor(data["targets"], dtype=torch.float32)
        identities = json.loads(str(data["identities"]))
    frames = sorted({r["frame"] for r in identities})
    if len(frames) < 2:
        raise ValueError("At least two independent frames required")
    train = torch.tensor([i for i, r in enumerate(identities) if r["frame"] == frames[0]])
    hold = torch.tensor([i for i, r in enumerate(identities) if r["frame"] != frames[0]])
    results = []
    for name, lr, batch in [
        ("legacy", 3e-4, 48),
        ("paired", 1e-4, 12),
        ("paired", 3e-4, 12),
        ("paired", 3e-4, 48),
        ("paired", 1e-3, 48),
    ]:
        for seed in range(3):
            torch.manual_seed(seed)
            rng = np.random.RandomState(seed)
            model = (
                ConditionalPlanValue()
                if name == "paired"
                else _CompressionSurrogateNet(features[name].shape[1], 128, pred_clip=0)
            )
            model.requires_grad_(True)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            x = features[name]
            for update in range(opt.updates):
                indices = train[rng.randint(len(train), size=batch)]
                predicted = model.components(x[indices]) if name == "paired" else model(x[indices])
                y = (
                    target[indices]
                    if name == "paired"
                    else target[indices, :3].sum(1, keepdim=True)
                )
                loss = F.smooth_l1_loss(predicted, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
            with torch.no_grad():
                prediction = (model.components(x) if name == "paired" else model(x)).numpy()
            row = dict(
                schema=name,
                lr=lr,
                batch=batch,
                seed=seed,
                updates=opt.updates,
                train=metrics(
                    prediction[train], target[train].numpy(), [identities[i] for i in train]
                ),
                cross_frame=metrics(
                    prediction[hold], target[hold].numpy(), [identities[i] for i in hold]
                ),
            )
            results.append(row)
            with (opt.out / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
    (opt.out / "summary.json").write_text(
        json.dumps(
            dict(
                samples=str(opt.samples),
                train_frame=frames[0],
                calibration_frames=frames[1:],
                results=results,
                limitations="Finite randomly edited training frames; not final held-out validation or network performance",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
