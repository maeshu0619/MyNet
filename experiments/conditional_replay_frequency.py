"""Prequential update-frequency ablation on unchanged, measured plan labels.

This replays detached regression inputs only. It performs no codec calls,
no on-policy update and no imitation. Future labels never train an earlier
prediction. It cannot establish closed-loop compression improvement.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.modules.conditional_plan_value import ConditionalPlanValue, ConditionalReplay


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    replay = torch.load(opt.recorded, map_location="cpu")["trainer"]["replay"]
    rows = sorted([item for pool in replay.recent for item in pool], key=lambda row: row[2]["step"])
    results = []
    for interval in (1, 3, 6):
        for seed in range(3):
            torch.manual_seed(seed)
            model = ConditionalPlanValue()
            model.requires_grad_(True)
            memory = ConditionalReplay()
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            errors = [[] for _ in range(6)]
            started = time.perf_counter()
            updates = 0
            for i, (features, target, identity) in enumerate(rows):
                with torch.no_grad():
                    prediction = model.components(features)
                c = identity["condition"]
                errors[c].append(float((prediction[:, :3].sum() - target[:, :3].sum()).abs()))
                memory.add(c, features, target, identity)
                if i == 0 or (i + 1) % interval == 0:
                    x, y = memory.batch(48)
                    state_target = torch.stack((y[:, :3].sum(1), y[:, 3], y[:, 4].clamp_min(0)), 1)
                    loss = F.smooth_l1_loss(model.components(x), y) + F.smooth_l1_loss(
                        model.state_value(x), state_target
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    optimizer.step()
                    updates += 1
            results.append(
                dict(
                    interval=interval,
                    seed=seed,
                    updates=updates,
                    prequential_mae=float(np.mean([v for group in errors for v in group])),
                    condition_mae=[float(np.mean(v)) for v in errors],
                    elapsed_seconds=time.perf_counter() - started,
                )
            )
    (opt.out / "summary.json").write_text(
        json.dumps(
            dict(
                recorded=str(opt.recorded),
                rows=len(rows),
                results=results,
                limitation="Recorded trajectory; not a closed-loop training ablation",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
