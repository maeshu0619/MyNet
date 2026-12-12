"""量子化幅が差分特徴から消える仮説を、旧Actualの形状分割で確認する。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .scoring import assess, bank, calibrate, objective


def design(row, contextual):
    x = row["x"]
    if not contextual:
        return x
    q = math.log2(row["q"] / 2.0)
    return torch.cat((x, q * x, x.new_full((len(x), 1), q)), 1)


def fit(train, contextual, seed):
    torch.manual_seed(seed)
    dim = design(train[0], contextual).shape[1]
    net = nn.Sequential(nn.Linear(dim, 24), nn.SiLU(), nn.Linear(24, 2))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.05)
    for _ in range(36):
        for ids in torch.randperm(len(train)).split(16):
            loss = torch.stack(
                [
                    objective(
                        net(design(train[i], contextual)), train[i]["y"], "local_rank"
                    )
                    for i in ids
                ]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


@torch.no_grad()
def predict(net, batch, contextual):
    return [dict(r, prediction=net(design(r, contextual))) for r in batch]


def compare(rows, contextual):
    frames = sorted({r["frame"] for r in rows})
    out, raw = [], []
    for k in range(3):
        held = set(frames[k::3])
        cals = set([f for f in frames if f not in held][::3])
        train = [r for r in rows if r["frame"] not in held | cals]
        net = fit(train, contextual, 309)
        pred = predict(net, [r for r in rows if r["frame"] in held], contextual)
        offset = calibrate(
            predict(net, [r for r in rows if r["frame"] in cals], contextual)
        )
        out.extend(assess(pred, offset, details=True)[1])
        raw.extend(assess(pred, details=True)[1])

    def aggregate(records):
        return dict(
            accepts=sum(r["selected"] is not None for r in records),
            hits=sum(r["reward"] > 0 for r in records),
            errors=sum(r["reward"] < 0 for r in records),
            reward=float(np.mean([r["reward"] for r in records])),
            regret=float(np.mean([r["regret"] for r in records])),
        )

    return dict(raw=aggregate(raw), calibrated=aggregate(out), rows=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    rows = bank(torch.load(a.snapshot, map_location="cpu"))
    result = {
        s: compare(rows, flag)
        for flag, s in ((False, "only_delta"), (True, "width_and_interaction"))
    }
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print({s: {k: r[k] for k in ("raw", "calibrated")} for s, r in result.items()})
