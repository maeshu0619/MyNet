"""旧replayで訓練分布と評価候補の差を切り分ける。"""

import argparse
import json
from pathlib import Path

import torch

from experiments.route9_stability.scoring import (
    assess,
    bank,
    calibrate,
    fit,
    prediction,
)


def profile(payload):
    base = bank(payload)
    history = {r["update"]: r for r in payload["history"]}
    local = []
    broad = []
    for row in base:
        step = history[row["step"]]
        choices = [r for r in step["actions"] if r["axes"] is not None]
        if len(choices) != len(row["y"]):
            raise ValueError("古いログの並びがreplayと不一致")
        indices = [
            i
            for i, r in enumerate(choices)
            if not step["roll_in"]
            and (
                r["family"] == "reference"
                or (r["family"] not in ("stop", "spread") and r["amount"] <= 8)
            )
        ]
        if indices:
            local.append(dict(row, x=row["x"][indices], y=row["y"][indices]))
        broad.append(row)
    frames = sorted({r["frame"] for r in broad})
    out = {}
    for name, src in (("full", broad), ("local", local)):
        data = []
        for k in range(3):
            held = set(frames[k::3])
            cal = set([f for f in frames if f not in held][::3])
            train = [r for r in src if r["frame"] not in (held | cal)]
            model = fit(train, "rank_full", epochs=30)
            validation = prediction(
                model, "rank_full", [r for r in local if r["frame"] in cal]
            )
            pred = prediction(
                model, "rank_full", [r for r in local if r["frame"] in held]
            )
            data.extend(assess(pred, calibrate(validation), details=True)[1])
        out[name] = dict(
            candidates=sum(len(r["y"]) for r in src),
            audited=len(data),
            accepted=sum(r["selected"] is not None for r in data),
            hits=sum(r["reward"] > 0 for r in data),
            errors=sum(r["reward"] < 0 for r in data),
            reward=sum(r["reward"] for r in data) / len(data),
            regret=sum(r["regret"] for r in data) / len(data),
            heldout=data,
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    s = profile(torch.load(a.checkpoint, map_location="cpu"))
    a.output.write_text(json.dumps(s, indent=2) + "\n")
    print({k: {m: t for m, t in d.items() if m != "heldout"} for k, d in s.items()})
