"""同一候補集合で直接回帰と物理rate・品質差の分解を比較する。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from experiments.route9_online.run import lock
from experiments.route9_precision.learner import save
from experiments.route9_stability.scoring import features as legacy_features
from experiments.route9_stability.scoring import net as legacy_net
from utils.bdrate.io import sha256

from .candidates import WIDTH_BASE, WIDTH_LOCAL

MARGIN = 0.04
CALIBRATIONS = ("split", "cross_fit")
MODES = (
    "direct",
    "direct_local",
    "split",
    "split_local",
    "direct_linear",
    "split_local_linear",
    "residual_linear",
    "residual_local_linear",
)


def data(run):
    items = []
    for p in sorted((run / "bank").glob("*.json")):
        r = read_json(p)
        known = [x for x in r["samples"] if x["y"] is not None]
        if known:
            items.append(
                dict(
                    frame=r["frame"],
                    q=r["q"],
                    samples=known,
                    invalid=len(r["samples"]) - len(known),
                    x=torch.tensor([s["x"] for s in known], dtype=torch.float32),
                    y=torch.tensor([s["y"] for s in known], dtype=torch.float32),
                    rate=torch.tensor([s["rate"] for s in known], dtype=torch.float32),
                )
            )
    return items


def bank_signature(run):
    return {p.name: sha256(p) for p in sorted((run / "bank").glob("*.json"))}


def matched_prior(run, actor):
    checkpoint = Path(actor["checkpoint"])
    if sha256(checkpoint) != actor["sha256"]:
        raise ValueError(f"候補bank {run} の凍結checkpointが変化")
    p = torch.load(checkpoint, map_location="cpu")
    if p["config"]["scorer"] == "rank_basic":
        raise ValueError("残差学習には構造特徴付きの従来採点器が必要")
    return p["value"]


class Head(nn.Module):
    def __init__(self, spec, prior=None):
        super().__init__()
        self.spec = spec
        self.factor = spec.startswith("split")
        self.prior = None
        if spec.startswith("residual"):
            self.prior = legacy_net("rank_full").requires_grad_(False).eval()
            if prior is not None:
                self.prior.load_state_dict(prior)
        self.width = WIDTH_BASE + (WIDTH_LOCAL if "_local" in spec else 0)
        self.register_buffer("scale", torch.ones(self.width))
        output = 3 if self.factor else 2
        self.model = (
            nn.Sequential(nn.Linear(self.width, output))
            if spec.endswith("_linear")
            else nn.Sequential(
                nn.Linear(self.width, 16), nn.SiLU(), nn.Linear(16, output)
            )
        )
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    def forward(self, x):
        k = self.model((x[:, : self.width] / self.scale).clamp(-8, 8))
        if self.prior is not None:
            k = k + self.prior.model(x[:, :WIDTH_BASE])
        if not self.factor:
            return k, None
        return k[:, 1:] + k[:, :1], k


def loss(model, row):
    prediction, factor = model(row["x"])
    y = row["y"]
    # 各条件は同じ重み。絶対値の大きい負例はHuberで扱う。
    weight = 1 + (y.amax(1) < -MARGIN).float()
    per = F.smooth_l1_loss(prediction, y, beta=0.08, reduction="none").mean(1)
    main = (per * weight).mean()
    if factor is not None:
        rate = row["rate"][:, None]
        labels = torch.cat((rate, y - rate), dim=1)
        main = main + 0.4 * F.smooth_l1_loss(factor, labels, beta=0.08)
    # anchorを入れて、候補の順位と保持する境界の両方を学習する。
    actual = torch.cat((-y.amax(1), y.new_zeros(1)))
    estimate = torch.cat((-prediction.amax(1), prediction.new_zeros(1)))
    diffs = actual[:, None] - actual[None, :]
    chosen = (diffs > 0.015) & ((actual[:, None] >= 0) | (actual[None, :] >= 0))
    if chosen.any():
        wrong = (estimate[None, :] - estimate[:, None])[chosen]
        main = (
            main
            + 0.20 * (F.softplus(wrong / 0.07) * diffs[chosen].clamp(max=0.25)).mean()
        )
    return main


def fit(rows, spec, seed=309, updates=64, previous=None, prior=None):
    if spec.startswith("residual") and previous is None and prior is None:
        raise ValueError("残差学習には凍結する従来採点器が必要")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Head(spec, prior)
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.02)
        history = []
        if previous is None:
            x = torch.cat([r["x"][:, : model.width] for r in rows])
            model.scale.copy_(x.square().mean(0).sqrt().clamp_min(0.015))
        else:
            model.load_state_dict(previous["model"])
            optimizer.load_state_dict(previous["optimizer"])
            torch.set_rng_state(previous["rng"])
            history = previous["history"].copy()
        for t in range(len(history), updates):
            batch = torch.randperm(len(rows))[: min(8, len(rows))]
            value = torch.stack([loss(model, rows[int(i)]) for i in batch]).mean()
            optimizer.zero_grad()
            value.backward()
            norm = float(
                torch.nn.utils.clip_grad_norm_(parameters, 2.0, error_if_nonfinite=True)
            )
            optimizer.step()
            history.append(
                dict(update=t + 1, loss=float(value.detach()), gradient=norm)
            )
        payload = dict(
            spec=spec,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            rng=torch.get_rng_state(),
            history=history,
        )
    return model.eval(), payload


@torch.no_grad()
def predict(model, rows):
    return [dict(r, p=model(r["x"])[0]) for r in rows]


def calibrate(rows):
    if not rows:
        return [0.0, 0.0]
    residual = []
    for r in rows:
        k = int(r["p"].amax(1).argmin())
        residual.append((r["y"][k] - r["p"][k]).tolist())
    # 訓練に使わなかった形状だけで、過大評価の残差を測る。
    return np.quantile(residual, 0.65, axis=0).clip(min=0).tolist()


def audit(rows, offsets=(0.0, 0.0), margin=MARGIN):
    out = []
    for r in rows:
        p, y = r["p"], r["y"]
        gain = -y.amax(1)
        raw = -p.amax(1)
        safe = -(p + p.new_tensor(offsets)).amax(1)
        k = int(safe.argmax())
        take = k if float(safe[k]) > margin else None
        best = max(0.0, float(gain.max()))
        reward = float(gain[k]) if take is not None else 0.0
        out.append(
            dict(
                frame=r["frame"],
                q=r["q"],
                margin=margin,
                offsets=list(offsets),
                take=take,
                raw_rank=int(raw.argmax()),
                risk_rank=k,
                reward=reward,
                oracle=best,
                possible_over_margin=best > margin,
                regret=best - reward,
                predicted=p.tolist(),
                actual=y.tolist(),
                rate=r["rate"].tolist(),
                candidates=[s["identity"] for s in r["samples"]],
                pair_errors=(p - y).abs().tolist(),
                invalid=r["invalid"],
            )
        )
    return out


def summary(rows):
    return dict(
        states=len(rows),
        opportunities=sum(x["oracle"] > 0 for x in rows),
        possible_over_margin=sum(x["possible_over_margin"] for x in rows),
        accepted=sum(x["take"] is not None for x in rows),
        hits=sum(x["reward"] > 0 for x in rows),
        errors=sum(x["reward"] < 0 for x in rows),
        ranked_good=sum(max(x["actual"][x["raw_rank"]]) < 0 for x in rows),
        reward=float(np.mean([x["reward"] for x in rows])),
        regret=float(np.mean([x["regret"] for x in rows])),
        mae=np.mean([p for x in rows for p in x["pair_errors"]], axis=0).tolist(),
    )


def sequence_name(row):
    return tuple(row["frame"].split("_")[:2])


def out_of_group_predictions(rows, mode, updates, group, prior):
    keys = sorted({group(r) for r in rows})
    if len(keys) < 2:
        raise ValueError("交差校正には異なる形状群が必要")
    result = []
    for key in keys:
        model, _ = fit(
            [r for r in rows if group(r) != key], mode, updates=updates, prior=prior
        )
        result.extend(predict(model, [r for r in rows if group(r) == key]))
    return result


def cross_fit(rows, mode, updates, group, prior, calibration_method):
    keys = sorted({group(r) for r in rows})
    if len(keys) < 3:
        return None
    scored, raw = [], []
    for k in range(3):
        test = set(keys[k::3])
        remaining = [f for f in keys if f not in test]
        if calibration_method == "cross_fit":
            learn = [r for r in rows if group(r) not in test]
            cal = out_of_group_predictions(learn, mode, updates, group, prior)
        else:
            calibration = set(remaining[::3])
            learn = [r for r in rows if group(r) not in (test | calibration)]
        model, _ = fit(learn, mode, updates=updates, prior=prior)
        if calibration_method == "split":
            cal = predict(model, [r for r in rows if group(r) in calibration])
        offset = calibrate(cal)
        predicted = predict(model, [r for r in rows if group(r) in test])
        scored.extend(audit(predicted, offset))
        raw.extend(audit(predicted))
    return scored, raw


def study(bank, output, legacy, updates, calibration_method="split"):
    rows = data(bank)
    frames = sorted({r["frame"] for r in rows})
    if len(frames) < 6:
        raise ValueError("学習・校正・評価の形状を分離するには6形状以上が必要")
    p = torch.load(legacy, map_location="cpu")
    legacy_mode = p["config"]["scorer"]
    ref = legacy_net(legacy_mode)
    ref.load_state_dict(p["value"])
    with torch.no_grad():
        predicted = [
            dict(r, p=ref.model(legacy_features(r["x"][:, :WIDTH_BASE], legacy_mode)))
            for r in rows
        ]
    result = {
        "old": audit(predicted, p["offsets"]),
        "protected": audit([dict(r, p=torch.zeros_like(r["y"])) for r in rows]),
    }
    sequence = {}
    actor = read_json(bank / "actor.json")
    prior = matched_prior(bank, actor)
    for mode in MODES:
        result[mode], result[mode + "_raw"] = cross_fit(
            rows, mode, updates, lambda r: r["frame"], prior, calibration_method
        )
        heldout_sequence = cross_fit(
            rows, mode, updates, sequence_name, prior, calibration_method
        )
        if heldout_sequence:
            sequence[mode], sequence[mode + "_raw"] = heldout_sequence
    metrics = {k: summary(a) for k, a in result.items()}
    sequence_metrics = {k: summary(a) for k, a in sequence.items()}
    # 対照比較で基準保持より良い方式だけを候補とする。同点は保守的な方式を優先。
    eligible = [
        m
        for m in MODES
        if metrics[m]["reward"] > 0
        and metrics[m]["hits"] >= metrics[m]["errors"]
        and m in sequence_metrics
        and sequence_metrics[m]["reward"] > 0
    ]
    chosen = (
        max(eligible, key=lambda m: (metrics[m]["reward"], -metrics[m]["errors"]))
        if eligible
        else (
            min(
                MODES,
                key=lambda m: (
                    metrics[m]["regret"],
                    metrics[m]["errors"],
                    MODES.index(m),
                ),
            )
        )
    )
    atomic_json(
        output / "study.json",
        dict(
            frames=frames,
            metrics=metrics,
            rows=result,
            sequence_metrics=sequence_metrics,
            sequence_rows=sequence,
            chosen=chosen,
            passes_audit=bool(eligible),
            updates=updates,
            calibration_method=calibration_method,
            bank=bank_signature(bank),
            actor=actor,
        ),
    )
    print(json.dumps(metrics, indent=2), flush=True)
    return chosen, bool(eligible)


def train(bank, output, spec, updates, resume=False, calibration_method="split"):
    rows = data(bank)
    frames = sorted({r["frame"] for r in rows})
    calibration = set(frames if calibration_method == "cross_fit" else frames[::4])
    learn = (
        rows
        if calibration_method == "cross_fit"
        else [r for r in rows if r["frame"] not in calibration]
    )
    cal = [r for r in rows if r["frame"] in calibration]
    signature = bank_signature(bank)
    path = output / "checkpoint.pth"
    if path.exists() != resume:
        raise ValueError("既存出力がある場合は--resumeを指定")
    old = torch.load(path, map_location="cpu") if resume else None
    if old and (
        old["bank"] != signature
        or old["spec"] != spec
        or old.get("calibration_method", "split") != calibration_method
        or len(old["history"]) >= updates
    ):
        raise ValueError("再開に使うbank・方式が同じで、更新数の増加が必要")
    actor = read_json(bank / "actor.json")
    if old and old["actor"] != actor:
        raise ValueError("再開時の候補生成Actorが不一致")
    prior = (
        matched_prior(bank, actor) if spec.startswith("residual") and not old else None
    )
    model, payload = fit(learn, spec, updates=updates, previous=old, prior=prior)
    if calibration_method == "cross_fit":
        initial_prior = (
            matched_prior(bank, actor) if spec.startswith("residual") else None
        )
        predicted_cal = out_of_group_predictions(
            rows, spec, updates, sequence_name, initial_prior
        )
    else:
        predicted_cal = predict(model, cal)
    offset = calibrate(predicted_cal)
    payload.update(
        offsets=offset,
        bank=signature,
        actor=actor,
        calibration=sorted(calibration),
        calibration_method=calibration_method,
    )
    save(path, payload)
    atomic_json(
        output / "train.json",
        dict(
            spec=spec,
            updates=updates,
            offsets=offset,
            history=payload["history"],
            calibration=sorted(calibration),
            calibration_method=calibration_method,
            held=summary(audit(predicted_cal, offset)),
        ),
    )
    print("CHECKPOINT", spec, updates, offset, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--legacy", type=Path)
    p.add_argument("--updates", type=int, default=64)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--audit-updates", type=int)
    p.add_argument("--calibration", choices=CALIBRATIONS)
    p.add_argument("--study-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    with lock(a.output):
        saved = (
            torch.load(a.output / "checkpoint.pth", map_location="cpu")
            if a.resume
            else {}
        )
        method = a.calibration or saved.get("calibration_method", "split")
        if a.study_only:
            if a.legacy is None:
                raise ValueError("対照には--legacyが必要")
            study(a.bank, a.output, a.legacy, a.audit_updates or a.updates, method)
            return
        spec = a.mode or saved.get("spec")
        if spec is None:
            if a.legacy is None:
                raise ValueError("初回の対照には--legacyが必要")
            spec, _ = study(
                a.bank, a.output, a.legacy, a.audit_updates or a.updates, method
            )
        train(a.bank, a.output, spec, a.updates, a.resume, method)


if __name__ == "__main__":
    main()
