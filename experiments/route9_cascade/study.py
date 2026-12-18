"""群分離したActual候補で上位2枠・短期学習と符号化同値性を測る。"""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.route9.run import atomic_json
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_joint.common import read_json
from experiments.route9_rd_explore.proxy_audit import ProxySurface
from experiments.route9_rd_explore.run import get_grid
from utils.bdrate.io import sha256

from .run import PREV

CORE = (
    "x3_cover",
    "x4_cover",
    "x5_cover",
    "activate3",
    "activate4",
    "block4_near",
    "block4_surface",
    "block5_near",
    "block5_surface",
)


def folders(run):
    return sorted(p.parent for p in run.glob("cases/*/*/case.json"))


def rows_for(folder):
    result = {}
    for file in sorted(folder.glob("*.json")):
        row = read_json(file)
        if "row" in row:
            result[file.stem] = row
    return result


def signature(row):
    return tuple(
        sha256(p) for p in row["actual"]["streams"] + [row["actual"]["decoded_path"]]
    )


def gather(run):
    result = []
    controls = []
    equivalence = []
    sequences = []
    for folder in folders(run):
        row = read_json(folder / "case.json")
        dataset, name, q, branch = (
            row["entry"]["dataset"],
            row["entry"]["sequence"],
            row["q"],
            row["role"],
        )
        all_rows = rows_for(folder)
        level4 = [all_rows.get(k) for k in ("x4_near", "x4_cover", "x4_place")]
        if all(level4):
            hashes = [signature(r["row"]) for r in level4]
            equivalence.append(
                dict(
                    series=name,
                    q=q,
                    identical=len(set(hashes)) == 1,
                    distinct_x0=len({r["row"]["grid"] for r in level4}),
                    distinct_ordered_x2=len(
                        {sha256(r["row"]["actual"]["low"]) for r in level4}
                    ),
                )
            )
        sequence = {
            k: v
            for k, v in all_rows.items()
            if k in ("prefix", "single_batch", "sequential", "repair")
        }
        if sequence:
            sequences.append(
                dict(
                    series=name,
                    q=q,
                    rows={
                        k: dict(
                            axes=r["axes"],
                            bits=r["row"]["bits"] - row["anchor"]["bits"],
                            cost=r["cumulative"],
                            same_stream=(
                                k != "prefix"
                                and "single_batch" in sequence
                                and signature(r["row"])
                                == signature(sequence["single_batch"]["row"])
                            ),
                        )
                        for k, r in sequence.items()
                    },
                )
            )
        anchor = row["anchor"]
        geom = ProxySurface(get_grid(row["root"]) * q)
        base = geom.errors(decoded(anchor)).reshape(2, 2).max(axis=1)
        bank = []
        seen = set()
        for name_ in CORE:
            r = all_rows.get(name_)
            if not r or r["axes"] is None:
                continue
            key = signature(r["row"])
            if key in seen:
                continue
            seen.add(key)
            d = r["depth"]
            dist = [
                np.linalg.norm(np.asarray(a["source"]) - a["target"])
                for a in r["plan"]
                if "target" in a
            ]
            surface = [float(a["geometry"]) for a in r["plan"] if "target" in a]
            cost = max(1, r["cost"])
            x = [
                np.log(q),
                np.log1p(1e4 * cost / anchor["n0"]),
                *[(d[f"x{i}"][0] - d[f"x{i}"][1]) / cost for i in range(2, 6)],
                np.mean(dist) if dist else 0.0,
                np.mean(surface) / cost if surface else 0.0,
                float(name_.startswith("activate")),
                float(name_.startswith("block")),
            ]
            projected = geom.errors(decoded(r["row"])).reshape(2, 2).max(axis=1)
            proxy = 10 * np.log10(
                np.maximum(base, 1e-12) / np.maximum(projected, 1e-12)
            )
            # Actual教師をレート項と品質項に分ける。候補生成器の入力にはどちらも入れない。
            b = 100 * np.log(r["row"]["bits"] / anchor["bits"])
            bank.append(
                dict(
                    mode=name_,
                    features=x,
                    axes=r["axes"],
                    utility=-max(r["axes"]),
                    bits=b,
                    proxy=proxy.tolist(),
                    q_actual=(np.asarray(r["axes"]) - b).tolist(),
                    cost=cost,
                    bits_absolute=r["row"]["bits"] - anchor["bits"],
                )
            )
        if bank:
            result.append(
                dict(dataset=dataset, series=name, q=q, role=branch, bank=bank)
            )
        old = PREV / "cases" / row["frame"] / str(q) / "parent_drop.json"
        if old.exists():
            v = read_json(old)
            controls.append(
                dict(
                    series=name,
                    q=q,
                    axes=v["axes"],
                    cost=v["cost"],
                    bits=v["row"]["bits"] - anchor["bits"],
                )
            )
    return result, equivalence, sequences, controls


def tensorize(cases):
    train = [r for r in cases if r["role"] == "fit"]
    items = np.array([v["features"] for row in train for v in row["bank"]])
    mean, std = items.mean(axis=0), np.maximum(items.std(axis=0), 1e-8)
    for row in cases:
        v = row["bank"]
        row["x"] = torch.tensor(
            (np.array([r["features"] for r in v]) - mean) / std, dtype=torch.float64
        )
        row["y"] = torch.tensor([r["utility"] for r in v] + [0.0], dtype=torch.float64)
    return train, mean, std


def init():
    model = torch.nn.Linear(10, 1, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(
            torch.tensor(
                [[0.0, 0.0, 0.015, 0.02, 0.05, 0.075, -0.025, -0.025, 0.0, 0.0]]
            )
        )
        model.bias.zero_()
    return model


def logits(model, row):
    v = model(row["x"]).squeeze(1)
    return torch.cat((v, v.new_zeros(1)))


def train(run, cases, objective):
    model = init()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.02)
    history = []
    for step in range(12):
        optimizer.zero_grad()
        loss = []
        for row in cases:
            estimate = logits(model, row)
            target = row["y"]
            if objective == "pairs":
                left, right = torch.where(target[:, None] > target[None, :] + 1e-8)
                value = torch.nn.functional.softplus(
                    estimate[right] - estimate[left]
                ).mean()
            else:
                # 有限Actual環境で、現在分布に対する期待報酬勾配を厳密に加算する。
                p = torch.softmax(estimate, dim=0)
                value = (
                    -(p * target).sum()
                    + 0.02 * (p * torch.log_softmax(estimate, dim=0)).sum()
                )
            loss.append(value)
        value = torch.stack(loss).mean()
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        history.append(dict(step=step + 1, loss=float(value), grad=float(norm)))
    return model, history


def evaluation(model, cases, calibration, retained=None):
    # 校正系列でだけ品質スロープを学ぶ。CPUレートは今回の比較では実測長相当を与える。
    x = np.array([r["proxy"] for c in calibration for r in c["bank"]])
    y = np.array([r["q_actual"] for c in calibration for r in c["bank"]])
    slope = np.minimum(0, (x * y).sum(axis=0) / np.maximum((x * x).sum(axis=0), 1e-10))
    totals = defaultdict(float)
    choices = []
    ids = []
    for row in cases:
        phi = logits(model, row).detach().numpy()
        count = len(row["bank"])
        top = np.argsort(-phi[:count], kind="stable")[:2].tolist()
        picked = [row["bank"][i] for i in top]
        ids.append({p["mode"] for p in picked if p["utility"] > 0})
        gain = [p["utility"] for p in picked]
        if retained is not None:
            group = retained[len(ids) - 1]
            totals["retained"] += len(group & ids[-1])
            totals["old_good"] += len(group)
        s = [max(np.asarray(p["proxy"]) * slope + p["bits"]) for p in picked]
        j = int(np.argmin(s))
        chosen = picked[j] if s[j] < 0 else None
        reward = chosen["utility"] if chosen else 0.0
        oracle = float(row["y"].max())
        totals["top2_hit"] += max(gain) > 0
        totals["top2_good"] += sum(g > 0 for g in gain)
        totals["proposals"] += len(gain)
        totals["top2_mean"] += float(np.mean(gain))
        totals["top2_best"] += max(gain)
        totals["correct"] += reward > 0
        totals["false_accept"] += reward < 0
        totals["miss"] += reward <= 0 and oracle > 0
        totals["regret"] += oracle - reward
        choices.append(
            dict(
                series=row["series"],
                q=row["q"],
                top=[p["mode"] for p in picked],
                chosen=chosen["mode"] if chosen else "Keep",
                utility=reward,
                oracle=oracle,
            )
        )
    for key in ("top2_mean", "top2_best", "regret"):
        totals[key] /= len(cases)
    return dict(totals=dict(totals), states=len(cases), choices=choices), ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    torch.manual_seed(247)
    torch.set_num_threads(2)
    data, eq, seq, old = gather(a.run)
    fit, mean, std = tensorize(data)
    calibration = [r for r in data if r["role"] == "calibration"]
    holdout = [r for r in data if r["role"] == "internal"]
    baseline, ids = evaluation(init(), holdout, calibration)
    results = {}
    for mode in ("pairs", "expected_pg"):
        model, history = train(a.run, fit, mode)
        outcome, _ = evaluation(model, holdout, calibration, ids)
        results[mode] = dict(
            outcome=outcome,
            history=history,
            weights=model.weight.detach().numpy().tolist(),
            bias=model.bias.detach().numpy().tolist(),
        )
    for row in data:
        row.pop("x")
        row.pop("y")
    atomic_json(
        a.run / "analysis.json",
        dict(
            cases=data,
            equivalence=eq,
            sequences=seq,
            previous_parent_drop=old,
            baseline=baseline,
            learned=results,
            feature_mean=mean.tolist(),
            feature_std=std.tolist(),
        ),
    )


if __name__ == "__main__":
    main()
