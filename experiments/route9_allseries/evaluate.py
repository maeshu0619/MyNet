"""Actorと二軸採点器の寄与を同じ候補枠で比較する。"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from experiments.route9_online.run import lock
from utils.bdrate.io import sha256

from .baseline import freeze, ROLE
from .measure import Experiment, PROBES
from .policy import Policy, Scorer, top_actions, select
from .train import bank, read_plans

MODES = ("initial", "actor", "scorer", "combined", "pairs")


def fitted(checkpoint):
    actor, scorer = Policy(), Scorer()
    if checkpoint is not None:
        data = torch.load(checkpoint, map_location="cpu")
        actor.load_state_dict(data["actor"], strict=True)
        scorer.load_state_dict(data["scorer"], strict=True)
    return actor.eval().requires_grad_(False), scorer.eval().requires_grad_(False)


def select_models(run, pg, pair):
    initial, old = fitted(None)
    actor, scorer = fitted(pg)
    pair_actor, pair_scorer = fitted(pair)
    models = (
        (initial, old),
        (actor, old),
        (initial, scorer),
        (actor, scorer),
        (pair_actor, pair_scorer),
    )
    records = read_json(run / "cohort.json")["records"]
    result = {}
    for name, record in records.items():
        for q in record["entry"]["voxels"]:
            plans = read_plans(run, name, q)
            values = {}
            for mode, (pi, r) in zip(MODES, models):
                top = [plans[i] for i in top_actions(pi, plans)] if plans else []
                choice = select(r, top)
                dist = pi(plans).tolist() if plans else [1.0]
                values[mode] = dict(
                    choice=choice,
                    top=[p["name"] for p in top],
                    p_keep=dist[-1],
                    p_top=[dist[plans.index(p)] for p in top],
                    two_axis_pred=r(top).tolist() if top else [],
                )
            result.setdefault(name, {})[str(q)] = values
    return result


def evaluate(run, selected, budget, primary="combined"):
    study = Experiment(
        run, budget, "net" if primary == "combined" else "net_pairs_full"
    )
    try:
        for name, e in selected.items():
            for width, details in e.items():
                q = float(width)
                # 全9点は組合せ方式Dだけを符号化。寄与比較は事前指定幅を測る。
                names = {details[primary]["choice"]}
                if q in PROBES and ROLE[name] in ("internal", "calibration"):
                    for x in details.values():
                        names.update(x["top"])
                for label in sorted(names - {"Keep"}):
                    study.evaluate(name, q, label)
    finally:
        study.close()


def diagnostic(run, selected):
    output = {}
    for role in ("train", "calibration", "internal"):
        baseline = {}
        rows = {method: [] for method in MODES}
        for name, e in selected.items():
            if ROLE[name] != role:
                continue
            for width, details in e.items():
                if float(width) not in PROBES:
                    continue
                plans = read_plans(run, name, float(width))
                actual = bank(run, name, float(width), plans)
                quality = {k: min(v) for k, v in actual.items()}
                quality["Keep"] = 0.0
                best = max(quality.values())
                before = details["initial"]["top"]
                base_positive = [v for v in before if quality.get(v, 0) > 0]
                baseline[f"{name}/{width}"] = base_positive
                for mode, detail in details.items():
                    top = detail["top"]
                    choice = detail["choice"]
                    measured = [quality[k] for k in top if k in quality]
                    rows[mode].append(
                        dict(
                            series=name,
                            q=width,
                            top=top,
                            choice=choice,
                            known=len(measured),
                            top_positive=sum(g > 0 for g in measured),
                            new_positive=sum(
                                k not in before and quality.get(k, 0) > 0 for k in top
                            ),
                            retained=len(set(top) & set(base_positive)),
                            available=bool(best > 0),
                            avg=float(np.mean(measured)) if measured else None,
                            best=max(measured) if measured else None,
                            gain=quality.get(choice),
                            regret=(best - quality[choice])
                            if choice in quality
                            else None,
                        )
                    )
        output[role] = rows
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pg", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--budget", type=int, default=70)
    p.add_argument("--output", type=Path)
    p.add_argument("--primary", choices=("combined", "pairs"), default="combined")
    a = p.parse_args()
    torch.set_num_threads(2)
    output = a.output or a.run
    output.mkdir(parents=True, exist_ok=True)
    with lock(output):
        for path in (a.pg, a.pairs):
            ckpt = torch.load(path, map_location="cpu")
            if ckpt["config"]["plans"] != sha256(a.run / "frozen_plans.json"):
                raise ValueError("チェックポイントと候補集合が不一致")
        values = select_models(a.run, a.pg, a.pairs)
        freeze(output / "ablation_selections.json", values)
        select_only = {
            name: {q: x[a.primary] for q, x in arr.items()}
            for name, arr in values.items()
        }
        freeze(output / "network_selection.json", select_only)
        freeze(
            output / "network_checkpoint.json",
            dict(pg=sha256(a.pg), pair=sha256(a.pairs)),
        )
        evaluate(a.run, values, a.budget, a.primary)
        atomic_json(output / "network_diagnostic.json", diagnostic(a.run, values))


if __name__ == "__main__":
    main()
