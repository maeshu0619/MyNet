"""同じRoot・開始Plan・探索分布からActorだけをActual比較する。"""

import argparse
from collections import Counter
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from experiments.route9_integrated.learning import key, restore
from experiments.route9_integrated.run import BASE, Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.study import compare, execute
from experiments.route9_stability.proposal import Proposer
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256
from .where import AnchoredView

ORIGINAL = Path(
    "/data/maejima/log/independent_experiments/route9_integrated_long_7hWvcu"
)
CASES = (
    ("8i_longdress_longdress_vox10_1126_27b6edd4", 2.25),
    ("8i_loot_loot_vox10_1102_af0df96b", 3.0),
    ("8i_redandblack_redandblack_vox10_1552_5056b1d1", 2.5),
    ("8i_soldier_soldier_vox10_0638_2eb66676", 1.75),
)
SETTINGS = dict(phase=3, epsilon=0.135, temperature=1.38, sigma=0.28, packing="legal")


def measured(env, state, baseline, known, plan):
    k = key(plan)
    if k not in known:
        known[k] = execute(env, state, plan)
    restore(env, state)
    rd = known[k]
    axes = compare(env.frame.base, baseline, rd)
    return rd, None if axes is None else -max(axes), axes


def case(f, env, width, models, archive, seeds, draws, archive_draws, center_arm=None):
    view, baseline, _ = env.training_view(f, width)
    _, _, _, state = env.prepared
    plan = view.anchor
    position = (env.entry["source_sha256"], width)
    starts = {"anchor": plan}
    if position in archive and archive_draws:
        starts["archive"] = archive[position][1]
    known = {key(plan): baseline}
    rows = []
    for origin, start in starts.items():
        rd0, r0, _ = measured(env, state, baseline, known, start)
        settings = dict(SETTINGS, archive_local=(origin == "archive"))
        actors = list(models.items())
        if origin == "archive" and len(actors) > 2:
            actors = [actors[0], actors[-1]]
        for name, actor in actors:
            selected_view = (
                AnchoredView(SimpleNamespace(edits=view.edits), plan)
                if name == center_arm
                else view
            )
            for seed in seeds:
                with torch.random.fork_rng(devices=[]), torch.no_grad():
                    torch.manual_seed(seed)
                    for i in range(draws if origin == "anchor" else archive_draws):
                        candidate, _, audit = actor.propose(
                            selected_view, start, settings
                        )
                        if audit["realized"]:
                            rd, reward, axes = measured(
                                env, state, baseline, known, candidate
                            )
                        else:
                            rd, reward, axes = rd0, None, None
                        rows.append(
                            dict(
                                audit,
                                arm=name,
                                q=width,
                                frame=env.entry["id"],
                                origin=origin,
                                seed=seed,
                                draw=i,
                                key=key(candidate),
                                start_key=key(start),
                                delta_from_start=reward - r0
                                if reward is not None and r0 is not None
                                else None,
                                reward=reward,
                                axes=axes,
                                bits=rd["bits"],
                                d1=rd["d1_psnr"],
                                d2=rd["d2_psnr"],
                                cost=candidate.get("cost", 0),
                                removed=candidate.get("removed", []),
                                added=candidate.get("activated", []),
                                latent_log_density=sum(audit["parts"].values()),
                            )
                        )
            if selected_view is not view:
                selected_view.close()
    return dict(conditions=rows, actual=env.actual_calls, reuse=env.reused_calls)


def summarize(rows):
    valid = [r for r in rows if r["reward"] is not None]
    local = [r for r in valid if r["delta_from_start"] is not None]
    yes = sum(r["reward"] > 0 and r["key"] != r["start_key"] for r in valid)
    inc = sum(r["delta_from_start"] > 0 for r in local)
    return dict(
        draws=len(rows),
        valid=len(valid),
        positive=yes,
        incremental=inc,
        actual_mean=sum(r["reward"] for r in valid) / len(valid) if valid else None,
        incremental_mean=sum(r["delta_from_start"] for r in local) / len(local)
        if local
        else None,
        actual_best=max((r["reward"] for r in valid), default=None),
        incremental_best=max((r["delta_from_start"] for r in local), default=None),
        distinct=len({(r["frame"], r["q"], r["key"]) for r in valid}),
        families=dict(Counter(r["family"] for r in rows)),
        amounts=dict(Counter(r["amount"] for r in rows)),
        mean_family_probability_of_success=sum(
            r["p_family"]
            for r in valid
            if r["reward"] > 0 and r["key"] != r["start_key"]
        )
        / yes
        if yes
        else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[317, 911])
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--archive-draws", type=int, default=1)
    p.add_argument("--vary-state-seed", action="store_true")
    p.add_argument("--center-arm")
    p.add_argument("--case", action="append")
    p.add_argument("--cache-from", type=Path, action="append", default=[])
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with lock(a.run):
        f = Foundation(a.run)
        models = {}
        signature = dict(
            archive=sha256(a.archive),
            seeds=a.seeds,
            draws=a.draws,
            archive_draws=a.archive_draws,
            settings=SETTINGS,
            arms={},
        )
        for s in a.arm:
            n, path = s.split("=", 1)
            if n in models:
                raise ValueError("arm名が重複")
            v = torch.load(path, map_location="cpu")
            if v["bundle"] != f.bundle:
                raise ValueError("依存重みが不一致")
            model = Proposer()
            model.load_state_dict(v["actor"], strict=True)
            models[n] = model.eval()
            signature["arms"][n] = sha256(path)
        archive = torch.load(a.archive, map_location="cpu")["archive"]
        roster = {r["entry"]["id"]: r for r in f.groups["train"]}
        states = (
            CASES
            if not a.case
            else [(s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in a.case]
        )
        signature["cases"] = [list(x) for x in states]
        if a.center_arm:
            if a.center_arm not in models:
                raise ValueError("--center-armを--armで指定してください")
            signature["center_arm"] = a.center_arm
        if a.vary_state_seed:
            signature["state_seed_stride"] = 1009
        sig = a.run / "comparison.json"
        if sig.exists() and read_json(sig) != signature:
            raise ValueError("比較条件が変化")
        atomic_json(sig, signature)
        worker = worker_for(a.run / f"native_{time.time_ns()}")
        budget = Budget(a.run / "actual_budget.json", a.budget)
        envs = Environments(
            a.run,
            worker,
            budget,
            [ORIGINAL, BASE / "extended", BASE / "matched", *a.cache_from],
        )
        rows = []
        try:
            for i, (frame, q) in enumerate(states):
                p = a.run / f"case_{i:02d}.json"
                if not p.exists():
                    case_seeds = (
                        [s + (i + 1) * 1009 for s in a.seeds]
                        if a.vary_state_seed
                        else a.seeds
                    )
                    result = case(
                        f,
                        envs.get(roster[frame]),
                        q,
                        models,
                        archive,
                        case_seeds,
                        a.draws,
                        a.archive_draws,
                        a.center_arm,
                    )
                    atomic_json(p, result)
                    print(
                        "CASE",
                        i,
                        frame,
                        q,
                        result["actual"],
                        result["reuse"],
                        flush=True,
                    )
                rows.extend(read_json(p)["conditions"])
            report = {
                s: {
                    k: summarize(
                        [r for r in rows if r["origin"] == s and r["arm"] == k]
                    )
                    for k in models
                    if any(r["origin"] == s and r["arm"] == k for r in rows)
                }
                for s in ("anchor", "archive")
            }
            atomic_json(
                a.run / "summary.json",
                dict(arms=report, actual=budget.used, conditions=len(states)),
            )
        finally:
            envs.close()
            worker.close()


if __name__ == "__main__":
    main()
