"""教師比較を使わず先に各モデルの行動を固定し、全九点をNativeで測る。"""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_joint.value import initial_state
from utils.bdrate.io import sha256

from . import plan
from .edits import Edits, active_width, cells_of, identity
from .learner import Ranker, select, train
from .study import Budget, Observations, SharedWorker, execute, snapshot, system

METRICS = ("d1", "d2")


def normalize(model_result):
    values = model_result["curves"]
    return {
        r["metric"]: r["formal_BD"] if r["valid"] == r["total"] else None
        for r in values
        if r["method"] == "Network" and r["interpolator"] == "pchip"
    }


def no_worse(after, before):
    return (
        after is not None
        and before is not None
        and all(after[m] <= before[m] for m in METRICS)
    )


def improved(after, before):
    return no_worse(after, before) and all(after[m] < before[m] - 1e-8 for m in METRICS)


def load_models(output, names):
    models = {}
    for name in names:
        cp = output / "training" / name / "checkpoint.pth"
        selected = torch.load(cp, map_location="cpu")
        if selected["reference"] != plan.BASE_SHA:
            raise ValueError("参照checkpointが一致しません")
        model = Ranker().eval()
        model.load_state_dict(selected["model"])
        models[name] = (model, *selected["trial"][3:], sha256(cp))
    return models


def read_protected(release, record):
    path = (
        Path(release["full_validation"]).parent
        / record["entry"]["id"]
        / "completed.json"
    )
    return read_json(path) if path.exists() else None


def same_actual(a, b):
    return all(
        a[k] == b[k] for k in ("bits", "n0", "n1", "n2", "d1_psnr", "d2_psnr", "grid")
    )


def show_action(action, anchor):
    cs, old = cells_of(action), cells_of(anchor)
    return dict(
        amount=len(cs),
        x0=action.get("cost", 0),
        added=len(action.get("add", [])),
        new_locations=len(cs - old),
        restored_locations=len(old - cs),
        variant=action.get("variant", action["family"]),
    )


def eval_width(env, root, config, old, models, v):
    t = time.perf_counter()
    n0, h0 = env.actual_calls, env.reused_calls
    root_row, done, _ = initial_state(env, root, config, v)
    prep = env.actual_calls - n0
    baseline = {"family": "Stop"}
    at_root = snapshot(env)
    proposals = {}
    if not done and (v >= 2 or any(active_width(m[1], v) for m in models.values())):
        edits = Edits(env, config["structural_budget"], old)
        baseline = edits.anchor
        for name, (model, family, margin, _) in models.items():
            action, verbose = select(model, edits, family, margin)
            proposals[name] = (action, verbose)
    else:
        proposals = {
            name: (baseline, dict(scored=1, probability=1.0, rounds=1))
            for name in models
        }
    known = {identity({"family": "Stop"}): root_row}
    actual_by = {}
    results = {}
    # ここに到達する前に全Policyの推論を完了し、実測値で行動を差し替えない。
    for name, (action, verbose) in {
        "Protected": (baseline, dict(scored=1, probability=1.0, rounds=1)),
        **proposals,
    }.items():
        key = identity(action)
        needed = key not in known
        n = env.actual_calls
        if needed:
            known[key] = execute(env, at_root, action)
            actual_by[name] = env.actual_calls - n
        results[name] = dict(
            action=show_action(action, baseline),
            selection=verbose,
            rd=known[key],
            reference_plan=key == identity(baseline),
            first_unique_plan=needed,
            point_new_actual=env.actual_calls - n,
        )
    return dict(
        v=v,
        root=root_row,
        results=results,
        seconds=time.perf_counter() - t,
        cost=dict(
            preparation_new=prep,
            actual=env.actual_calls - n0,
            reused=env.reused_calls - h0,
            distinct_nonroot=len(known) - 1,
        ),
        new_by_model=actual_by,
    )


def evaluate(output, names, group="fixed", tag=None):
    root, config, old, protocol, release = system(output)
    models = load_models(output, names)
    destination = output / "evaluation" / (tag or group)
    destination.mkdir(parents=True, exist_ok=True)
    frames = (
        protocol["validation"]
        if group == "fixed"
        else [protocol["train"][i] for i in plan.DEVELOPMENT_FRAMES]
    )
    costs = 0
    for f in (output / "evaluation").glob("*/*/q_*.json"):
        costs += read_json(f)["cost"]["actual"]
    budget = Budget(plan.VALIDATION_ACTUAL_BUDGET - costs)
    worker = worker_for(output / f"native_{time.time_ns()}")
    cases = {n: [] for n in ["Protected"] + names}
    all_points = []
    protected_matches = 0
    shared = SharedWorker(worker)

    def frame_case(record):
        matched = 0
        entry = record["entry"]
        key = entry["id"]
        folder = destination / key
        folder.mkdir(exist_ok=True)
        env = Observations(output, record, shared, budget)
        control = read_protected(release, record) if group == "fixed" else None
        points = []
        try:
            for i, v in enumerate(entry["voxels"]):
                path = folder / f"q_{v}.json"
                hashes = {n: m[-1] for n, m in models.items()}
                if path.exists():
                    d = read_json(path)
                    if d["models"] != hashes:
                        raise ValueError("保存済み評価のcheckpoint hash不一致")
                    env.prepare_baseline()
                else:
                    d = eval_width(env, root, config, old, models, v)
                    d["models"] = hashes
                    atomic_json(path, d)
                if control:
                    if not same_actual(
                        d["root"], control["methods"]["Root_only"][i]
                    ) or not same_actual(
                        d["results"]["Protected"]["rd"],
                        control["methods"]["Network"][i],
                    ):
                        raise ValueError(f"保護済みRoot/編集の再現が不一致 {key}: {v}")
                    matched += 1
                points.append(d)
                # 進捗は幅と新規Actualだけを出力する。
                print(
                    "VALIDATION",
                    group,
                    entry["sequence"],
                    v,
                    d["cost"]["actual"],
                    flush=True,
                )
            gt = env.frame.base
            root_rows = [d["root"] for d in points]
            root_curve = curves(gt, root_rows)
            frame_results = {}
            for name in cases:
                after = [d["results"][name]["rd"] for d in points]
                frame_results[name] = dict(
                    frame=key,
                    BD={"Network": curves(gt, after), "Root_only": root_curve},
                )
            atomic_json(folder / "curves.json", frame_results)
            return points, frame_results, matched
        finally:
            env.close()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for points, results, matched in pool.map(frame_case, frames):
                protected_matches += matched
                all_points.extend(points)
                for name, row in results.items():
                    cases[name].append(row)
    finally:
        worker.close()
    summary = {}
    for name, measurements in cases.items():
        details = aggregate(measurements)
        choices = [p["results"][name] for p in all_points]
        edited = [r for r in choices if r["action"]["amount"] or r["action"]["added"]]
        changed = [r for r in choices if not r["reference_plan"]]
        summary[name] = dict(
            score=vector(details),
            root=vector(details, "Root_only"),
            curves=details,
            per_frame=measurements,
            chosen_amount=dict(Counter(r["action"]["amount"] for r in edited)),
            changed_points=len(changed),
            edits=len(edited),
            where_new=sum(r["action"]["new_locations"] for r in changed),
            where_restored=sum(r["action"]["restored_locations"] for r in changed),
            edits_by_variant=dict(Counter(r["action"]["variant"] for r in changed)),
            actual_first_union=sum(r["point_new_actual"] for r in choices),
            actual_selection_per_worker="共有測定で最初に符号化した件数",
            candidate_mean=sum(r["selection"]["scored"] for r in choices)
            / len(choices),
        )
        summary[name]["pchip"] = normalize(summary[name])
    result = dict(
        group=group,
        models=summary,
        new_actual=sum(p["cost"]["actual"] for p in all_points),
        actual_cache_reuses=sum(p["cost"]["reused"] for p in all_points),
        distinct_nonroot=sum(p["cost"]["distinct_nonroot"] for p in all_points),
        protected_matches=protected_matches,
        test_used=False,
    )
    atomic_json(destination / "summary.json", result)
    return result


def ranking(result, names):
    rows = result["models"]
    base = rows["Protected"]["score"]
    valid = [n for n in names if rows[n]["score"] is not None]
    if base is None:
        return []

    def key(n):
        delta = [rows[n]["score"][m] - base[m] for m in METRICS]
        return (not improved(rows[n]["score"], base), max(delta), sum(delta), n)

    return sorted(valid, key=key)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("short", "extended"), default="short")
    p.add_argument("--from-model")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    system(args.output)
    if args.stage == "short":
        for trial in plan.TRIALS:
            train(args.output, trial, plan.SHORT_UPDATES)
        names = [trial[0] for trial in plan.TRIALS]
        fixed = evaluate(args.output, names)
        shortlist = ranking(fixed, names)[:3]
        atomic_json(
            args.output / "shortlist.json",
            dict(
                names=shortlist, selection="strict Akima worst delta against Protected"
            ),
        )
        if shortlist:
            evaluate(args.output, shortlist, "development")
    else:
        name = args.from_model
        original = next(t for t in plan.TRIALS if t[0] == name)
        trial = (name + "_128", *original[1:])
        train(
            args.output, trial, 128, args.output / "training" / name / "checkpoint.pth"
        )
        evaluate(args.output, [trial[0]], "fixed", "fixed_extension")
        evaluate(args.output, [trial[0]], "development", "development_extension")


if __name__ == "__main__":
    main()
