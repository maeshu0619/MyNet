"""固定訓練条件の旧・新候補群をActualで比較する。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.route9_joint.common import worker_for
from experiments.route9_online.learning import Learner as OldLearner
from experiments.route9_online.proposal import View as OldView, selected_key
from experiments.route9_precision.study import compare, execute, snapshot

from .learning import advantage, restore
from .proposal import Proposer, View
from .run import Budget, Foundation, TrainingEnvironments, load_checkpoint, log_line


def case(f, env, width, prior, learned, seed, draws, retry_local=False):
    _, pool, anchor = f.setup(env, width)
    state = snapshot(env)
    base = execute(env, state, anchor)
    restore(env, state)
    old_view, view = OldView(pool, anchor), View(pool, anchor)
    control = OldLearner(prior["config"])
    control.load(prior)
    actor = Proposer()
    actor.load_state_dict(prior["actor"])
    key = (env.entry["source_sha256"], width)
    local = learned.archive.get(key, (0.0, anchor))[1]
    arms = {
        "original": (
            anchor,
            dict(
                phase=3, epsilon=0.135, temperature=1.38, sigma=0.14, packing="legacy"
            ),
        ),
        "legal": (
            anchor,
            dict(phase=3, epsilon=0.135, temperature=1.38, sigma=0.14, packing="legal"),
        ),
        "legal_stable": (
            anchor,
            dict(phase=3, epsilon=0.135, temperature=1.38, sigma=0.28, packing="legal"),
        ),
        "local_stable": (
            local,
            dict(phase=3, epsilon=0.135, temperature=1.38, sigma=0.28, packing="legal"),
        ),
    }
    if retry_local:
        if selected_key(local) == selected_key(anchor):
            raise ValueError("同条件の成功済みArchiveが必要")
        settings = dict(
            phase=3, epsilon=0.135, temperature=1.38, sigma=0.28, packing="legal"
        )
        arms = {
            "archive_unrestricted": (local, settings),
            "archive_refinement": (local, dict(settings, archive_local=True)),
        }
    sets = {}
    retry_proposals = {}
    geometry = {}
    measured = {selected_key(anchor): base}
    try:
        for label, (start, cfg) in arms.items():
            torch.manual_seed(seed)
            with torch.no_grad():
                proposals = [actor.propose(view, start, cfg) for _ in range(draws)]
            parts = [audit for _, _, audit in proposals]
            spread = [a for a in parts if a["family"] == "spread"]
            geometry[label] = dict(
                draws=draws,
                spread=len(spread),
                spread_realized=sum(a["realized"] for a in spread),
                families=dict(Counter(a["family"] for a in parts)),
                distinct=len(
                    {selected_key(r) for r, _, a in proposals if a["realized"]}
                ),
                uses_archive=selected_key(start) != selected_key(anchor),
                sampled_spread=[a for a in spread],
            )
            if retry_local:
                retry_proposals[label] = proposals
                continue
            # RNG順で最初の二つを試し、成功・失敗や重複でサンプルを選び直さない。
            sets[label] = [(r, a) for r, _, a in proposals[:2]]
            targeted = next(
                ((r, a) for r, _, a in proposals[2:] if a["family"] == "spread"), None
            )
            if targeted:
                r, a = targeted
                sets[label].append((r, dict(a, spread_diagnostic=True)))
        if retry_local:
            old = retry_proposals["archive_unrestricted"]
            first_spread = next(
                (i for i, (_, _, a) in enumerate(old) if a["family"] == "spread"), None
            )
            indices = sorted(
                {0, 1} | ({first_spread} if first_spread is not None else set())
            )
            for label, all_rows in retry_proposals.items():
                sets[label] = [
                    (all_rows[i][0], dict(all_rows[i][2], paired_draw=i))
                    for i in indices
                ]
            sets["archive_start"] = [(local, {})]
        else:
            old_action, old_choice = control.select(old_view)
            new_action, new_choice = learned.select(view)
            sets["original_greedy"] = [(old_action, old_choice)]
            sets["new_greedy"] = [(new_action, new_choice)]
            sets["fixed"] = [(r, {}) for r in view.fixed(anchor, 2)]
        for label, samples in sets.items():
            restore(env, state)
            rows = [r for r, _ in samples]
            if not rows:
                continue
            with torch.no_grad():
                pred = learned.value.model(learned.value_features(view, rows))
                picked, gains = learned.rank(pred)
                old_pred = control.value(old_view, rows)
            detail = []
            rewards = []
            for i, (r, audit) in enumerate(samples):
                k = selected_key(r)
                if k not in measured:
                    measured[k] = execute(env, state, r)
                rd = measured[k]
                axes = compare(env.frame.base, base, rd)
                reward = -max(axes) if axes is not None else None
                detail.append(
                    dict(
                        audit,
                        bits=rd["bits"],
                        d1=rd["d1_psnr"],
                        d2=rd["d2_psnr"],
                        axes=axes,
                        reward=reward,
                        revised_prediction=pred[i].tolist(),
                        original_prediction=old_pred[i].tolist(),
                        chosen=i == picked,
                        risk_adjusted_gain=float(gains[i]),
                        old_anchor=k == selected_key(anchor),
                        n0=rd.get("n0"),
                        n1=rd.get("n1"),
                        n2=rd.get("n2"),
                    )
                )
                rewards.append(reward)
            observed = [r for r in rewards if r is not None]
            best = max([0.0, *observed])
            reward = rewards[picked] if picked is not None else 0.0
            sets[label] = dict(
                actions=detail,
                margin=learned.cfg["margin"],
                offsets=learned.offsets,
                picked=picked,
                regret=best - reward if reward is not None else None,
                best=best,
                actual_reward=reward,
            )
            if label.endswith("_greedy"):
                # 単独推論の実行結果と、同じ候補を新採点器で再採点した結果を区別する。
                sets[label]["executed_reward"] = rewards[0]
        return dict(
            frame=env.entry["id"],
            width=width,
            prior_bits=base["bits"],
            geometry=geometry,
            measurements=sets,
            actual=env.actual_calls,
            reuse=env.reused_calls,
        )
    finally:
        view.close()
        old_view.close()


def gradient_audit(prior):
    cases = []
    rms = 1.0
    for row in prior["history"]:
        rewards = [a["reward"] for a in row["actions"][: row["behavior_count"]]]
        raw, norm = advantage(rewards, 0.0, rms ** 0.5, True)
        rms = 0.95 * rms + 0.05 * float(raw.square().mean())
        # 二標本の対称なAdvantageでは正規化＋上限後も両方に同じ倍率が掛かる。
        u = float(raw.abs().max())
        coef = float(norm.abs().max()) / u if u else 0.0
        g = row["actor_grad"]
        cases.append(
            dict(
                update=row["update"],
                phase=row["settings"]["phase"],
                old=g,
                normalized_only=g * coef,
                advantage=raw.tolist(),
                stabilized=norm.tolist(),
            )
        )
    return dict(
        trace=cases,
        old_clip=sum(r["old"] > 2 for r in cases),
        counterfactual_clip=sum(r["normalized_only"] > 2 for r in cases),
        old_max=max(r["old"] for r in cases),
        counterfactual_max=max(r["normalized_only"] for r in cases),
    )


if __name__ == "__main__":
    import os

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--budget", type=int, default=28)
    p.add_argument("--draws", type=int, default=36)
    p.add_argument("--retry-local", action="store_true")
    p.add_argument("--case", action="append", required=True, help="訓練ID:Voxel Size")
    args = p.parse_args()
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    args.run.mkdir(parents=True, exist_ok=True)
    foundation = Foundation(args.run)
    prior = torch.load(args.before, map_location="cpu")
    model = load_checkpoint(args.after, foundation)
    worker = worker_for(args.run / f"native_{time.time_ns()}")
    envs = TrainingEnvironments(
        args.run, worker, Budget(args.run / "probe_actual.json", args.budget)
    )
    output = []
    try:
        for i, item in enumerate(args.case):
            frame, q = item.rsplit(":", 1)
            row = next(
                r for r in foundation.groups["train"] if r["entry"]["id"] == frame
            )
            d = case(
                foundation,
                envs.get(row),
                float(q),
                prior,
                model,
                204 + i,
                args.draws,
                args.retry_local,
            )
            output.append(d)
            (args.run / "probe.json").write_text(
                log_line(dict(cases=output, gradient=gradient_audit(prior)))
            )
            print(frame, q, "actual", d["actual"], flush=True)
    finally:
        envs.close()
        worker.close()
