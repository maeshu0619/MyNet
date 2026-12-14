"""同一状態のActual良否と正確な行動確率で、合法編集のPolicyを更新する。"""
from collections import Counter
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from experiments.route9_integrated.learning import key, restore, selection
from experiments.route9_precision.study import compare, execute, snapshot
from experiments.route9_selector.train import MARGIN
from .policy import distribution, log_parts, rank_indices


def pair_loss(logits, rewards):
    diffs = rewards[:, None] - rewards[None, :]
    valid = (diffs > 0.002) & (rewards[:, None] > 0)
    if valid.any():
        estimated = (logits[:, None] - logits[None, :])[valid]
        return (F.softplus(-estimated / 0.13) * diffs[valid].clamp(max=0.25)).mean()
    return logits.sum() * 0


class Learning:
    def __init__(self, planner, cfg, optimizer, state):
        self.planner, self.cfg, self.optimizer, self.state = planner, cfg, optimizer, state

    def step(self, view, baseline, phase, epsilon, revisit):
        env, memory = view.env, self.state
        root = snapshot(env)
        position = (env.entry["source_sha256"], env.v)
        archive = memory["archive"]
        start = archive.get(position, (0, view.anchor))[1] if revisit else view.anchor
        try:
            return self._step(view, baseline, root, position, start, phase, epsilon)
        finally:
            restore(env, root)

    def _step(self, view, baseline, root, position, start, phase, epsilon):
        env, memory, planner = view.env, self.state, self.planner
        anchor = view.anchor
        known = {key(anchor): baseline}
        known_rd = {}
        gt = next(rd for rd in env.frame.base if rd["voxel_size"] == env.v)
        seen, archive = memory["seen"], memory["archive"]
        slate0, fixed, reference = planner.reference_rows(view)
        anchor_was_start = key(start) == key(anchor)
        items, feats, logits = planner.pool(view, start, reference, phase)
        dist = distribution(logits, epsilon) if len(items) else None
        samples = dist.sample((2,)) if dist is not None else []
        ref_ids = {key(r) for r in reference}
        legacy_ids = {key(r) for r in slate0}

        def measured(plan, source, item=None):
            identifier = key(plan)
            if identifier not in known:
                known[identifier] = execute(env, root, plan)
                if plan.get("family") != "Stop":
                    assert env.last_operations["Prune"] == len(plan.get("remove", ()))
                    assert env.last_operations["Add"] == len(plan.get("add", ()))
            rd = known[identifier]
            if plan.get("family") != "Stop":
                assert rd["n0"] == plan["n0"] and rd["n1"] == plan["n1"]
                assert rd["n2"] == view.state.n2 + plan["delta2"]
            if identifier not in known_rd:
                axes = compare(env.frame.base, baseline, rd)
                if axes is not None and not np.isfinite(axes).all():
                    raise FloatingPointError("非有限なActual RD")
                known_rd[identifier] = axes
            axes = known_rd[identifier]
            reward = -max(axes) if axes is not None else None
            x, _ = planner.values(view.vectors([plan]))
            realized = key(plan) != key(start)
            return dict(
                source=source, key=identifier, axes=axes, predicted_axes=x[0].tolist(),
                bits=rd["bits"], d1=rd["d1_psnr"], d2=rd["d2_psnr"], reward=reward,
                actual_rate=100 * (rd["bits"] / gt["bits"] - 1),
                family=item.family if item else plan.get("proposal", "stop"),
                where=item.where if item else None, amount=item.amount if item else None,
                x0_changed=item.x0_changed if item else None, realized=True,
                novel=realized and identifier not in legacy_ids and (position, identifier) not in seen,
                excludes=[] if axes is not None else ["outside_range"],
            )

        with torch.no_grad():
            deployed = planner.shortlist(view)
            deployment = [measured(plan, "deployment") for plan in deployed]
            pred, _ = planner.values(view.vectors(deployed))
            decision = selection(deployment, pred, planner.offsets, MARGIN)

        sampled_records, sampled_rewards, logs = [], [], []
        supervised = {}
        existing_idx = {a.fingerprint: i for i, a in enumerate(items)}
        for j in samples:
            i = int(j)
            with torch.no_grad():
                row = measured(items[i].plan, "online", items[i])
            parts = log_parts(dist, items, j)
            row["log_probability"] = float(dist.log_prob(j).detach())
            row["parts"] = {k: float(v.detach()) for k, v in parts.items()}
            sampled_records.append(row)
            logs.append(dist.log_prob(j))
            sampled_rewards.append(row["reward"] if row["reward"] is not None else -1.0)
            if row["reward"] is not None:
                supervised[i] = row["reward"]
        for row in deployment:
            if row["key"] in existing_idx and row["reward"] is not None:
                supervised[existing_idx[row["key"]]] = row["reward"]

        # 複数候補に同じ基準の実測値を割り当てる。参照・greedy行動は順位教師としてのみ使用する。
        controls = []
        if len(items):
            ref_positions = [existing_idx[k] for k in ref_ids if k in existing_idx]
            novel = [i for i in rank_indices(logits)
                     if items[i].fingerprint not in ref_ids and i not in supervised]
            indices = sorted(ref_positions)[:2] + novel[:1]
            for i in indices:
                with torch.no_grad():
                    row = measured(items[i].plan, "contrast", items[i])
                if row["reward"] is not None:
                    supervised[i] = row["reward"]
                controls.append(row)
        records = deployment + sampled_records + controls
        for i, row in enumerate(records):
            row["index"] = i
            r = row["reward"]
            if r is not None and r > archive.get(position, (0.0,))[0]:
                plan = next((a.plan for a in items if a.fingerprint == row["key"]), None)
                if plan is None:
                    plan = next(x for x in deployed if key(x) == row["key"])
                archive[position] = (r, plan)
        reference_positive = {r["key"] for r in records if r["key"] in ref_ids
                              and r["reward"] is not None and r["reward"] > 0}
        retained = reference_positive & {r["key"] for r in deployment}
        new_good = {r["key"] for r in records if r["novel"] and r["reward"] is not None and r["reward"] > 0}
        seen.update((position, r["key"]) for r in records)

        grad = change = objective_value = pg_value = ranking_value = teacher_value = calibration_value = 0.0
        if len(logs):
            bounded = 0.25 * (torch.tensor(sampled_rewards) / 0.25).tanh()
            pg = -((bounded - bounded.flip(0)) * torch.stack(logs)).mean()
            ranking = pg * 0
            teacher = pg * 0
            calibration = pg * 0
            if self.cfg["variant"] != "pg":
                if supervised:
                    ids = sorted(supervised)
                    ys = torch.tensor([supervised[i] for i in ids])
                    x = feats[ids].detach()
                    with torch.no_grad():
                        _, prior = planner.values(x[:, :planner.model.width])
                    memory["replay"].append((x, prior, ys))
                    memory["replay"] = memory["replay"][-128:]
                    successes = [existing_idx[k] for k in sorted(reference_positive) if k in existing_idx]
                    if successes:
                        teacher = -F.log_softmax(logits / 0.13, 0)[successes].mean()
                    # まず当該形状、続いて同一状態を一組のままReplayする。
                    bank = memory["replay"]
                    replay_ids = torch.randperm(len(bank) - 1)[:5].tolist() + [len(bank)-1]
                    predicted = [(planner.actor(bank[i][0], bank[i][1]), bank[i][2]) for i in replay_ids]
                    ranking = torch.stack([pair_loss(pred, label) for pred, label in predicted]).mean()
                    if self.cfg["variant"] == "calibrated":
                        calibration = torch.stack([
                            F.smooth_l1_loss(pred, label, beta=0.04) for pred, label in predicted
                        ]).mean()
            loss = pg + ranking + calibration + self.cfg["teacher_weight"] * teacher
            old = [p.detach().clone() for p in planner.actor.parameters()]
            self.optimizer.zero_grad()
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(planner.actor.parameters(), 2.0, error_if_nonfinite=True))
            if grad:
                self.optimizer.step()
            if not all(torch.isfinite(p).all() for p in planner.actor.parameters()):
                raise FloatingPointError("Actorの更新が非有限")
            change = sum(float((p.detach()-q).square().sum()) for p,q in zip(planner.actor.parameters(),old)) ** 0.5
            objective_value, pg_value, ranking_value, teacher_value, calibration_value = map(
                float, (loss.detach(), pg.detach(), ranking.detach(), teacher.detach(), calibration.detach())
            )
        valid = [r for r in sampled_records if r["reward"] is not None]
        assessed = {r["key"] for r in records if r["novel"]}
        return dict(
            actions=records, actor_loss=objective_value, policy_loss=pg_value, ranking_loss=ranking_value,
            teacher_loss=teacher_value, calibration_loss=calibration_value, actor_grad=grad, actor_update=change, actor_clipped=grad>2,
            value_loss=None, value_grad=None, value_update=None, value_clipped=False,
            average_rate=mean([r["actual_rate"] for r in sampled_records]) if sampled_records else 100 * (baseline["bits"]/gt["bits"]-1),
            average_reward=mean([r["reward"] for r in valid]) if valid else None,
            rd_d1=mean([-r["axes"][0] for r in valid]) if valid else None,
            rd_d2=mean([-r["axes"][1] for r in valid]) if valid else None,
            selected_rate=deployment[decision["selected_candidate"]]["actual_rate"] if decision["selected_candidate"] is not None else 100 * (baseline["bits"]/gt["bits"]-1),
            novel=len(assessed), positives=len(new_good), new_success=len(new_good),
            retention=len(retained) / len(reference_positive) if reference_positive else None,
            retained=len(retained), reference_positive=len(reference_positive),
            where_amount_match=1.0 if sampled_records else None, legal=len(sampled_records),
            behavior_count=len(sampled_records), legal_rate=1.0 if sampled_records else None,
            discovery_rate=len(new_good)/len(assessed) if assessed else None,
            outside=sum(r["axes"] is None for r in records), catalog=len(items),
            roll_in=not anchor_was_start, families=dict(Counter(r["family"] for r in sampled_records)),
            **decision,
        )
