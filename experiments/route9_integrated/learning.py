"""配備と同じ採点器を使い、実測のスコア学習と方策勾配を分離する。"""

from collections import Counter
import random

import numpy as np
import torch

from experiments.route9_online.learning import candidate_digest
from experiments.route9_precision.study import compare, execute, snapshot
from experiments.route9_selector.candidates import (
    ViewFeatures,
    activated,
    cells_of,
    selected_key,
)
from experiments.route9_selector.train import Head, loss
from experiments.route9_stability.learning import (
    Learner as Stability,
    limitation,
    restore,
)


def key(action):
    return candidate_digest(selected_key(action))


def local(view, action):
    anchor = view.anchor
    return (
        0
        < (
            len(cells_of(anchor) ^ cells_of(action))
            + len(activated(anchor) ^ activated(action))
        )
        <= 8
    )


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        numpy=np.random.get_state(),
        python=random.getstate(),
    )


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


class Learner(Stability):
    def __init__(self, cfg, spec):
        super().__init__(cfg)
        self.spec = spec
        self.value = Head(spec)
        params = (p for p in self.value.parameters() if p.requires_grad)
        self.opt_value = torch.optim.AdamW(params, lr=cfg["value_lr"])

    def _clip_step(self, loss, model, optimizer):
        result = super()._clip_step(loss, model, optimizer)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Optimizer更新後のパラメータが非有限")
        return result

    def step_online(self, view, baseline):
        state = snapshot(view.env)
        try:
            return self._step(view, baseline, state)
        finally:
            restore(view.env, state)

    def _step(self, view, baseline, state):
        env = view.env
        config = self.cfg
        position = (env.entry["source_sha256"], env.v)
        anchor = view.anchor
        anchor_key = key(anchor)
        start = self.choose_start(position, anchor)
        settings = dict(self.behavior(), archive_local=start is not anchor)
        with torch.no_grad():
            slate = view.shortlist(self.actor)
        samples = [
            self.actor.propose(view, start, settings)
            for _ in range(config["proposals"])
        ]
        known = {anchor_key: baseline}
        records = []
        group = {}
        gt = next(r for r in env.frame.base if r["voxel_size"] == env.v)
        proposals = [
            (r, "deployment", {"family": r.get("proposal"), "realized": True})
            for r in slate
        ]
        proposals += [(r, "actor", d) for r, _, d in samples]
        x = view.vectors([r for r, _, _ in proposals])
        with torch.no_grad():
            # 配備と同じバッチ形状で採点し、診断の数値も揃える。
            prediction = torch.cat(
                (self.value(x[: len(slate)])[0], self.value(x[len(slate) :])[0])
            )
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("採点器の予測が非有限")
        known_settings = []
        for i, (r, source, decision) in enumerate(proposals):
            identifier = key(r)
            realized = decision["realized"]
            if realized and identifier not in known:
                known[identifier] = execute(env, state, r)
            rd = known[identifier] if realized else known[anchor_key]
            changed = identifier != anchor_key
            axes = compare(env.frame.base, baseline, rd) if realized else None
            if axes is not None and not np.isfinite(axes).all():
                raise FloatingPointError("Actual RDが非有限")
            reward = -max(axes) if axes is not None else None
            novel = realized and changed and (position, identifier) not in self.seen
            if realized and changed:
                known_settings.append((position, identifier))
            if reward is not None and reward > self.archive.get(position, (0.0,))[0]:
                self.archive[position] = (reward, r)
            if realized and changed and local(view, r) and axes is not None:
                group.setdefault(
                    identifier,
                    (x[i], axes, 100 * np.log(rd["bits"] / baseline["bits"])),
                )
            records.append(
                dict(
                    decision,
                    index=i,
                    source=source,
                    key=identifier,
                    predicted_axes=prediction[i].tolist(),
                    axes=axes,
                    reward=reward,
                    novel=novel,
                    bits=rd["bits"],
                    d1=rd["d1_psnr"],
                    d2=rd["d2_psnr"],
                    actual_rate=100 * (rd["bits"] / gt["bits"] - 1),
                    n0=rd["n0"],
                    n1=rd["n1"],
                    n2=rd["n2"],
                    x0=r.get("cost", 0),
                    removed=r.get("removed", []),
                    activated=r.get("activated", []),
                    add=r.get("add", []),
                    execution="proposal" if realized else "rejected",
                    excluded=(
                        []
                        if axes is not None
                        else limitation(env.frame.base, baseline, rd)
                        if realized
                        else ["unrealizable"]
                    ),
                )
            )
        self.seen.update(known_settings)
        # 学習前の配備と同じ順位・マージンで診断する。Actor乱択は候補に入れない。
        slate_n = len(slate)
        audit = selection(
            records[:slate_n], prediction[:slate_n], self.offsets, config["margin"]
        )
        actors = records[slate_n:]
        rewards = []
        for row in actors:
            value = row["reward"]
            value = (
                value
                if value is not None
                else -(
                    config["outside_penalty"]
                    if row["realized"]
                    else config["invalid_penalty"]
                )
            )
            row["training_reward"] = value
            rewards.append(value)
        actor = self.update_actor(samples, rewards)
        value = dict(
            value_loss=None, value_grad=None, value_update=None, value_clipped=False
        )
        if group:
            xx, yy, rr = zip(*group.values())
            current = dict(
                x=torch.stack(xx).detach(), y=x.new_tensor(yy), rate=x.new_tensor(rr)
            )
            i = torch.randperm(len(self.value_groups))[
                : config["replay_batch"]
            ].tolist()
            costs = [
                loss(self.value, g)
                for g in [current, *(self.value_groups[j] for j in i)]
            ]
            objective = torch.stack(costs).mean()
            gradient, update = self._clip_step(objective, self.value, self.opt_value)
            value = dict(
                value_loss=float(objective.detach()),
                value_grad=gradient,
                value_update=update,
                value_clipped=gradient > config["clip"],
            )
            self.value_groups = (self.value_groups + [current])[
                -config["replay_size"] :
            ]
        # 同一Stepの重複抽選は方策勾配に残し、発見数では一度だけ数える。
        new = {r["key"]: r for r in actors if r["novel"]}
        valid = [r for r in actors if r["axes"] is not None]
        chosen = (
            records[audit["selected_candidate"]]
            if audit["selected_candidate"] is not None
            else None
        )
        rate = 100 * (baseline["bits"] / gt["bits"] - 1)
        row = dict(
            update=len(self.history) + 1,
            frame=env.entry["id"],
            voxel=env.v,
            settings=settings,
            roll_in=start is not anchor,
            starting_key=key(start),
            actions=records,
            behavior_count=len(actors),
            deployment_count=slate_n,
            families=dict(Counter(a["family"] for a in actors)),
            novel=len(new),
            positives=sum((r["reward"] or 0) > 0 for r in new.values()),
            novel_all=len({r["key"] for r in records if r["novel"]}),
            legal=sum(r["realized"] for r in actors),
            illegal=sum(not r["realized"] for r in actors),
            valid_labels=len(group),
            distinct_measured=len(known) - 1,
            outside=sum("outside_psnr" in e for r in records for e in r["excluded"]),
            excluded_labels=sum(r["axes"] is None for r in records),
            average_rate=float(np.mean([r["actual_rate"] for r in actors])),
            selected_rate=chosen["actual_rate"] if chosen is not None else rate,
            average_reward=float(np.mean([r["reward"] for r in valid]))
            if valid
            else None,
            rd_d1=float(np.mean([-r["axes"][0] for r in valid])) if valid else None,
            rd_d2=float(np.mean([-r["axes"][1] for r in valid])) if valid else None,
            **audit,
            **actor,
            **value,
        )
        self.history.append(row)
        self.adapt()
        row["next_phase"] = self.phase
        return row

    def payload(self):
        return dict(
            super().payload(),
            integrated_version=1,
            base_sha256=self.base_sha256,
            spec=self.spec,
            full_rng=rng_state(),
        )

    def load(self, payload):
        if payload.get("integrated_version") != 1 or self.spec != payload["spec"]:
            raise ValueError("統合版checkpointとモデル形式が不一致")
        super().load(payload)
        restore_rng(payload["full_rng"])


def selection(records, prediction, offsets, margin):
    k, raw = None, None
    gains = -(prediction + prediction.new_tensor(offsets)).amax(1)
    if records:
        k = int(gains.argmax())
        raw = records[k]
    chosen = k if k is not None and float(gains[k]) > margin else None
    selected = records[chosen]["reward"] if chosen is not None else 0.0
    best = max([0.0] + [r["reward"] for r in records if r["reward"] is not None])
    for i, r in enumerate(records):
        r.update(selected=i == chosen, risk_adjusted_gain=float(gains[i]))
    return dict(
        selected_candidate=chosen,
        selected_reward=selected,
        oracle_reward=best,
        regret=best - selected if selected is not None else None,
        opportunity=best > 0,
        opportunity_over_margin=best > margin,
        top_prediction_reward=None if raw is None else raw["reward"],
        estimated_best_reward=None if not records else float(gains[k]),
        selection_success=selected is not None and selected > 0,
        wrong_accept=selected is not None and selected < 0,
        unknown_accept=selected is None and chosen is not None,
        margin_reject=bool(
            raw is not None and chosen is None and (raw["reward"] or 0) > margin
        ),
        misrank=bool(best > 0 and raw is not None and (raw["reward"] or 0) <= 0),
        selection_offsets=offsets,
    )
