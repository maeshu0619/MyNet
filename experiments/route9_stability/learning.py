"""実測値、合法性、Actorの更新量を区別して保存する。"""

from collections import Counter
import math

import numpy as np
import torch

from experiments.route9_online.learning import Learner as Online, candidate_digest
from experiments.route9_online.proposal import selected_key
from experiments.route9_precision.study import compare, execute, snapshot

from .proposal import Proposer, View
from .scoring import features, net, objective


def restore(env, state):
    for k, v in state.items():
        setattr(env, k, v)


def advantage(rewards, previous, rms, stabilize):
    y = torch.tensor(rewards, dtype=torch.float32)
    if len(y) > 1:
        old = (y.sum() - y) / (len(y) - 1)
    else:
        old = y.new_full(y.shape, previous)
    raw = y - old
    values = raw if not stabilize else (raw / max(0.25, rms)).clamp(-3, 3)
    return raw, values


def limitation(base, anchor, candidate):
    issues = []
    for role, row in (("anchor", anchor), ("candidate", candidate)):
        for m in ("d1", "d2"):
            ys = [r[m + "_psnr"] for r in base]
            value = row[m + "_psnr"]
            if not min(ys) <= value <= max(ys):
                issues.append(f"{role}:{m}:outside_psnr")
    return issues or ["invalid_interpolation"]


class Learner(Online):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.actor = Proposer()
        self.value = net(cfg["scorer"])
        self.opt_actor = torch.optim.AdamW(self.actor.parameters(), lr=cfg["actor_lr"])
        self.opt_value = torch.optim.AdamW(self.value.parameters(), lr=cfg["value_lr"])
        self.value_groups = []
        self.offsets = [0.0, 0.0]
        self.rms2 = 1.0
        self.visits = {}
        self.phase = cfg["start_phase"]

    def behavior(self):
        cfg = self.cfg
        b = super().behavior()
        b["packing"] = cfg["packing"]
        if cfg["actor_update"] == "stable":
            b["sigma"] = max(0.28, b["sigma"])
        return b

    def initialize(self, prior=None, scorer=None):
        if prior is not None:
            self.actor.load_state_dict(prior["actor"])
            if self.cfg["warm_archive"]:
                self.archive = prior["archive"].copy()
        if scorer is not None:
            if scorer["spec"] != self.cfg["scorer"]:
                raise ValueError("採点器の事前学習方式が不一致")
            self.value.load_state_dict(scorer["model"])
            if self.cfg["risk"]:
                self.offsets = scorer["offsets"]
        elif prior is not None and self.cfg["scorer"] == "huber":
            self.value.load_state_dict(prior["value"])

    def choose_start(self, position, anchor):
        if position not in self.archive:
            return anchor
        if self.cfg["curriculum"] == "legacy":
            if self.phase > 1 and float(torch.rand(())) < (
                0.55 if self.phase == 2 else 0.75
            ):
                return self.archive[position][1]
            return anchor
        # 成功済みの同条件では、4回のうち2～3回を局所探索に割り当てる。
        visits = self.visits.get(position, 0)
        self.visits[position] = visits + 1
        local = (visits % 4 in (0, 2)) if self.phase < 3 else (visits % 4 != 3)
        return self.archive[position][1] if local else anchor

    def rank(self, predicted):
        guessed = -(predicted + predicted.new_tensor(self.offsets)).amax(1)
        index = int(guessed.argmax())
        return (index if float(guessed[index]) > self.cfg["margin"] else None), guessed

    @torch.no_grad()
    def candidates(self, view, start, round_index=0):
        settings = dict(
            phase=3,
            epsilon=0.0,
            temperature=1.0,
            sigma=0.28,
            packing=self.cfg["packing"],
        )
        rows = (
            [
                self.actor.propose(view, start, settings, i)[0]
                for i in range(self.cfg["inference_candidates"])
            ]
            if self.learn_generator
            else []
        )
        if round_index == 0 or not self.learn_generator:
            rows.extend(
                view.fixed(
                    start,
                    2 if self.learn_generator else self.cfg["inference_candidates"],
                )
            )
        unique = {selected_key(r): r for r in rows}
        unique.pop(selected_key(view.anchor), None)
        return list(unique.values())

    @torch.no_grad()
    def select(self, view):
        if not self.history:
            return (
                view.anchor,
                dict(evaluated_by_network=1, network_only=True, proposal="protected"),
            )
        # 既存の正式評価からも合法生成Viewを利用する。
        own = not isinstance(view, View)
        if own:
            view = View(view, view.anchor)
        try:
            selected = view.anchor
            known = {}
            for i in range(2):
                rows = [
                    r
                    for r in self.candidates(view, selected, i)
                    if selected_key(r) not in known
                ]
                if not rows:
                    break
                pred = self.value.model(self.value_features(view, rows))
                known.update((selected_key(r), (r, p)) for r, p in zip(rows, pred))
                actions, predictions = zip(*known.values())
                best, guessed = self.rank(torch.stack(predictions))
                if best is None or selected_key(actions[best]) == selected_key(
                    selected
                ):
                    break
                selected = actions[best]
            prediction = known.get(selected_key(selected))
            return (
                selected,
                dict(
                    evaluated_by_network=len(known) + 1,
                    network_only=True,
                    proposal=selected.get("proposal"),
                    selection_offsets=self.offsets,
                    margin=self.cfg["margin"],
                    predicted_axes=prediction[1].tolist() if prediction else [0.0, 0.0],
                ),
            )
        finally:
            if own:
                view.close()

    def value_features(self, view, rows):
        return features(view.candidates_x(rows, True), self.cfg["scorer"])

    def update_actor(self, samples, rewards):
        stable = self.cfg["actor_update"] == "stable"
        raw, adv = advantage(rewards, self.baseline, math.sqrt(self.rms2), stable)
        sums = torch.stack([sum(parts.values()) for _, parts, _ in samples])
        out = {}
        if self.cfg["trace_grad"]:
            for name in ("family", "amount", "where", "layout"):
                paths = [
                    (-v * parts[name]) / len(samples)
                    for (_, parts, _), v in zip(samples, adv)
                    if name in parts
                ]
                if paths:
                    gradients = torch.autograd.grad(
                        sum(paths),
                        tuple(self.actor.parameters()),
                        retain_graph=True,
                        allow_unused=True,
                    )
                    out["actor_grad_" + name] = math.sqrt(
                        sum(float(x.square().sum()) for x in gradients if x is not None)
                    )
        loss = -(sums * adv).mean()
        no_signal = not bool(adv.abs().max())
        # 同報酬の比較だけなら、AdamWのモーメントで方策を動かさない。
        norm, update = (
            (0.0, 0.0)
            if stable and no_signal
            else self._clip_step(loss, self.actor, self.opt_actor)
        )
        self.baseline = 0.95 * self.baseline + 0.05 * float(np.mean(rewards))
        self.rms2 = 0.95 * self.rms2 + 0.05 * float(raw.square().mean())
        return dict(
            out,
            actor_loss=float(loss.detach()),
            actor_grad=norm,
            actor_update=update,
            actor_clipped=norm > self.cfg["clip"],
            actor_no_signal=no_signal,
            advantage=adv.tolist(),
            raw_advantage=raw.tolist(),
            running_rms=math.sqrt(self.rms2),
        )

    def step(self, view, anchor_rd):
        env = view.env
        state = snapshot(env)
        settings = self.behavior()
        pos = (env.entry["source_sha256"], env.v)
        start = (
            self.choose_start(pos, view.anchor) if self.learn_generator else view.anchor
        )
        cfg = self.cfg
        settings["archive_local"] = (
            start is not view.anchor and cfg["curriculum"] == "paired"
        )
        if self.learn_generator:
            samples = [
                self.actor.propose(view, start, settings)
                for _ in range(cfg["proposals"])
            ]
        else:
            fixed = view.fixed(start, max(8, cfg["proposals"]))
            samples = [
                (fixed[j], None, dict(family="fixed", realized=True))
                for j in torch.randperm(len(fixed))[: cfg["proposals"]].tolist()
            ]
            if not samples:
                samples = [(start, None, dict(family="stop", realized=True))]
        count = len(samples)
        step = len(self.history) + 1
        if (
            self.learn_generator
            and cfg["reference_every"]
            and step % cfg["reference_every"] == 0
        ):
            known = {selected_key(r) for r, _, _ in samples}
            fixed = [r for r in view.fixed(start, 8) if selected_key(r) not in known]
            if fixed:
                samples.append(
                    (
                        fixed[int(torch.randint(len(fixed), ()))],
                        None,
                        dict(family="reference", realized=True),
                    )
                )
        candidates = [r for r, _, _ in samples]
        x = self.value_features(view, candidates)
        with torch.no_grad():
            estimate = self.value.model(x)
        root_key = selected_key(view.anchor)
        known = {root_key: anchor_rd}
        actual, policy_rewards, audits = [], [], []
        labels, positives, novel = [], 0, 0
        gt = next(r for r in env.frame.base if r["voxel_size"] == env.v)
        for i, (r, _, decision) in enumerate(samples):
            key = selected_key(r)
            valid = decision.get("realized", True)
            if key not in known:
                known[key] = execute(env, state, r)
            rd = known[key]
            axes = compare(env.frame.base, anchor_rd, rd)
            actual_reward = -max(axes) if axes is not None else None
            reward = (
                actual_reward if actual_reward is not None else -cfg["outside_penalty"]
            )
            # 合成不能は提案失敗として記録し、実測fallbackのラベルと分ける。
            learning_reward = (
                reward
                if valid or cfg["packing"] == "legacy"
                else min(reward, 0.0) - cfg["invalid_penalty"]
            )
            if i < count:
                policy_rewards.append(learning_reward)
            identifier = pos, candidate_digest(key)
            is_new = valid and key != root_key and identifier not in self.seen
            if valid:
                self.seen.add(identifier)
                if actual_reward is not None and actual_reward > max(
                    0.0, self.archive.get(pos, (0.0,))[0]
                ):
                    self.archive[pos] = (actual_reward, r)
            novel += int(i < count and is_new)
            positives += int(
                i < count and is_new and actual_reward is not None and actual_reward > 0
            )
            labels.append(axes if valid else None)
            actual.append(actual_reward if valid else None)
            audits.append(
                dict(
                    decision,
                    index=i,
                    policy=i < count,
                    key=identifier[1],
                    predicted_axes=estimate[i].tolist(),
                    axes=axes,
                    reward=actual_reward,
                    training_reward=learning_reward,
                    excluded=(
                        limitation(env.frame.base, anchor_rd, rd)
                        if axes is None
                        else []
                    )
                    + ([] if valid else ["unrealizable"]),
                    bits=rd["bits"],
                    d1=rd["d1_psnr"],
                    d2=rd["d2_psnr"],
                    actual_rate=100 * (rd["bits"] / gt["bits"] - 1),
                    n0=rd.get("n0"),
                    n1=rd.get("n1"),
                    n2=rd.get("n2"),
                    x0=r.get("cost", 0),
                    x2_removed=len(r.get("removed", ())),
                    x2_added=len(r.get("activated", ())),
                    locations=dict(
                        removed=r.get("removed", ()), added=r.get("activated", ())
                    ),
                    ordered_x2=rd["actual"].get("low"),
                    actual_seconds=rd.get("seconds"),
                )
            )
        gradients = (
            self.update_actor(samples[:count], policy_rewards)
            if self.learn_generator
            else {}
        )
        usable = [i for i, y in enumerate(labels) if y is not None]
        # invalid候補は生成時点で選択対象から除外する。品質範囲外は実測時だけ判明する。
        selectable = [i for i, a in enumerate(audits) if a.get("realized", True)]
        picked, guessed = (
            self.rank(estimate[selectable]) if selectable else (None, torch.empty(0))
        )
        choice = selectable[picked] if picked is not None else None
        selected = actual[choice] if choice is not None else 0.0
        for d in audits:
            i = d["index"]
            d["selected"] = i == choice
            d["risk_adjusted_gain"] = (
                float(guessed[selectable.index(i)]) if i in selectable else None
            )
        if usable:
            target = torch.tensor([labels[i] for i in usable], dtype=torch.float32)
            current = (x[usable].clone(), target)
            replay = [
                self.value_groups[i]
                for i in torch.randperm(len(self.value_groups))[:12]
            ]
            costs = [
                objective(self.value.model(v), y, cfg["scorer"])
                for v, y in [current, *replay]
            ]
            value_loss = torch.stack(costs).mean()
            norm, mod = self._clip_step(value_loss, self.value, self.opt_value)
            gradients.update(
                value_loss=float(value_loss.detach()),
                value_grad=norm,
                value_update=mod,
                value_clipped=norm > cfg["clip"],
            )
            self.value_groups = (self.value_groups + [current])[-cfg["replay_size"] :]
        best = max(0.0, *(v for v in actual if v is not None), 0.0)
        out = dict(
            update=step,
            frame=env.entry["id"],
            voxel=env.v,
            settings=settings,
            roll_in=start is not view.anchor,
            starting_candidate=candidate_digest(selected_key(start)),
            novel=novel,
            positives=positives,
            changed=sum(a["key"] != candidate_digest(root_key) for a in audits),
            distinct=len(known) - 1,
            regret=best - selected if selected is not None else None,
            oracle_reward=best,
            selected_reward=selected,
            selected_candidate=choice,
            selection_offsets=self.offsets,
            estimated_best_reward=float(guessed.max()) if guessed.numel() else None,
            margin=cfg["margin"],
            average_reward=float(
                np.mean(
                    [a["reward"] for a in audits[:count] if a["reward"] is not None]
                )
            )
            if any(a["reward"] is not None for a in audits[:count])
            else None,
            average_rate=float(np.mean([a["actual_rate"] for a in audits[:count]])),
            actor_training_reward=float(np.mean(policy_rewards)),
            behavior_count=count,
            reference=[a["reward"] for a in audits[count:]],
            outside=sum(a["axes"] is None for a in audits),
            valid_labels=len(usable),
            families=dict(Counter(a["family"] for a in audits)),
            actions=audits,
            **gradients,
        )
        self.history.append(out)
        self.adapt()
        out["next_phase"] = self.phase
        restore(env, state)
        return out

    def adapt(self):
        if not self.learn_generator:
            return
        window = self.cfg["window"]
        recent = self.history[-window:]
        if len(recent) < window or recent[0]["settings"]["phase"] != self.phase:
            return
        found = sum(r["positives"] for r in recent)
        opportunities = [
            r for r in recent if r["oracle_reward"] > 0 and r["regret"] is not None
        ]
        regret = (
            float(np.mean([r["regret"] for r in opportunities]))
            if opportunities
            else math.inf
        )
        if (
            self.phase == 1
            and found >= 2
            and len({(r["frame"], r["voxel"]) for r in recent}) >= 3
        ):
            self.phase = 2
        elif (
            self.phase == 2
            and len(opportunities) >= 3
            and regret <= self.cfg["regret_target"]
            and any(r["selected_reward"] > 0 for r in opportunities)
        ):
            self.phase = 3
        elif self.phase == 3 and (not found or regret > 2 * self.cfg["regret_target"]):
            self.phase = 2

    def payload(self):
        return dict(
            super().payload(),
            value_groups=self.value_groups,
            offsets=self.offsets,
            rms2=self.rms2,
            visits=self.visits,
            stability_version=1,
        )

    def load(self, payload):
        if payload.get("stability_version") != 1:
            raise ValueError("既存Online checkpointは--warm-actorで指定してください")
        super().load(payload)
        for key in ("value_groups", "offsets", "rms2", "visits"):
            setattr(self, key, payload[key])
