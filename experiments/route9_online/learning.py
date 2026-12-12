"""Actual候補の方策更新と採点器の回帰を分離する。"""

from collections import Counter
from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F

from experiments.route9_precision.study import compare, execute, snapshot
from .proposal import Outcome, Proposer, selected_key

MODES = {
    "fixed": (False, False),
    "structure": (False, True),
    "generator": (True, False),
    "joint": (True, True),
}


def candidate_digest(key):
    removed, added = key
    h = sha256(len(removed).to_bytes(8, "little"))
    h.update(np.asarray(removed, dtype="<i8").tobytes())
    h.update(np.asarray(added, dtype="<i8").tobytes())
    return h.hexdigest()


def exploration(phase, epsilon, temperature, broad_floor):
    return dict(
        phase=phase,
        epsilon=max(broad_floor, epsilon * (1.0, 0.70, 0.45)[phase - 1]),
        temperature=max(1.0, temperature * (1.0, 0.84, 0.69)[phase - 1]),
        sigma=(0.45, 0.28, 0.14)[phase - 1],
    )


def actor_loss(logp, rewards, previous):
    values = torch.tensor(rewards, dtype=torch.float32)
    if len(values) > 1:
        # 同じ状態から独立に引いた他の行動だけをbaselineに使う。
        baseline = (values.sum() - values) / (len(values) - 1)
    else:
        baseline = values.new_full(values.shape, previous)
    return -(torch.stack(logp) * (values - baseline)).mean()


def measure(base, anchor, observed, outside_penalty):
    axes = compare(base, anchor, observed)
    if axes is None:
        return None, -outside_penalty
    if not np.isfinite(axes).all():
        raise ValueError("等品質レートが非有限")
    return axes, -max(axes)


class Learner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.learn_generator, structure = MODES[cfg["mode"]]
        self.actor = Proposer()
        self.value = Outcome(structure)
        self.opt_actor = torch.optim.AdamW(self.actor.parameters(), lr=cfg["actor_lr"])
        self.opt_value = torch.optim.AdamW(self.value.parameters(), lr=cfg["value_lr"])
        self.phase = 1
        self.history = []
        self.archive = {}
        self.seen = set()
        self.replay = []
        self.baseline = 0.0
        self.scheduler = dict(queue=[], current=None, left=0)

    def behavior(self):
        return exploration(
            self.phase,
            self.cfg["exploration"],
            self.cfg["temperature"],
            self.cfg["broad_floor"],
        )

    @torch.no_grad()
    def select(self, view):
        chosen = view.anchor
        if not self.history:
            return chosen, {"evaluated_by_network": 1, "network_only": True}
        scored = 1
        # 推論は2巡まで。途中結果はNetwork推定だけで更新し、同じ候補を再採点しない。
        known = {selected_key(chosen): (0.0, chosen)}
        settings = dict(phase=3, epsilon=0.0, temperature=1.0, sigma=0.14)
        for round_index in range(2):
            if self.learn_generator:
                rows = [
                    self.actor.propose(view, chosen, settings, j)[0]
                    for j in range(self.cfg["inference_candidates"])
                ]
                if round_index == 0:
                    rows += view.fixed(chosen, 2)
            else:
                rows = view.fixed(chosen, self.cfg["inference_candidates"])
            candidates = {}
            for row in rows:
                key = selected_key(row)
                if key not in known:
                    candidates.setdefault(key, row)
            if not candidates:
                break
            scores = self.value(view, list(candidates.values())).amax(1).tolist()
            known.update(
                (key, (cost, row))
                for (key, row), cost in zip(candidates.items(), scores)
            )
            scored += len(candidates)
            cost, best = min(known.values(), key=lambda pair: pair[0])
            if cost >= -self.cfg["margin"] or selected_key(best) == selected_key(
                chosen
            ):
                break
            chosen = best
        return chosen, {"evaluated_by_network": scored, "network_only": True}

    def _clip_step(self, loss, model, optimizer):
        if not torch.isfinite(loss):
            raise ValueError("学習損失が非有限")
        optimizer.zero_grad()
        loss.backward()
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.cfg["clip"], error_if_nonfinite=True
            )
        )
        before = [p.detach().clone() for p in model.parameters()]
        optimizer.step()
        update = (
            sum(
                float((p.detach() - orig).square().sum())
                for p, orig in zip(model.parameters(), before)
            )
            ** 0.5
        )
        return norm, update

    def step(self, view, anchor_rd):
        env = view.env
        state = snapshot(env)
        settings = self.behavior()
        position = (env.entry["source_sha256"], env.v)
        start = view.anchor
        # 訓練専用の実測履歴。推論selectからは参照しない。
        if self.learn_generator and self.phase > 1 and position in self.archive:
            if float(torch.rand(())) < (0.55 if self.phase == 2 else 0.75):
                start = self.archive[position][1]
        count = self.cfg["proposals"]
        if self.learn_generator:
            samples = [self.actor.propose(view, start, settings) for _ in range(count)]
        else:
            rows = view.fixed(start, max(8, count))
            indices = torch.randperm(len(rows)).tolist()[:count]
            samples = [
                (rows[i], None, dict(family="fixed", amount=rows[i].get("scope", 0)))
                for i in indices
            ]
            if not samples:
                samples = [(start, None, dict(family="stop", amount=0))]
        on_policy = len(samples)
        interval = self.cfg.get("reference_every", 0)
        if (
            self.learn_generator
            and interval
            and (len(self.history) + 1) % interval == 0
        ):
            observed = {selected_key(row) for row, _, _ in samples}
            references = [
                r for r in view.fixed(start, 8) if selected_key(r) not in observed
            ]
            if references:
                check = references[int(torch.randint(len(references), ()))]
                samples.append(
                    (
                        check,
                        None,
                        dict(family="reference", amount=check.get("scope", 0)),
                    )
                )
        rows = [r for r, _, _ in samples]
        x = self.value_features(view, rows)
        with torch.no_grad():
            estimated = -self.value.model(x).amax(1)
        known = {selected_key(view.anchor): anchor_rd}
        labels, rewards, audits = [], [], []
        changed, novel, found = 0, 0, 0
        reference = []
        root_key = selected_key(view.anchor)
        for index, (r, _, details) in enumerate(samples):
            key = selected_key(r)
            if key not in known:
                known[key] = execute(env, state, r)
            rd = known[key]
            y, reward = measure(
                env.frame.base, anchor_rd, rd, self.cfg["outside_penalty"]
            )
            identifier = (position, candidate_digest(key))
            unique = identifier not in self.seen
            if index < on_policy:
                novel += int(unique and key != root_key)
                found += int(
                    unique and key != root_key and y is not None and max(y) < 0
                )
            else:
                reference.append(reward)
            changed += int(key != root_key)
            self.seen.add(identifier)
            if y is not None and reward > max(
                0.0, self.archive.get(position, (0.0,))[0]
            ):
                self.archive[position] = (reward, r)
            labels.append(y)
            rewards.append(reward)
            first = next(z for z in env.frame.base if z["voxel_size"] == env.v)
            audits.append(
                dict(
                    details,
                    bits=rd["bits"],
                    reward=reward,
                    axes=y,
                    actual_rate=100 * (rd["bits"] / first["bits"] - 1),
                    d1=rd["d1_psnr"],
                    d2=rd["d2_psnr"],
                    x0=r.get("cost", 0),
                    n0=rd.get("n0"),
                    n1=rd.get("n1"),
                    n2=rd.get("n2"),
                    ordered_x2=rd["actual"].get("low"),
                    native_gpu_mib=rd["actual"].get("peak_GPU_MiB"),
                    actual_seconds=rd.get("seconds"),
                    x2_removed=len(r.get("removed", ())),
                    x2_added=len(r.get("activated", ())),
                    locations=dict(
                        removed=r.get("removed", ()), added=r.get("activated", ())
                    ),
                )
            )
        norms = {}
        if self.learn_generator:
            loss = actor_loss(
                [p for _, p, _ in samples[:on_policy]],
                rewards[:on_policy],
                self.baseline,
            )
            gradient, update = self._clip_step(loss, self.actor, self.opt_actor)
            norms.update(
                actor_loss=float(loss.detach()),
                actor_grad=gradient,
                actor_update=update,
                actor_clipped=gradient > self.cfg["clip"],
            )
        self.baseline = 0.95 * self.baseline + 0.05 * float(
            np.mean(rewards[:on_policy])
        )
        current = [
            (a.clone(), torch.tensor(y, dtype=torch.float32))
            for a, y in zip(x, labels)
            if y is not None
        ]
        if current:
            old = [self.replay[i] for i in torch.randperm(len(self.replay))[:16]]
            v, y = map(torch.stack, zip(*(current + old)))
            output = self.value.model(v)
            value_loss = F.smooth_l1_loss(output, y, beta=0.12)
            gradient, update = self._clip_step(value_loss, self.value, self.opt_value)
            norms.update(
                value_loss=float(value_loss.detach()),
                value_grad=gradient,
                value_update=update,
                value_clipped=gradient > self.cfg["clip"],
            )
            self.replay = (self.replay + current)[-self.cfg["replay_size"] :]
        choice = (
            int(estimated.argmax())
            if float(estimated.max()) > self.cfg["margin"]
            else None
        )
        chosen_reward = rewards[choice] if choice is not None else 0.0
        row = dict(
            update=len(self.history) + 1,
            frame=env.entry["id"],
            voxel=env.v,
            settings=settings,
            roll_in=start is not view.anchor,
            novel=novel,
            positives=found,
            changed=changed,
            distinct=len(known) - 1,
            regret=max(0.0, *rewards) - chosen_reward,
            oracle_reward=max(0.0, *rewards),
            selected_reward=chosen_reward,
            estimated_best_reward=float(estimated.max()),
            selected_candidate=choice,
            average_reward=float(np.mean(rewards[:on_policy])),
            average_rate=float(np.mean([a["actual_rate"] for a in audits[:on_policy]])),
            behavior_count=on_policy,
            reference=reference,
            outside=sum(y is None for y in labels),
            families=dict(Counter(a["family"] for a in audits)),
            actions=audits,
            **norms,
        )
        self.history.append(row)
        self.adapt()
        row["next_phase"] = self.phase
        return row

    def value_features(self, view, rows):
        return view.candidates_x(rows, self.value.structure)

    def adapt(self):
        if not self.learn_generator:
            return
        window = self.cfg["window"]
        recent = self.history[-window:]
        if len(recent) < window:
            return
        diversity = len({r["frame"] for r in recent})
        novel = sum(r["novel"] for r in recent)
        found = sum(r["positives"] for r in recent)
        regret = float(np.mean([r["regret"] for r in recent]))
        begin = self.history[-window]["settings"]["phase"]
        # 一つの窓全体の結果を見てから次の移行を判断する。
        if self.phase != begin:
            return
        if self.phase == 1 and diversity >= 3 and novel >= window // 2 and found >= 2:
            self.phase = 2
        elif self.phase == 2 and found >= 3 and regret <= self.cfg["regret_target"]:
            self.phase = 3
        elif self.phase == 3 and (not found or regret > 2 * self.cfg["regret_target"]):
            self.phase = 2

    def payload(self):
        return dict(
            config=self.cfg,
            actor=self.actor.state_dict(),
            value=self.value.state_dict(),
            opt_actor=self.opt_actor.state_dict(),
            opt_value=self.opt_value.state_dict(),
            phase=self.phase,
            history=self.history,
            archive=self.archive,
            seen=self.seen,
            replay=self.replay,
            baseline=self.baseline,
            scheduler=self.scheduler,
            rng=torch.get_rng_state(),
        )

    def load(self, payload):
        if self.cfg != payload["config"]:
            raise ValueError("再開時の学習設定が不一致")
        self.actor.load_state_dict(payload["actor"])
        self.value.load_state_dict(payload["value"])
        self.opt_actor.load_state_dict(payload["opt_actor"])
        self.opt_value.load_state_dict(payload["opt_value"])
        for key in (
            "phase",
            "history",
            "archive",
            "seen",
            "replay",
            "baseline",
            "scheduler",
        ):
            setattr(self, key, payload[key])
        self.seen = {
            (position, key if isinstance(key, str) else candidate_digest(key))
            for position, key in self.seen
        }
        torch.set_rng_state(payload["rng"])
