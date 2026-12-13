"""Actualの比較からWhere・Amountと配置のcreditを分離する。"""

from collections import defaultdict
from math import sqrt

import torch

from experiments.route9_integrated.learning import (
    Learner as Integrated,
    key,
    local,
    restore,
)
from experiments.route9_online.proposal import FAMILIES, cells_of
from experiments.route9_precision.study import compare, execute, snapshot


def leave_one_out(values):
    return values - (values.sum() - values) / (len(values) - 1)


def utility(reward, start, unit=1.0):
    # 実測の順序を保持したまま、極端な負例が他の成分を支配しにくい目的を使う。
    return unit * ((reward - start) / 0.25).tanh()


def credit_parts(samples, behavior, layout):
    losses = defaultdict(list)
    for i, (_, parts, _) in enumerate(samples):
        for name, logp in parts.items():
            weight = layout[i] if name == "layout" else behavior[i]
            losses[name].append(-weight * logp / len(samples))
    return {name: sum(parts) for name, parts in losses.items()}


class Learner(Integrated):
    def load(self, payload):
        super().load(payload)
        self.base_sha256 = payload["base_sha256"]

    def step_online(self, view, baseline):
        self._view = view
        self._base = baseline
        self._root_state = snapshot(view.env)
        self._controls = []
        self._paired_rows = []
        try:
            row = super().step_online(view, baseline)
            if self._paired_rows:
                x, y, rate = zip(*self._paired_rows)
                group = dict(
                    x=torch.stack(x).detach(),
                    y=torch.tensor(y, dtype=torch.float32),
                    rate=torch.tensor(rate, dtype=torch.float32),
                )
                self.value_groups = (self.value_groups + [group])[
                    -self.cfg["replay_size"] :
                ]
            row["layout_controls"] = self._controls
            row["layout_replay_labels"] = len(self._paired_rows)
            return row
        finally:
            self._view = self._base = self._root_state = None
            self._controls = self._paired_rows = None

    def _deterministic_plan(self, audit):
        view = self._view
        start = self._start
        context = self.actor.context(view.context(start))
        onehot = context.new_zeros(len(FAMILIES))
        family = audit["family"]
        onehot[FAMILIES.index(family)] = 1
        amount = audit["amount"]
        mag = context.new_tensor([amount]).log1p() / 5
        c = torch.cat(
            (
                context,
                onehot,
                mag,
                view.cell_tensor([tuple(audit["where"])], cells_of(start))[0],
            )
        )
        weights = self.actor.layout(c).tanh().numpy()
        center = tuple(audit["where"])
        if family == "spread":
            groups = view.spread_mask(start, (amount,))[amount]
            return view.spread(start, amount, center, weights, groups)
        action = view.materialize(start, family, amount, center, weights)
        if action is None:
            return None
        old, new = cells_of(start), cells_of(action)
        realized = (
            len(action.get("add", ())) - len(start.get("add", ()))
            if family in ("repair", "add")
            else len(old - new)
            if family == "trim"
            else len(new - old)
        )
        return action if realized == amount else None

    @torch.no_grad()
    def _layout_baselines(self, samples):
        view, env, anchor = self._view, self._view.env, self._base
        state = self._root_state
        end = snapshot(env)
        known = {key(view.anchor): anchor}
        known_rows = set()
        out = []
        try:
            for _, parts, audit in samples:
                if "layout" not in parts:
                    out.append(0.0)
                    continue
                restore(env, state)
                action = self._deterministic_plan(audit)
                if action is None:
                    reward = -self.cfg["invalid_penalty"]
                    details = {"realized": False}
                else:
                    fingerprint = key(action)
                    if fingerprint not in known:
                        known[fingerprint] = execute(env, state, action)
                    rd = known[fingerprint]
                    y = compare(env.frame.base, anchor, rd)
                    reward = -max(y) if y is not None else -self.cfg["outside_penalty"]
                    details = dict(
                        realized=True, key=fingerprint, axes=y, bits=rd["bits"]
                    )
                    if (
                        y is not None
                        and local(view, action)
                        and fingerprint not in known_rows
                    ):
                        restore(env, state)
                        rate = (
                            100
                            * torch.tensor(
                                rd["bits"] / anchor["bits"], dtype=torch.float64
                            )
                            .log()
                            .item()
                        )
                        self._paired_rows.append((view.vectors([action])[0], y, rate))
                        known_rows.add(fingerprint)
                out.append(reward)
                self._controls.append(
                    dict(
                        details,
                        family=audit["family"],
                        amount=audit["amount"],
                        where=audit["where"],
                        baseline_reward=reward,
                    )
                )
            return torch.tensor(out, dtype=torch.float32)
        finally:
            restore(env, end)

    def update_actor(self, samples, rewards):
        method = self.cfg["strategy"]
        if method == "legacy":
            return super().update_actor(samples, rewards)
        reward = torch.tensor(rewards, dtype=torch.float32)
        # 同じ開始Planを基準にする。Archiveは選択時点の記録から読む。
        start = self._start_reward
        # bounded/controlは原点付近の傾きを1にして、微小RD差の単位を維持する。
        unit = 1.0 if method == "robust" else 0.25
        values = utility(reward, start, unit)
        behavior = leave_one_out(values)
        layout = (
            values - utility(self._layout_baselines(samples), start, unit)
            if method == "control"
            else behavior
        )
        costs = credit_parts(samples, behavior, layout)
        loss = sum(costs.values())
        log = {}
        if self.cfg["trace_grad"]:
            for component, cost in costs.items():
                grads = torch.autograd.grad(
                    cost,
                    tuple(self.actor.parameters()),
                    retain_graph=True,
                    allow_unused=True,
                )
                log["actor_grad_" + component] = sqrt(
                    sum(float(g.square().sum()) for g in grads if g is not None)
                )
        has_signal = bool(behavior.abs().max()) or any(
            "layout" in sample[1] and bool(layout[i])
            for i, sample in enumerate(samples)
        )
        grad, update = (
            self._clip_step(loss, self.actor, self.opt_actor)
            if has_signal
            else (0.0, 0.0)
        )
        raw = leave_one_out(reward)
        self.baseline = 0.95 * self.baseline + 0.05 * float(reward.mean())
        self.rms2 = 0.95 * self.rms2 + 0.05 * float(raw.square().mean())
        return dict(
            log,
            actor_loss=float(loss.detach()),
            actor_grad=grad,
            actor_update=update,
            actor_clipped=grad > self.cfg["clip"],
            actor_no_signal=not has_signal,
            advantage=behavior.tolist(),
            layout_advantage=layout.tolist(),
            raw_advantage=raw.tolist(),
            running_rms=sqrt(self.rms2),
            start_reward=start,
        )

    def choose_start(self, position, anchor):
        self._start = super().choose_start(position, anchor)
        self._start_reward = (
            self.archive[position][0] if self._start is not anchor else 0.0
        )
        return self._start
