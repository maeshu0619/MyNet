"""Actual方策勾配と合法な完了Planの順位学習。"""

from collections import defaultdict
import random

import numpy as np
import torch
from torch.nn import functional as F

from .proposal import Actor, Decision
from .preview import Scorer

OPTIMIZER_VERSION = 2


def archive_pairwise(actor, memory):
    if len(memory) < 2:
        return None
    best = max(memory, key=lambda v: v["reward"])
    worst = min(memory, key=lambda v: v["reward"])
    margin = min(2.0, best["reward"] - worst["reward"])
    if margin <= 1e-8:
        return None
    return margin * F.softplus(
        actor.replay(worst["trace"]) - actor.replay(best["trace"])
    )


def curriculum(step, horizon, archive, requested, coverage=False):
    ratio = step / max(horizon, 1)
    phase = sum(ratio >= boundary for boundary in (0.2, 0.5, 0.8)) + 1
    epsilon, temperature, lr_scale = (
        (0.45, 1.35, 1.0),
        (0.26, 1.1, 1.0),
        (0.15, 0.9, 0.7),
        (0.08, 0.8, 0.4),
    )[phase - 1]
    if coverage:
        # 初期に広く試し、終盤も探索余地を残す。Phaseの境界で確率を急変させない。
        knots = (0.0, 0.2, 0.5, 0.8, 1.0)
        epsilon = (
            float(np.interp(ratio, knots, (1.0, 0.72, 0.40, 0.20, 0.12))) * requested
        )
        temperature = float(np.interp(ratio, knots, (1.5, 1.25, 1.05, 0.90, 0.80)))
    # 停滞が十分観測された条件だけ広げ直す。最低探索率を維持する。
    if (
        phase >= 3
        and len(archive) >= 8
        and not any(v["reward"] > 0 for v in archive[-8:])
    ):
        epsilon = max(epsilon, 0.24 * requested / 0.45 if coverage else 0.24)
    if coverage:
        return phase, min(1.0, epsilon), temperature, lr_scale
    return phase, min(1.0, epsilon * requested / 0.45), temperature, lr_scale


class Learner:
    def __init__(self, seed, lr):
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.actor = Actor()
        self.scorer = Scorer()
        self.optimizer = torch.optim.AdamW(
            list(self.actor.parameters()) + list(self.scorer.parameters()), lr=lr
        )
        self.rng = torch.Generator().manual_seed(seed)
        self.history = []
        self.archive = {}
        self.seen = {}
        self.baseline = {}
        self.source_visits = {}
        self.lr = lr

    def state_dict(self):
        return dict(
            optimizer_version=OPTIMIZER_VERSION,
            actor=self.actor.state_dict(),
            scorer=self.scorer.state_dict(),
            optimizer=self.optimizer.state_dict(),
            torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),
            rng=self.rng.get_state(),
            history=self.history,
            archive=self.archive,
            seen=self.seen,
            baseline=self.baseline,
            source_visits=self.source_visits,
        )

    def load_state_dict(self, state):
        for name in ("actor", "scorer", "optimizer"):
            getattr(self, name).load_state_dict(state[name])
        self.rng.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
        self.history, self.archive, self.seen, self.baseline = (
            state[k] for k in ("history", "archive", "seen", "baseline")
        )
        self.source_visits = state.get("source_visits", {})

    def sample(self, corpus, preview, state, decision, group, prefer):
        proposed = state.actions().propose(decision, preferred=prefer)
        zero = torch.zeros(())
        if proposed is None:
            plan = dict(
                family="Keep",
                level=0,
                source=[],
                destination=[],
                amount=0,
                placement=[],
                cost=0,
            )
            return state.anchor, plan, [0.0, 0.0], "keep", False, zero
        points, plan, x = proposed
        identity = corpus.space_digest(state, points)
        evidence = preview.features(state, points, identity)
        row, axes, status = corpus.measure(state, points, evidence)
        seen = self.seen.setdefault(group, set())
        novel = identity not in seen
        seen.add(identity)
        if axes is None:
            return row, plan, axes, status, novel, zero
        loss = F.smooth_l1_loss(
            self.scorer(evidence, x),
            torch.tensor([-v for v in axes], dtype=torch.float32),
        )
        if novel:
            memory = self.archive[group]
            memory.append(
                dict(
                    id=identity,
                    reward=-max(axes),
                    trace=decision.trace,
                    source=plan["source"],
                )
            )
            if len(memory) > 16:
                best = max(memory, key=lambda m: m["reward"])
                memory[:] = [best] + [m for m in memory if m is not best][-15:]
        return row, plan, axes, status, novel, loss

    def update(self, corpus, preview, state, config):
        step = len(self.history)
        group = f"{state.name}/{state.q}"
        memory = self.archive.setdefault(group, [])
        profile = config.get("curriculum", "legacy")
        coverage = profile in ("coverage", "spatial")
        phase, eps, temp, lr_scale = curriculum(
            step, config["schedule_steps"], memory, config["exploration"], coverage
        )
        ref = max(memory, key=lambda m: m["reward"]) if memory else None
        prefer = (
            ref["source"]
            if phase >= 3
            and ref is not None
            and ref["reward"] > 0
            and float(torch.rand((), generator=self.rng)) < 0.65
            else ()
        )
        visits = (
            self.source_visits.setdefault(group, {})
            if coverage and phase <= 2
            else None
        )
        source_bins = 4 if profile == "spatial" else 0
        decision = Decision(
            self.actor, self.rng, eps, temp, visits=visits, source_bins=source_bins
        )
        row, plan, axes, status, novel, sl = self.sample(
            corpus, preview, state, decision, group, prefer
        )
        secondary = None
        if config["rank_every"] and (step + 1) % config["rank_every"] == 0:
            # 別標本は同一状態の順位対照。主標本の方策勾配には混ぜない。
            second = Decision(
                self.actor, self.rng, eps, temp, visits=visits, source_bins=source_bins
            )
            _, _, second_axes, second_status, second_novel, second_sl = self.sample(
                corpus, preview, state, second, group, ()
            )
            sl = (sl + second_sl) / 2
            secondary = dict(
                axes=second_axes, status=second_status, new_candidate=second_novel
            )
        reward = float(-max(axes)) if axes is not None else -1.0
        utility = float(np.clip(reward, -3.0, 3.0))
        scorer_loss = sl
        before_ref = (
            float(self.actor.replay(ref["trace"]).detach().exp())
            if ref is not None and ref["reward"] > 0
            else None
        )
        entropy = torch.stack(decision.entropy).mean()
        action_logp = torch.stack(decision.logp).sum()
        anchor = self.baseline.get(group, 0.0)
        self.baseline[group] = 0.85 * anchor + 0.15 * utility
        pg = -(utility - anchor) * action_logp
        rank, retain = 0 * action_logp, 0 * action_logp
        objective = config["objective"]
        # 試験版では計測済みの全状態を等重みで使う。順位比較は各状態内に限る。
        pair_groups = sorted(self.archive) if objective == "replay" else [group]
        ranks = [archive_pairwise(self.actor, self.archive[key]) for key in pair_groups]
        ranks = [value for value in ranks if value is not None]
        if ranks:
            rank = torch.stack(ranks).mean() if len(ranks) > 1 else ranks[0]
        if memory:
            best = max(memory, key=lambda x: x["reward"])
            if best["reward"] > 0:
                retain = -self.actor.replay(best["trace"])
        modes = {
            "pg": (1.0, 0.0, 0.0),
            "pairs": (0.0, 1.0, 0.0),
            "hybrid": (1.0, 0.35, 0.06),
            "replay": (1.0, 0.35, 0.06),
        }
        wp, wr, wt = modes[objective]
        if phase >= 3:
            wt *= 1.5
        loss = wp * pg + wr * rank + wt * retain - 0.02 * entropy + scorer_loss
        # 未使用のTensorにはAdamのmomentum/decayを適用しない。
        # 前Stepの.grad有無に依存しないため、復元直後も同じ計算になる。
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        metrics = {}
        for key, model in (("actor", self.actor), ("scorer", self.scorer)):
            norms = [
                (p.grad.detach() ** 2).sum()
                for p in model.parameters()
                if p.grad is not None
            ]
            metrics[key + "_grad"] = (
                float(torch.stack(norms).sum().sqrt()) if norms else 0.0
            )
        params = list(self.actor.parameters()) + list(self.scorer.parameters())
        grad = float(
            torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
        )
        lr = self.lr * lr_scale
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.optimizer.step()
        gt = next(a for a in state.gt if a["voxel_size"] == state.q)
        return dict(
            plan,
            **metrics,
            phase=phase,
            epsilon=eps,
            temperature=temp,
            lr=lr,
            d1=row["d1_psnr"],
            d2=row["d2_psnr"],
            bits=row["bits"],
            baseline_bits=gt["bits"],
            compression_pct=100 * (row["bits"] / gt["bits"] - 1),
            reward=reward,
            axes=axes,
            reward_status=status,
            loss=float(loss.detach()),
            pg=float(pg.detach()),
            rank=float(rank.detach()),
            retain=float(retain.detach()),
            scorer=float(scorer_loss.detach()),
            entropy=float(entropy.detach()),
            policy_probability=float(action_logp.detach().exp()),
            grad=grad,
            clip=int(grad > 2.0),
            focus=bool(prefer),
            secondary=secondary,
            retain_prob_before=before_ref,
            retain_prob_after=(
                float(self.actor.replay(ref["trace"]).detach().exp())
                if before_ref is not None
                else None
            ),
            new_candidate=int(novel),
            improved=int(reward > 0 and status == "actual"),
            candidate_mean=float(np.mean([m["reward"] for m in memory]))
            if memory
            else None,
            candidate_best=float(max(m["reward"] for m in memory)) if memory else None,
            **({"rank_states": len(ranks)} if objective == "replay" else {}),
        )


def task(records, step, seed, widths):
    groups = defaultdict(list)
    for name, record in records.items():
        groups[record["entry"]["dataset"]].extend(
            (name, q) for q in widths if q in record["entry"]["voxels"]
        )
    sets = [v for _, v in sorted(groups.items()) if v]
    group = sets[step % len(sets)]
    position = step // len(sets)
    cycle, offset = divmod(position, len(group))
    ids = np.random.default_rng(seed + 1009 * cycle + (step % len(sets))).permutation(
        len(group)
    )
    return group[int(ids[offset])]
