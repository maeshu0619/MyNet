"""Actual credit assignment for the original two-stage edit pipeline."""

import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.route9_joint.common import read_json
from experiments.route10.data import SOURCE
from experiments.route10.learning import archive_pairwise, curriculum
from experiments.route10.unified_replay import REFERENCE
from experiments.route10.proposal import Decision
from experiments.route9_rd_explore.run import get_grid
from experiments.route10.unified_run import log_quality_ratio, mse_ratio

from .inherited_policy import Decisions
from .runtime import measured_features, install_deferred_measurements


def rd_cost(curve, baseline, row):
    """Two log rate losses, with explicit fallback and no quality extrapolation."""
    com = math.log(row["bits"] / baseline["bits"])
    if row is baseline:
        return com, np.zeros(2), "keep"
    psnr = ("d1_psnr", "d2_psnr")
    quality = {k: float(row[k]) for k in psnr}
    if all(np.isfinite(v) for v in quality.values()):
        # Native JSON stores zero-error PSNR as the string "inf".
        points = dict(baseline, curve=[dict(r, **{k: float(r[k]) for k in psnr}) for r in curve])
        geom, status = log_quality_ratio(points, dict(row, **quality))
    else:
        geom = np.array([0.5 * mse_ratio(baseline, row, m) for m in ("d1", "d2")])
        status = ["mse_fallback"] * 2
    return com, geom, "+".join(status)


def utility(axes):
    # Keep both metrics in the objective and emphasize the worse one.
    return float(0.5 * np.mean(axes) + 0.5 * np.max(axes))


def outcome(state, row):
    base = next(r for r in state.gt if r["voxel_size"] == state.q)
    com, geom, status = rd_cost(state.gt, base, row)
    return dict(com=com, geom=utility(geom), measured_rd=utility(com + geom),
                d1_cost=float(com + geom[0]), d2_cost=float(com + geom[1]), status=status)


def update(model, opts, corpus, preview, name, q, seed, cfg, rng, bank, step):
    train_first = cfg["learn"] != "second"
    train_second = cfg["learn"] != "first"
    phase = sum(step >= cfg["horizon"] * boundary for boundary in (.2, .5, .8))
    epsilon = cfg["exploration"] * (1., .6, .33, .2)[phase]
    temperature = (1.25, 1.08, .95, .85)[phase]
    lr_scale = (1., 1., .65, .4)[phase]
    if cfg.get("curriculum", "inherited") == "route10":
        phase_id, epsilon, temperature, lr_scale = curriculum(
            step, cfg["horizon"], bank.get("examples", []), cfg["exploration"])
        phase = phase_id-1
    started = time.perf_counter()
    timings = {}
    env = corpus.environment(name)
    budget, cache = corpus.budget.used, env.reused_calls
    native_time = corpus.worker.profile_seconds
    native_requests = corpus.worker.profile_requests
    draw = Decisions(rng, epsilon, temperature, train_first)
    draw.anchor = cfg.get("root_anchor", 0.) > 0
    interval = cfg.get("observer_every", 0)
    sampled_observer = bool(train_first and interval and (step+1) % interval == 0)
    if sampled_observer:
        corpus.observer_draw = (int(torch.randint(2**31, (), generator=rng)), step)
        env.inputs_ready.pop(q, None)
    env.observer_logp = None
    deferred = cfg.get("intermediate_quality") == "deferred"
    old_quality = env.quality
    if deferred:
        install_deferred_measurements(env)
        skipped_before = env.skipped_quality
        env.deferred_quality, env.quality = True, False
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    try:
        with torch.set_grad_enabled(train_first):
            root, anchor, first = model.first_forward(env, q, draw)
    finally:
        corpus.observer_draw = None
        if deferred:
            env.deferred_quality, env.quality = False, old_quality
        if sampled_observer:
            env.inputs_ready.pop(q, None)
    if env.observer_logp is not None:
        draw.logp.append(env.observer_logp)
    if deferred:
        anchor = env.ensure_quality(anchor)
    timings["first_seconds"] = time.perf_counter()-started
    state = corpus.state_from(name, q, seed, root, anchor)
    scale = lr_scale
    for k, opt in opts.items():
        for group in opt.param_groups:
            group["lr"] = cfg[k + "_lr"] * scale * group.get("lr_scale", 1.)

    # Measure one sampled legal proposal, even when the selector ultimately keeps
    # the anchor. The two observed outcomes allow an exact expectation for that
    # binary selector and a separate reward for the proposal policy.
    first_outcome = outcome(state, anchor)
    second_loss = policy2 = scorer_loss = replay = torch.tensor(0.)
    entropy = 0.
    row = anchor
    sampled_quality = None
    plan = None
    selected = False
    p_edit = None
    delta = None
    new_candidate = False
    proposal_probability = None
    if train_second and q >= 1.75:
        actor, scorer = model.second["actor"], model.second["scorer"]
        decision = Decision(actor, rng, epsilon, temperature)
        memory = bank
        if cfg.get("pipeline", "legacy") == "shared":
            from experiments.route9.fast_environment import digest
            memory = bank.setdefault("anchor_replay", {}).setdefault(
                digest(get_grid(state.anchor)), {})
            if len(bank["anchor_replay"]) > 8:
                bank["anchor_replay"].pop(next(iter(bank["anchor_replay"])))
        preferred = ()
        examples = memory.get("examples", [])
        if cfg.get("curriculum") == "route10" and phase >= 2 and examples:
            best = max(examples, key=lambda r:r["reward"])
            if best["reward"] > 0 and float(torch.rand((), generator=rng)) < .65:
                preferred = best.get("source", ())
        value = state.actions().propose(decision, preferred=preferred, allow_keep=False)
        if value is not None:
            points, plan, features = value
            key = corpus.space_digest(state, points)
            tick = time.perf_counter()
            if cfg.get("pipeline", "legacy") == "shared":
                env.v = q
                candidate = env.encode(points)
                timings["candidate_actual_seconds"] = time.perf_counter()-tick
                tick = time.perf_counter()
                evidence = measured_features(state, candidate)
            else:
                evidence = preview.features(state, points, key)
                timings["candidate_preview_seconds"] = time.perf_counter()-tick
                tick = time.perf_counter()
                candidate, _, _ = corpus.measure(state, points, evidence)
            timings["candidate_features_seconds"] = time.perf_counter()-tick
            proposed = outcome(state, candidate)
            sampled_quality = {k: candidate[k] for k in ("bits", "d1_psnr", "d2_psnr")}
            axes = np.array([proposed[k] - first_outcome[k] for k in ("d1_cost", "d2_cost")])
            delta = utility(axes)
            score = scorer(evidence, features)
            logits = torch.stack((score.new_zeros(()), score.min()))
            probability = (1 - epsilon) * (logits / temperature).softmax(0) + epsilon / 2
            p_edit = float(probability[1].detach())
            selected = bool(torch.multinomial(probability.detach(), 1, generator=rng))
            row = candidate if selected else anchor
            # Both arms were measured. This gradient is the exact derivative
            # of the expected RD difference conditional on the proposed plan.
            scorer_loss = probability[1] * (100 * delta)
            label = score.new_tensor(-100 * axes)
            scorer_loss = scorer_loss + 0.15 * F.smooth_l1_loss(score, label)
            logp = torch.stack(decision.logp).sum()
            proposal_probability = float(logp.detach().exp())
            entropy = float(torch.stack(decision.entropy).mean().detach())
            pg_cost = (100 * delta) * (0.5 + 0.5 * p_edit)
            policy2 = (pg_cost - bank.get("second_ema", 0.)) * logp
            bank["second_ema"] = 0.9 * bank.get("second_ema", 0.) + 0.1 * pg_cost
            # Old candidates are comparable only while the anchor is identical.
            archive = memory.setdefault("examples", [])
            memory.setdefault("seen", set())
            new_candidate = key not in memory["seen"]
            if new_candidate:
                memory["seen"].add(key)
                archive.append(dict(id=key, reward=-100 * delta, trace=decision.trace, source=plan["source"]))
                archive.sort(key=lambda a: a["reward"], reverse=True)
                if len(archive) > 12:
                    # Keep successful actions and a measured negative for replay.
                    archive[:] = archive[:11] + archive[-1:]
            pair = archive_pairwise(actor, archive)
            replay = pair if pair is not None else replay
            second_loss = policy2 + scorer_loss + cfg["replay"] * replay
    elif not train_second:
        with torch.no_grad():
            _, pick = model.second_forward(corpus, preview, state)
        if pick is not None:
            plan = pick["plan"]
            row, _, _ = corpus.measure(state, pick["points"], pick["features"])
            selected = True

    final = outcome(state, row)
    policy1 = torch.tensor(0.)
    if draw.logp:
        # The separate stage-one Actual prevents a failed exploratory transfer
        # from dominating the credit for a good initial edit.
        signal = 0.75 * first_outcome["measured_rd"] + 0.25 * final["measured_rd"]
        if cfg.get("first_credit", "legacy") == "legacy":
            signal *= 100
        elif "first_ema" not in bank:
            # Action-independent variance reduction from old Actual measurements
            # on this train state. It neither supplies a proposal nor grades an
            # unmeasured candidate.
            old = SOURCE / "baselines" / name / str(q) / "baseline.json"
            r10 = REFERENCE / "final_allseries/points" / name / str(q) / "network/result.json"
            if old.is_file() and r10.is_file():
                prev1 = outcome(state, read_json(old)["anchor"])["measured_rd"]
                prev2 = outcome(state, read_json(r10)["row"])["measured_rd"]
                bank["first_ema"] = 0.75 * prev1 + 0.25 * prev2
        baseline = bank.get("first_ema", 0.)
        policy1 = (signal - baseline) * torch.stack(draw.logp).sum()
        bank["first_ema"] = 0.9 * baseline + 0.1 * signal

    anchor_loss = (cfg.get("root_anchor", 0.) * model.root_kl
                   if model.root_kl is not None else torch.tensor(0.))
    loss = policy1 + second_loss + anchor_loss
    if not loss.requires_grad:
        raise RuntimeError("This training width has no active inherited decisions")
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Actual policy loss")
    tick = time.perf_counter()
    loss.backward()
    grads = {}
    module_grad = {}
    for k, opt in opts.items():
        params = [p for group in opt.param_groups for p in group["params"]]
        for name, mod in getattr(model, k).items():
            squares = [float(p.grad.detach().square().sum()) for p in mod.parameters() if p.grad is not None]
            module_grad[f"{k}_{name}"] = math.sqrt(sum(squares))
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"], error_if_nonfinite=True)
        grads[k] = float(norm)
        opt.step()
    if sampled_observer:
        env.observer_logp = None
        corpus.refresh_observer()
    timings["optimizer_seconds"] = time.perf_counter()-tick
    return dict(**final, **timings, root_kl=float(model.root_kl.detach()) if model.root_kl is not None else 0.,
                anchor_loss=float(anchor_loss.detach()), loss=float(loss.detach()), pg=float((policy1 + policy2).detach()),
                policy_first=float(policy1.detach()), policy_second=float(policy2.detach()),
                scorer=float(scorer_loss.detach()), rank=float(replay.detach()),
                first_rd=first_outcome["measured_rd"], reward=-final["measured_rd"],
                root_bits=root["bits"], first_bits=anchor["bits"],
                first_d1_psnr=anchor["d1_psnr"], first_d2_psnr=anchor["d2_psnr"],
                sampled_quality=sampled_quality,
                compression_pct=100 * math.expm1(final["com"]), bits=row["bits"],
                d1_psnr=row["d1_psnr"], d2_psnr=row["d2_psnr"],
                phase=phase+1, epsilon=epsilon, temperature=temperature, entropy=entropy,
                grad_first=grads.get("first", 0.), grad_second=grads.get("second", 0.),
                grad=max(grads.values()), clip=any(v > cfg["clip"] for v in grads.values()),
                first_action={k: first["selected"][k] for k in ("family", "variant", "scope")
                              if k in first["selected"]},
                root_action=first["root"], root_probability=first["root_probability"],
                first_choices=draw.audit,
                family=plan["family"] if selected and plan else "Keep",
                second_plan=plan, second_selected=selected, second_probability=p_edit,
                candidate_rd=delta, proposal_probability=proposal_probability,
                new_plans=int(new_candidate),
                new_success=int(new_candidate and delta is not None and delta < 0),
                regret=None if delta is None else (max(0., delta) if selected else max(0., -delta)),
                improved=int(delta is not None and delta < 0), module_grad=module_grad,
                lr_first=opts["first"].param_groups[0]["lr"] if "first" in opts else 0.,
                lr_second=opts["second"].param_groups[0]["lr"] if "second" in opts else 0.,
                observer_credit=env.observer_credit if sampled_observer else None,
                intermediate_metrics_skipped=env.skipped_quality-skipped_before if deferred else 0,
                native_seconds=corpus.worker.profile_seconds-native_time,
                native_requests=corpus.worker.profile_requests-native_requests,
                new_actual=corpus.budget.used-budget, reused=env.reused_calls-cache)
