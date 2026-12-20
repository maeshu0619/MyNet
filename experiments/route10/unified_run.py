"""Train on Actual rate/distortion from a quantized input, with no fixed editor."""

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch

from experiments.route6_diagnosis.analyze import matched
from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route8.adapter import Reference, physical_record
from experiments.route8.rd import curves
from experiments.route9.array_ops import unique_rows
from experiments.route9.fast_worker import FastWorker
from experiments.route9.run import atomic_json
from experiments.route9_allseries.baseline import freeze, ROLE
from experiments.route9_count_joint.collect import SIDE, signature
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import worker_for
from experiments.route9_joint_prediction.formal import sr
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_online.run import Budget, LimitReached, lock
from utils.bdrate.io import read_vertices, sha256, write_geometry

from .evaluation import export_inference, pair
from .learning import task
from .monitor import episodes, log, new_run, plot, publish_logs, repair_log, save_csv
from .plan_policy import schedule
from .plan_run import PlanCorpus
from .preview import Preview, geometry
from .unified_policy import Decisions, EditSpace, FAMILIES, Policy
from .unified_replay import COHORT, REFERENCE, formal_records, grid


SCHEMA = "route10-unified-rd-v1"
METRICS = ("d1", "d2")
EXTRA = ("com", "geom", "measured_rd", "proposal_best", "regret", "new_plans",
         "new_success", "kept_previous_best", "actor_loss", "selector_loss", "action_count",
         *(f"selected_{family}" for family in FAMILIES))


def log_quality_ratio(base, result):
    axes, flags = [], []
    reference_bits = base["bits"]
    for metric in METRICS:
        q = result[metric + "_psnr"]
        try:
            limits = [r[metric + "_psnr"] for r in base["curve"]
                      if np.isfinite(r[metric + "_psnr"])]
            lo, hi = min(limits), max(limits)
            if np.isnan(q) or q == -np.inf:
                raise ValueError("PSNR has no valid quality coordinate")
            quality = min(max(q, lo), hi)
            bounded = dict(result, **{metric + "_psnr": quality})
            bits = matched(base["curve"], bounded, metric, "pchip")["GT_bits_at_quality"]
            if bits is None:
                raise ValueError("No finite equal-quality rate")
            # Clipped endpoints are labelled explicitly. Below-range PSNR is penalized.
            value = -np.log(bits / reference_bits) + 0.10 * max(lo - q, 0)
            flags.append("measured" if q == quality else "censored")
        except ValueError:
            value = 0.5 * mse_ratio(base, result, metric)
            flags.append("mse_fallback")
        axes.append(float(value))
    return np.asarray(axes), flags


def mse_ratio(base, result, metric):
    before, after = [row[metric + "_mse"] for row in (base, result)]
    if not np.all(np.isfinite([before, after])) or min(before, after) < 0:
        raise ValueError(f"Invalid Actual {metric} MSE")
    return float(np.log(max(after, 1e-12)) - np.log(max(before, 1e-12)))


def sampled_cd(before, after):
    left, right = [x[np.linspace(0, len(x) - 1, min(len(x), 4096), dtype=int)]
                   for x in (before, after)]
    forward = cKDTree(after).query(left)[0]
    reverse = cKDTree(before).query(right)[0]
    scale = max(float(np.linalg.norm(np.ptp(before, axis=0))), 1.0)
    return float((forward.mean() + reverse.mean()) / scale)


def rd_terms(baseline, row, objective, cd=None):
    com = float(np.log(row["bits"] / baseline["bits"]))
    if objective == "cd":
        geom = float(cd)
        return dict(com=com, geom=geom, rd=float(np.expm1(com) + geom), status="cd_fit_proxy")
    if objective == "mse":
        axes = np.asarray([0.5 * mse_ratio(baseline, row, m) for m in METRICS])
        flags = ["mse"] * 2
    else:
        axes, flags = log_quality_ratio(baseline, row)
    geom = float(axes.max() if objective == "worst" else axes.mean())
    return dict(com=com, geom=geom, rd=com + geom, status="+".join(flags))


class Benchmark:
    exact_rate = PlanCorpus.exact_rate

    def __init__(self, root, budget, cfg, reuse, registered=True):
        self.root, self.cfg = root, cfg
        if registered:
            roster = json.loads((COHORT / "cohort.json").read_text())["records"]
            groups = {k: {n: r for n, r in roster.items() if ROLE[n] == k}
                      for k in ("train", "internal", "calibration")}
            self.groups = dict(groups, **formal_records())
            freeze(root / "split.json", self.groups)
        native_dir = root / f"native_{time.time_ns()}"
        self.worker = (worker_for(native_dir) if cfg.get("backend") == "hybrid"
                       else FastWorker(native_dir, backend="cpu", threads=2))
        self.budget = Budget(root / "actual_budget.json", budget)
        self.envs = None
        if registered:
            self.envs = Environments(
                root, self.worker, self.budget, tuple(reuse) + (
                    COHORT, REFERENCE, Path((REFERENCE / "verified_run.txt").read_text().strip()),
                )
            )
        self.sr_worker = None
        self.reuse = reuse
        self.states = OrderedDict()
        self.originals = OrderedDict()

    def close(self):
        if self.sr_worker:
            self.sr_worker.close()
        if hasattr(self, "rate_preview"):
            self.rate_preview.close()
        if self.envs is not None:
            self.envs.close()
        self.worker.close()

    def state(self, group, name, q):
        key = group, name, q
        if key not in self.states:
            record = self.groups[group][name]
            native = COHORT / "baselines" / name
            if native.is_dir() and group not in ("fixed", "development"):
                curve = [json.loads((native / str(w) / "baseline.json").read_text())["native"]
                         for w in record["entry"]["voxels"]]
            else:
                curve = baseline_rows(record)
            base = dict(next(row for row in curve if row["voxel_size"] == q), curve=curve)
            if group in ("fixed", "development") and base.get("native_contract", self.worker.contract) != self.worker.contract:
                raise ValueError("Formal validation must use the baseline's Native contract")
            pts = grid(base, record, self.original(record) if not base.get("grid") else None)
            if "low" not in base["actual"]:
                # Canonical historical baseline rows predate storage of ordered X2.
                # Restore the metadata using the original side stream and exact rate preview.
                bits, low = self.base_rate(pts, self.root / "baseline_rate" / name / str(q))
                if bits != base["bits"]:
                    raise ValueError("Restored baseline rate differs from the recorded stream length")
                side = Path(base["actual"]["streams"][1]).read_bytes()
                n0, n1 = struct.unpack_from("<QQ", side, SIDE.size)
                base = dict(base, n0=n0, n1=n1, actual=dict(base["actual"], low=str(low)))
            state = SimpleNamespace(name=name, record=record, q=q, anchor=base,
                                    gt=curve, sig=signature(base), plan_grid=pts)
            state.baseline_x2 = unique_rows(np.load(base["actual"]["low"])[:, 1:])
            context_path = base["actual"].get("native_context")
            origin = np.asarray(state.sig["origin"])
            if context_path:
                with np.load(context_path) as f:
                    context = f["coords"], f["probability"]
            else:
                coords = np.unique((pts - origin) // 4, axis=0)
                context = coords, np.full(len(coords), 0.5)
            state.actions = EditSpace(pts, context, origin, q, base["bits"], self.cfg["seed"],
                                      self.cfg.get("global_count", False), self.cfg.get("balanced_count", False))
            if len(self.states) >= 4:
                self.states.popitem(last=False)
            self.states[key] = state
        self.states.move_to_end(key)
        return self.states[key]

    def original(self, record):
        key = record["entry"]["source"]
        if key not in self.originals:
            if len(self.originals) >= 2:
                self.originals.popitem(last=False)
            self.originals[key] = read_vertices(key)[0]
        self.originals.move_to_end(key)
        return self.originals[key]

    def base_rate(self, points, folder):
        folder.mkdir(parents=True, exist_ok=True)
        source, order, rate = folder / "grid.ply", folder / "order.npy", folder / "bits.json"
        if rate.is_file() and order.is_file():
            return json.loads(rate.read_text()), order
        write_geometry(source, points)
        if not hasattr(self, "rate_preview"):
            self.rate_preview = Preview(self.root)
            self.rate_preview.start(direct_sr=False)
        self.rate_preview.proc.stdin.write(json.dumps([str(source), str(order)]) + "\n")
        self.rate_preview.proc.stdin.flush()
        bits = self.rate_preview.reply()["result"]["predicted_bits"]
        atomic_json(rate, bits)
        return bits, order

    def prepare_ply(self, source, q, folder):
        if not np.isfinite(q) or q <= 0:
            raise ValueError("Voxel size must be finite and positive")
        original = read_vertices(source)[0]
        if len(original) < 128:
            raise ValueError("SparsePCGC inference requires at least 128 source points")
        entry = dict(source=str(source.resolve()), origin=np.minimum(original.min(0), 0).tolist())
        points = unique_rows(Reference(entry, folder).grid(original, q))
        if len(points) < 128:
            raise ValueError("Fewer than 128 voxels remain after quantization")
        bits, order = self.base_rate(points, folder)
        baseline_x2 = unique_rows(np.load(order)[:, 1:])
        origin = np.zeros(3, dtype=np.int64)  # Grid coordinates are nonnegative.
        record = dict(entry=entry)
        anchor = dict(bits=bits, actual=dict(low=str(order)))
        name = f"{source.stem}_{sha256(source)[:12]}"
        state = SimpleNamespace(name=name, record=record, q=q, anchor=anchor,
                                sig=dict(origin=origin.tolist()), plan_grid=points, baseline_x2=baseline_x2)
        context = baseline_x2, np.full(len(baseline_x2), .5)
        state.actions = EditSpace(points, context, origin, q, bits, self.cfg["seed"],
                                  self.cfg.get("global_count", False), self.cfg.get("balanced_count", False))
        if self.cfg["proxy"] != "rate":
            self.sr_worker = SRDiagnosticCodec(self.root / f"direct_sr_{time.time_ns()}")
            counts = [len(points), len(unique_rows(points // 2))]
            decoded, _ = sr(self.sr_worker, folder / "sr", str(order), counts, origin.tolist(), q)
            origin_physical = np.asarray(entry["origin"])
            state.quality_reference = (original if self.cfg["proxy"] == "original"
                                       else points * q + origin_physical)
            state.base_geometry = geometry(state.quality_reference, decoded + origin_physical, q)
        return state

    def encode_choice(self, state, option, folder):
        self.budget.charge()
        grid_path = folder / "chosen_grid.ply"
        write_geometry(grid_path, option[1])
        result = self.worker.request("encode", folder / "codec", source=str(grid_path), voxel=state.q)
        row = physical_record(result, state.record["entry"], folder / "physical")
        if not np.isclose(np.log(row["bits"] / state.anchor["bits"]), option[3], atol=1e-8, rtol=0):
            raise ValueError("SOPA exact length and actual stream length disagree")
        return row

    def evidence(self, state, plan, points, identity):
        if not plan.moves:
            return 0.0, [0.0] * 4
        proxy = self.cfg["proxy"]
        origin = np.asarray(state.sig["origin"], dtype=np.int64)
        expected = unique_rows((points - origin) // 4)
        if np.array_equal(expected, state.baseline_x2):
            # The main stream depends on ordered X2; fixed-size side counts do not change length.
            rate, order = 0.0, state.anchor["actual"]["low"]
        else:
            relative = Path("plan_rate") / state.name / str(state.q) / identity
            rate_path = next((r / relative for r in self.reuse if (r / relative / "order.npy").exists()
                              and (r / relative / "bits.json").exists()), None)
            if rate_path is None:
                rate = self.exact_rate(state, identity, plan) / 100
                order = str(self.root / relative / "order.npy")
            else:
                bits = json.loads((rate_path / "bits.json").read_text())
                rate, order = float(np.log(bits / state.anchor["bits"])), str(rate_path / "order.npy")
        if proxy == "rate":
            return rate, [0.0] * 4
        relative = Path("unified_preview") / proxy / state.name / str(state.q) / identity
        for root in (self.root, *self.reuse):
            saved = root / relative / "geometry.json"
            if saved.is_file():
                return rate, json.loads(saved.read_text())
        if self.sr_worker is None:
            self.sr_worker = SRDiagnosticCodec(self.root / f"direct_sr_{time.time_ns()}")
        target = self.root / relative
        target.mkdir(parents=True, exist_ok=True)
        counts = [len(points), len(unique_rows(points // 2))]
        after, _ = sr(self.sr_worker, target / "sr", order, counts, state.sig["origin"], state.q)
        after += np.asarray(state.record["entry"]["origin"])
        features = self.geometry_delta(state, after)
        atomic_json(target / "geometry.json", features)
        return rate, features

    def geometry_delta(self, state, after):
        proxy = self.cfg["proxy"]
        if proxy == "rate":
            return [0.0] * 4
        if not hasattr(state, "quality_reference"):
            physical_origin = np.asarray(state.record["entry"]["origin"])
            ref = (state.plan_grid * state.q + physical_origin if proxy == "quantized"
                   else self.original(state.record))
            state.quality_reference = ref
            state.base_geometry = geometry(ref, read_vertices(state.anchor["actual"]["decoded_path"])[0], state.q)
        delta = np.log((1 + geometry(state.quality_reference, after, state.q)) / (1 + state.base_geometry))
        return delta.tolist()

    def measure(self, state, points):
        env = self.envs.get(state.record)
        env.frame.base, env.ready, env.v = state.gt, True, state.q
        decoded = env.encode(points)
        contents = signature(decoded)
        if contents["origin"] != state.sig["origin"] or contents["width"] != state.sig["width"]:
            raise ValueError("Unedited origin or evaluation width was changed")
        return decoded


def propose(model, benchmark, state, rng, eps, temp, focus=None, greedy=False, measured=None):
    options = []
    keep = SimpleNamespace(moves=[], trace=[], vector=state.actions.space.vector(family="Keep"))
    options.append((keep, state.plan_grid, "keep", 0.0, [0.0] * 4))
    for i in range(benchmark.cfg["proposals"]):
        # A permutation of the same operations must not consume a second slot.
        prior = options[1][0].trace if greedy and i else []
        for blocked in (prior[:1], prior) if len(prior) > 1 else (prior,):
            decision = Decisions(model, rng, eps, temp, focus, greedy=greedy)
            plan = state.actions.build(decision, excluded=blocked,
                                       nonempty=benchmark.cfg.get("nonempty_proposals", False))
            pts = plan.apply(state.plan_grid)
            identity = hashlib.sha256(pts.tobytes()).hexdigest() if plan.moves else "keep"
            if not prior or identity != options[1][2]:
                break
        if measured is not None and identity != "keep":
            if identity not in measured:
                measured[identity] = benchmark.measure(state, pts)
            row = measured[identity]
            rate = float(np.log(row["bits"] / state.anchor["bits"]))
            if benchmark.cfg["proxy"] == "rate":
                geo = [0.0] * 4
            else:
                after = np.unique(read_vertices(row["actual"]["decoded_path"])[0], axis=0)
                geo = benchmark.geometry_delta(state, after)
        else:
            rate, geo = benchmark.evidence(state, plan, pts, identity)
        options.append((plan, pts, identity, rate, geo))
    logits = model.priorities(np.asarray([v[0].vector for v in options]),
                              [v[3] for v in options], [v[4] for v in options])
    return options, logits


def evaluated(benchmark, state, option, objective, measured=None):
    plan, pts, identity, rate, _ = option
    if identity == "keep":
        return state.anchor, dict(com=0.0, geom=0.0, rd=0.0, status="keep")
    row = measured if measured is not None else benchmark.measure(state, pts)
    if not np.isclose(np.log(row["bits"] / state.anchor["bits"]), rate, atol=1e-8, rtol=0):
        raise ValueError("SOPA exact length and actual stream length disagree")
    cd = sampled_cd(state.plan_grid, pts) if objective == "cd" else None
    return row, rd_terms(state.anchor, row, objective, cd)


def objective_losses(policy_logits, evaluated_costs, traces, baseline):
    probs = policy_logits.softmax(0)
    costs = policy_logits.new_tensor(evaluated_costs)
    expected = (probs * costs).sum()
    advantage = 100 * (expected.detach() - baseline)
    actor = advantage * torch.stack([p.logp for p in traces]).sum()
    return actor, 100 * expected, probs


def distinct_logits(options, logits):
    """Equalize prior mass when different traces emit the same integer set."""
    groups = {}
    for i, option in enumerate(options):
        groups.setdefault(option[2], []).append(i)
    multiplicity = logits.new_tensor([len(groups[o[2]]) for o in options])
    return logits - multiplicity.log(), groups


def leave_one_out_losses(options, logits, costs):
    # Proposal draws are independent conditional on the state and archive.
    # Dropping the proposal removes all dependence of its baseline on that draw.
    normalized, _ = distinct_logits(options, logits)
    probs = normalized.softmax(0)
    costs = logits.new_tensor(costs)
    expected = (probs * costs).sum()
    with torch.no_grad():
        advantages = []
        for drop in range(1, len(options)):
            mask = [i for i in range(len(options)) if i != drop]
            remaining, _ = distinct_logits([options[i] for i in mask], logits[mask])
            advantages.append(100 * (expected - (remaining.softmax(0) * costs[mask]).sum()))
    logps = torch.stack([item[0].logp for item in options[1:]])
    return torch.stack(advantages) @ logps, 100 * expected, probs


def score_only(model, benchmark, state, rng):
    with torch.no_grad():
        options, logits = propose(model, benchmark, state, rng, 0.0, 1.0, greedy=True)
        logits, groups = distinct_logits(options, logits)
        best = max(groups.values(), key=lambda indices: float(logits[indices].logsumexp(0)))
        index = best[0]
    return options, index

def evaluate(model, bench, rng, group, names, output, recover=False):
    output.mkdir(parents=True, exist_ok=recover)
    if recover and (output / "summary.json").exists():
        return json.loads((output / "summary.json").read_text())
    per_series, rows = {}, []
    for name in names:
        gt, ours = [], []
        for q in bench.groups[group][name]["entry"]["voxels"]:
            print("Unified 9pt", group, name, q, flush=True)
            state = bench.state(group, name, q)
            options, i = score_only(model, bench, state, rng)
            row, terms = evaluated(bench, state, options[i], bench.cfg["objective"])
            ours.append(row)
            gt.append(state.anchor)
            rows.append(dict(series=name, q=q, bits=row["bits"], d1=row["d1_psnr"],
                             d2=row["d2_psnr"], chosen=options[i][2],
                             plan=options[i][0].trace, **terms))
            save_csv(output / "rd_points.csv", rows)
        per_series[name] = curves(gt, ours)
    strict = [x for x in (pair(v, "akima") for v in per_series.values()) if x is not None]
    result = dict(group=group, strict_count=len(strict), series_count=len(names), per_series=per_series,
                  strict_mean=np.mean(strict, axis=0).tolist() if len(strict) == len(names) and strict else None)
    atomic_json(output / "summary.json", result)
    return result


def probe(model, bench, rng, step, past):
    results = []
    for name, q in (("longdress", 1.25), ("sarah", 3.0)):
        state = bench.state("internal", name, q)
        options, i = score_only(model, bench, state, rng)
        unique = {v[2]: v for v in options}
        rd = {key: evaluated(bench, state, value, "worst")[1]["rd"] for key, value in unique.items()}
        positive = sorted(key for key, cost in rd.items() if cost < -1e-8)
        initial = next((r["positives"] for r in past if r["series"] == name), positive)
        results.append(dict(step=step, series=name, q=q, selected=options[i][2],
                            selected_rd=rd[options[i][2]], best=min(rd.values()),
                            regret=rd[options[i][2]] - min(rd.values()),
                            positives=positive, retained=len(set(initial) & set(positive)),
                            initial_positives=len(initial), outcomes=rd))
    past.extend(results)
    save_csv(bench.root / "policy_probe.csv", past)


def checkpoint(path, model, opt, rng, cfg, state):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                    rng=rng.get_state(), config=cfg, **state), tmp)
    tmp.replace(path)


def training(args, root, bench, model, opt, rng, state):
    cfg = bench.cfg
    history, archive, probes = (state[k] for k in ("history", "archive", "probes"))
    # A pre-release checkpoint may have persisted NumPy indices before log serialization.
    for event in history:
        for trace in [event["trace"], *event["proposal_traces"]]:
            for action in trace:
                action["source"] = [int(x) for x in action["source"]]
    repair_log(root, history)
    save_csv(root / "training.csv", history)
    if not (root / "initial.pth").exists():
        checkpoint(root / "initial.pth", model, opt, rng, cfg, state)
    if cfg["probe"] and not probes:
        probe(model, bench, rng, 0, probes)
    names = {n: r for n, r in bench.groups["train"].items() if not cfg["series"] or n in cfg["series"]}
    def finish_episode(step):
        episode = step // cfg["steps"]
        if cfg["probe"] and not any(r["step"] == step for r in probes):
            probe(model, bench, rng, step, probes)
        if cfg["validate_every"] and episode % cfg["validate_every"] == 0:
            value = evaluate(model, bench, rng, "internal", list(bench.groups["internal"]),
                             root / "validation" / f"{step:06d}", recover=True)
            if value["strict_mean"] and not any(r["step"] == step for r in state["validation"]):
                a, b = value["strict_mean"]
                state["validation"].append(dict(step=step, d1=a, d2=b, valid=value["strict_count"]))
            save_csv(root / "validation.csv", state["validation"])
        checkpoint(root / f"episode_{episode:04d}.pth", model, opt, rng, cfg, state)
        checkpoint(root / "latest.pth", model, opt, rng, cfg, state)
        save_csv(root / "episodes.csv", episodes(history, cfg["steps"], extra_metrics=EXTRA))
        plot_training(root)

    if history and len(history) % cfg["steps"] == 0:
        finish_episode(len(history))
    for step in range(len(history), args.episodes * cfg["steps"]):
        start = time.perf_counter()
        series, q = task(names, step, cfg["seed"], cfg["widths"])
        state_key = f"{series}/{q}"
        memory = archive.setdefault(state_key, dict(ema=0, seen={}, best=None))
        s = bench.state("train", series, q)
        eps = schedule(step, cfg["horizon"], cfg["exploration"])
        if step > 24 and not any(r["new_success"] for r in history[-12:]):
            eps = max(0.20, eps)
        eps = min(eps, cfg["exploration"])
        temp = max(0.85, 1.5 - 0.65 * step / cfg["horizon"])
        focus = memory["best"] if step >= cfg["horizon"] // 2 else None
        before = bench.budget.used
        measured = {} if cfg.get("reuse_actual_features", False) else None
        options, logits = propose(model, bench, s, rng, eps, temp, focus, measured=measured)
        values = {}
        for option in options:
            if option[2] not in values:
                values[option[2]] = evaluated(
                    bench, s, option, cfg["objective"],
                    measured=measured.get(option[2]) if measured is not None else None,
                )
        costs = [values[option[2]][1]["rd"] for option in options]
        if cfg.get("credit") == "leave-one-out":
            actor, scorer, probs = leave_one_out_losses(options, logits / temp, costs)
        else:
            balanced_logits, _ = distinct_logits(options, logits / temp)
            actor, scorer, probs = objective_losses(balanced_logits, costs,
                                                    [o[0] for o in options[1:]], memory["ema"])
        entropy = torch.stack([o[0].entropy for o in options[1:]]).mean()
        loss = actor + scorer - .01 * entropy
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite objective at {series}, width {q}, update {step}")
        gradient = 0.0
        if not cfg["frozen"]:
            opt.param_groups[0]["lr"] = cfg["lr"] * (1 if step < .8 * cfg["horizon"] else .4)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True))
            opt.step()
        memory["ema"] = float(.85 * memory["ema"] + .15 * scorer.detach() / 100)
        old_best = min(memory["seen"], key=memory["seen"].get) if memory["seen"] else None
        if old_best is not None and memory["seen"][old_best] >= 0:
            old_best = None
        new, good = 0, 0
        for (plan, _, identity, _, _), cost in zip(options[1:], costs[1:]):
            if identity in memory["seen"] or identity == "keep":
                continue
            new += 1
            good += int(cost < 0)
            if cost < min(memory["seen"].values(), default=0) and cost < 0:
                memory["best"] = (plan.vector.tolist(), plan.trace[0]["family"])
            memory["seen"][identity] = cost
        # The training loss integrates out the selector draw. This draw is for logs only.
        report_gen = torch.Generator().manual_seed(cfg["seed"] + 100000 + step)
        chosen = int(torch.multinomial(probs.detach(), 1, generator=report_gen))
        row, v = values[options[chosen][2]]
        trace = options[chosen][0].trace
        event = dict(
            step=step + 1, episode=step // cfg["steps"] + 1, episode_step=step % cfg["steps"] + 1,
            series=series, q=q, family=trace[0]["family"] if trace else "Keep", trace=trace,
            proposal_traces=[o[0].trace for o in options[1:]],
            proposal_logp=[float(o[0].logp.detach()) for o in options[1:]],
            selector_distribution=probs.detach().tolist(), candidates_rd=costs,
            actual_candidates=[
                {k: values[o[2]][0][k] for k in ("bits", "d1_psnr", "d2_psnr", "d1_mse", "d2_mse")}
                for o in options
            ],
            action_count=len(trace), epsilon=eps, temperature=temp, lr=opt.param_groups[0]["lr"],
            seconds=time.perf_counter() - start, new_actual=bench.budget.used - before,
            reward=-v["rd"], measured_rd=v["rd"], com=v["com"], geom=v["geom"],
            rd_status=v["status"], bits=row["bits"], d1=row["d1_psnr"], d2=row["d2_psnr"],
            proposal_best=min(costs), regret=v["rd"] - min(costs), new_plans=new, new_success=good,
            kept_previous_best=int(old_best in values) if old_best is not None else None,
            improved=int(v["rd"] < 0), actor_loss=float(actor.detach()), selector_loss=float(scorer.detach()),
            loss=float(loss.detach()) if not cfg["frozen"] else None, grad=gradient,
            clip=int(gradient > 2), entropy=float(entropy.detach()),
        )
        event.update({
            f"selected_{family}": sum(a["family"] == family for a in trace)
            if trace else int(family == "stop")
            for family in FAMILIES
        })
        json.dumps(event, allow_nan=False)
        history.append(event)
        checkpoint(root / "latest.pth", model, opt, rng, cfg, state)
        log(root, event)
        save_csv(root / "training.csv", history)
        if (step + 1) % cfg["steps"] == 0:
            finish_episode(step + 1)


def plot_training(root):
    plot(root, episode_averages=True, extra_groups=(
        ("com", "geom", "measured_rd"), ("actor_loss", "selector_loss"),
        ("proposal_best", "regret"), ("new_plans", "new_success"), ("kept_previous_best",),
        tuple(f"selected_{family}" for family in FAMILIES),
    ))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("train", "evaluate", "infer", "plot"), default="train")
    p.add_argument("--run-root", type=Path)
    p.add_argument("--log-root", type=Path, default=Path("/data/maejima/log"))
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--steps-per-episode", type=int, default=100)
    p.add_argument("--schedule-steps", type=int)
    p.add_argument("--validate-every", type=int, default=0)
    p.add_argument("--objective", choices=("worst", "mean", "mse", "cd"), default="worst")
    p.add_argument("--credit", choices=("ema", "leave-one-out"), default="ema")
    p.add_argument("--proxy", choices=("rate", "quantized", "original"), default="quantized")
    p.add_argument("--backend", choices=("cpu", "hybrid"), default="hybrid")
    p.add_argument("--train-widths", type=float, nargs="+", default=[1.25, 2.25, 3.0])
    p.add_argument("--series", nargs="+")
    p.add_argument("--input-ply", type=Path, help="Encode a PLY in infer mode without MPEG labels.")
    p.add_argument("--group", choices=("internal", "fixed", "development", "train"), default="internal")
    p.add_argument("--width", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--exploration", type=float, default=.75)
    p.add_argument("--seed", type=int, default=247)
    p.add_argument("--proposals", type=int, choices=(1, 2), default=2)
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--inherit-standard", action="store_true")
    p.add_argument("--global-count", action="store_true")
    p.add_argument("--balanced-count", action="store_true",
                   help="Allow reducing X1 while restoring or increasing X0 inside surviving X1.")
    p.add_argument("--nonempty-proposals", action="store_true")
    p.add_argument("--reuse-actual-features", action="store_true",
                   help="Use each training decode for the same geometric proxy as direct SR.")
    p.add_argument("--reuse-run", type=Path, action="append", default=[])
    p.add_argument("--budget", type=int)
    args = p.parse_args(argv)
    if min(args.steps_per_episode, args.episodes, args.schedule_steps or 1) < 1:
        p.error("Positive episode length, total and schedule required")
    if not 0 <= args.exploration <= 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("Invalid learning rate or exploration")
    if args.validate_every < 0 or not set(args.train_widths) <= {1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0}:
        p.error("Invalid validation interval or training width")
    continuing = args.resume or args.mode != "train"
    if continuing and (args.run_root is None or not (args.run_root / "config.json").is_file()):
        p.error("Provide the saved unified run with --run-root")
    if args.mode in ("evaluate", "infer") and args.output is None:
        p.error("--output is required for evaluate and infer")
    if args.input_ply and (args.mode != "infer" or args.series or not args.input_ply.is_file()):
        p.error("--input-ply requires an existing PLY and infer mode, without --series")
    root = (args.run_root or new_run(args.log_root)).resolve()
    if not continuing and root.exists() and any(root.iterdir()):
        p.error("New runs require a fresh directory")
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with lock(root):
        cfg_path = root / "config.json"
        if continuing:
            cfg = json.loads(cfg_path.read_text())
            if cfg["schema"] != SCHEMA:
                p.error("Checkpoint belongs to a different implementation")
        else:
            if args.series and not set(args.series) <= {n for n in ROLE if ROLE[n] == "train"}:
                p.error("--series must be restricted to training shapes")
            cfg = dict(schema=SCHEMA, steps=args.steps_per_episode,
                       horizon=args.schedule_steps or args.episodes * args.steps_per_episode,
                       objective=args.objective, credit=args.credit, proxy=args.proxy, backend=args.backend,
                       widths=args.train_widths,
                       series=args.series, lr=args.lr, exploration=args.exploration, seed=args.seed,
                       proposals=args.proposals, frozen=args.frozen, probe=args.probe,
                       validate_every=args.validate_every, inherit_standard=args.inherit_standard,
                       global_count=args.global_count or args.balanced_count,
                       balanced_count=args.balanced_count, nonempty_proposals=args.nonempty_proposals,
                       reuse_actual_features=args.reuse_actual_features)
            freeze(cfg_path, cfg)
        if args.mode == "plot":
            plot_training(root)
            return
        if cfg["backend"] != "hybrid" and (args.mode == "evaluate" or cfg["validate_every"] and args.mode == "train"):
            p.error("Use the verified hybrid Native contract for nine-point validation")
        if cfg["backend"] == "cpu" and args.mode == "train":
            print("Cross-backend pilot: CPU edits and premeasured hybrid reference. Diagnostic only.", flush=True)
        torch.manual_seed(cfg["seed"])
        rng = torch.Generator().manual_seed(cfg["seed"])
        model = Policy()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        state = dict(history=[], archive={}, probes=[], validation=[])
        if continuing:
            path = args.checkpoint or (root / "latest.pth")
            if args.resume and path.resolve() != root / "latest.pth":
                p.error("Resume uses the last committed checkpoint of this run")
            if args.resume and not path.exists():
                path = root / "initial.pth"
            saved = torch.load(path, map_location="cpu")
            if saved["config"] != cfg:
                p.error("Checkpoint configuration differs from the run")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            rng.set_state(saved["rng"])
            state = {k: saved[k] for k in state}
        elif cfg["inherit_standard"]:
            path = REFERENCE / "frozen_candidate/route10_000016.pth"
            manifest = json.loads((path.parent / "manifest.json").read_text())
            if sha256(path) != manifest["sha256"]:
                raise ValueError("Reference checkpoint hash mismatch")
            model.inherit(torch.load(path, map_location="cpu")["actor"])
        spent_path = root / "actual_budget.json"
        spent = json.loads(spent_path.read_text())["used"] if spent_path.exists() else 0
        if args.mode == "train" and len(state["history"]) > args.episodes * cfg["steps"]:
            p.error("--episodes is a cumulative limit")
        extra = cfg["proposals"] * (args.episodes * cfg["steps"] + 36 * args.episodes + 4) + 36
        budget = args.budget if args.budget is not None else spent + extra
        if budget < spent:
            p.error("--budget is the total number of new Actual encodes")
        print(f"Route10 Unified {root}\n{json.dumps(cfg)}", flush=True)
        if args.mode == "train":
            for name, path in publish_logs(root, args.log_root, {"_policy_probe.csv": "policy_probe.csv"}).items():
                print(f"Route10 Unified {name}={path}", flush=True)
        benchmark = Benchmark(root, budget, cfg, args.reuse_run, registered=args.input_ply is None)
        try:
            if args.mode == "train":
                training(args, root, benchmark, model, opt, rng, state)
            elif args.mode == "evaluate":
                summary = evaluate(model, benchmark, rng, args.group,
                                   args.series or list(benchmark.groups[args.group]), args.output)
                print(summary["strict_mean"], flush=True)
            elif args.input_ply:
                args.output.mkdir(parents=True, exist_ok=False)
                s = benchmark.prepare_ply(args.input_ply, args.width, args.output / "unedited")
                options, i = score_only(model, benchmark, s, rng)
                actual = benchmark.encode_choice(s, options[i], args.output)
                export_inference(args.output, dict(row=dict(bits=actual["bits"], actual=actual)))
                atomic_json(args.output / "chosen.json", dict(plan=options[i][0].trace, bits=actual["bits"],
                                                             unedited_predicted_bits=s.anchor["bits"]))
            else:
                if not args.series or len(args.series) != 1:
                    p.error("--mode infer requires exactly one registered --series")
                s = benchmark.state(args.group, args.series[0], args.width)
                options, i = score_only(model, benchmark, s, rng)
                result, value = evaluated(benchmark, s, options[i], cfg["objective"])
                args.output.mkdir(parents=True, exist_ok=False)
                export_inference(args.output, dict(row=result))
                atomic_json(args.output / "chosen.json", dict(plan=options[i][0].trace, **value))
        except LimitReached:
            print(f"Actual budget exhausted at {benchmark.budget.used}/{budget}. Previous checkpoints retained.", flush=True)
            atomic_json(root / "run_status.json", dict(status="budget_paused", actual_used=benchmark.budget.used,
                                                       completed_updates=len(state["history"])))
        else:
            atomic_json(root / "run_status.json", dict(status="completed", actual_used=benchmark.budget.used,
                                                       completed_updates=len(state["history"])))
        finally:
            benchmark.close()

