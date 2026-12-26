"""Route11 end-to-end Actual RD training from the unedited quantized grid."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route8.rd import curves
from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9.log_paths import JST
from experiments.route9_joint_prediction.formal import sr
from experiments.route9_online.run import LimitReached, lock
from experiments.route10.evaluation import export_inference, pair
from experiments.route10.learning import task
from experiments.route10.monitor import episodes, log, plot, repair_log, save_csv
from experiments.route10.plan_policy import schedule
from experiments.route10.unified_run import Benchmark, checkpoint, log_quality_ratio, mse_ratio, rd_terms
from utils.bdrate.io import sha256

from .policy import Draw, Editor, Policy


SCHEMA = "route11-integrated-v1"
EXTRA = ("com", "geom", "measured_rd", "regret", "new_plans", "new_success",
         "proposal_seconds", "preview_seconds", "actual_seconds", "replay_loss", "axis_loss")


class Corpus(Benchmark):
    def make_space(self, points, context, origin, q, bits):
        coords, p = context
        support = (coords + (np.asarray(origin, dtype=int) // 4), p) if len(p) else None
        return Editor(points, q, bits, support, occupancy_context=self.cfg.get("occupancy_context", False))

    def preview(self, state, plan, key):
        if self.cfg["preview"] == "cheap" or key == "keep":
            return plan.features
        path = self.root / "route11_evidence" / state.name / str(state.q) / key
        saved = path / "features.json"
        if saved.is_file():
            return np.asarray(json.loads(saved.read_text()), dtype=np.float32)
        points = plan.points
        origin = np.asarray(state.sig["origin"], dtype=np.int64)
        expected = unique_rows((points - origin) // 4)
        if np.array_equal(expected, state.baseline_x2):
            bits, order = state.anchor["bits"], state.anchor["actual"]["low"]
        else:
            bits, order = self.base_rate(points, path / "sopa")
        if self.sr_worker is None:
            self.sr_worker = SRDiagnosticCodec(self.root / f"direct_sr_{time.time_ns()}")
        counts = [len(points), len(unique_rows(points // 2))]
        scratch = Path(tempfile.mkdtemp(prefix="preview_", dir=path if path.exists() else self.root))
        after, _ = sr(self.sr_worker, scratch / "sr", str(order), counts, origin.tolist(), state.q)
        after += np.asarray(state.record["entry"]["origin"])
        result = plan.features.copy()
        result[25] = np.log(bits / state.anchor["bits"])
        result[27] = max(self.geometry_delta(state, after))
        atomic_json(saved, result.tolist())
        return result


def options(model, corpus, state, rng, eps=0., temp=1., focus=None, greedy=False):
    editor = state.actions
    baseline = editor.build(Draw(model, rng, greedy=True), forced=[{"family": "Stop"}])
    baseline.logp, baseline.entropy = None, None
    entries = [(baseline, "keep")]
    for _ in range(corpus.cfg["proposals"]):
        # During learning every proposal is drawn from its actual action distribution.
        blocked = (entries[1][0].trace[0]["family"] if greedy and len(entries) > 1 and entries[1][0].trace
                   else None)
        plan = editor.build(Draw(model, rng, eps, temp, greedy, focus,
                                 neighborhood=corpus.cfg.get("near_search", 0.)), corpus.cfg["stages"],
                            local_only=corpus.cfg["local_only"], banned=blocked, joint=corpus.cfg.get("joint", False))
        if np.array_equal(plan.points, state.plan_grid):
            key = "keep"
        else:
            key = hashlib.sha256(plan.points.tobytes()).hexdigest()
        entries.append((plan, key))
    return entries


def selection(model, corpus, state, entries, temp=1., eps=0.):
    cache = {}
    for plan, key in entries:
        if key not in cache:
            cache[key] = (plan, corpus.preview(state, plan, key))
    keys = list(cache)
    structure = [cache[key][1] for key in keys]
    logits = model.score(structure)
    distribution = (1-eps) * (logits / temp).softmax(0) + eps / len(keys)
    return keys, cache, distribution


def measure(corpus, state, key, plan, features):
    if key == "keep":
        return state.anchor, dict(com=0., geom=0., rd=0., status="keep", axes=[0., 0.])
    row = corpus.measure(state, plan.points)
    val = rd_terms(state.anchor, row, corpus.cfg["objective"])
    val["axes"] = (rd_axes(state.anchor, row, val["com"], corpus.cfg["objective"])
                   if corpus.cfg.get("pareto_scorer") else [])
    if corpus.cfg["preview"] == "exact" and not np.isclose(val["com"], features[25], atol=1e-7, rtol=1e-6):
        raise RuntimeError("SOPA exact length differs from Actual")
    return row, val


def rd_axes(anchor, row, rate, objective):
    quality = (np.array([.5*mse_ratio(anchor, row, axis) for axis in ("d1", "d2")])
               if objective == "mse" else log_quality_ratio(anchor, row)[0])
    return (quality + rate).tolist()


def axis_loss(model, features, indices, axes):
    if not model.pareto:
        return torch.tensor(0.)
    pred = model.relative_axes(features)[indices]
    labels = (100 * pred.new_tensor(axes)).clamp(-12, 12)
    return torch.nn.functional.smooth_l1_loss(pred, labels)


@torch.no_grad()
def evaluate(root, model, corpus, group, names, rng):
    root.mkdir(exist_ok=True, parents=True)
    saved = root / "summary.json"
    if saved.is_file():
        return json.loads(saved.read_text())
    rows, result = [], {}
    for name in names:
        base, selected = [], []
        for q in corpus.groups[group][name]["entry"]["voxels"]:
            print(f"Route11 evaluation {group}/{name} width={q}", flush=True)
            state = corpus.state(group, name, q)
            entries = options(model, corpus, state, rng, greedy=True)
            keys, cache, probs = selection(model, corpus, state, entries)
            key = keys[int(probs.argmax())]
            plan, f = cache[key]
            row, val = measure(corpus, state, key, plan, f)
            base.append(state.anchor)
            selected.append(row)
            rows.append(dict(series=name, q=q, chosen=key, trace=plan.trace, bits=row["bits"],
                             d1=row["d1_psnr"], d2=row["d2_psnr"], **val))
            save_csv(root / "rd_points.csv", rows)
        result[name] = curves(base, selected)
    valid = [a for v in result.values() if (a := pair(v, "akima")) is not None]
    result = dict(per_series=result, strict_count=len(valid), series_count=len(names),
                  strict_mean=np.mean(valid, axis=0).tolist() if len(valid) == len(names) and valid else None)
    atomic_json(saved, result)
    return result


def replay_loss(model, state, rng, archive, cfg):
    memory = archive.get("best")
    if not memory:
        return torch.tensor(0.)
    trace, value = memory
    plan = state.actions.build(Draw(model, rng, 0, greedy=True),
                               cfg["stages"], forced=trace, local_only=cfg["local_only"],
                               joint=cfg.get("joint", False))
    return -min(-100 * value, 1.) * plan.logp / max(1, len(trace))


def record_best(memory, plan, cost, stages):
    if cost >= 0 or (memory.get("best") and memory["best"][1] <= cost):
        return
    if not plan.trace or any(not r["applied"] or r["family"] not in ("Prune", "Spread", "Count", "Joint")
                             for r in plan.trace):
        return
    trace = plan.trace + ([{"family": "Stop"}] if len(plan.trace) < stages else [])
    memory["best"] = (trace, cost)


def update(model, opt, corpus, state, memory, rng, step):
    cfg = corpus.cfg
    eps = min(cfg["exploration"], schedule(step, cfg["horizon"], cfg["exploration"]))
    temp = max(.85, 1.35 - .5*step/cfg["horizon"])
    start, before = time.perf_counter(), corpus.budget.used
    hint = memory.get("focus") if cfg.get("near_search") or step >= .35*cfg["horizon"] else None
    entries = options(model, corpus, state, rng, eps, temp, hint)
    proposed = time.perf_counter()
    keys, cache, probs = selection(model, corpus, state, entries, temp, .35*eps)
    previewed = time.perf_counter()
    picked = int(torch.multinomial(probs.detach(), 1, generator=rng))
    used = keys if cfg["measure_all"] else [keys[picked]]
    measurements = {key: measure(corpus, state, key, *cache[key]) for key in used}
    actual_done = time.perf_counter()
    sampled_key = keys[picked]
    row, value = measurements[sampled_key]
    if cfg["measure_all"]:
        costs = probs.new_tensor([measurements[key][1]["rd"] for key in keys])
        expectation = (probs * costs).sum()
        selector = 100 * expectation
    else:
        expectation = probs.new_tensor(value["rd"])
        selector = 100 * (expectation - memory["ema"]) * probs[picked].clamp_min(1e-30).log()
    proposal = 100 * (expectation.detach() - memory["ema"]) * sum(p.logp for p, _ in entries[1:])
    entropy = torch.stack([p.entropy for p, _ in entries[1:]]).mean()
    retain = replay_loss(model, state, rng, memory, cfg) if cfg["replay"] else probs.new_zeros(())
    calibration = axis_loss(model, [cache[key][1] for key in keys], [keys.index(k) for k in used],
                            [measurements[k][1]["axes"] for k in used])
    loss = proposal + selector + cfg["replay"]*retain + .3*calibration - .01*entropy
    grad = None
    if not cfg["frozen"]:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True))
        opt.step()
    memory["ema"] = .85*memory["ema"] + .15*float(expectation.detach())
    novel, successful = 0, 0
    for key, (_, result) in measurements.items():
        if key == "keep":
            continue
        plan, _ = cache[key]
        cost = result["rd"]
        if key not in memory["seen"]:
            novel += 1
            successful += cost < 0
        if cost < min(memory["seen"].values(), default=0.) and cost < 0:
            memory["focus"] = plan.choices
        memory["seen"][key] = cost
        record_best(memory, plan, cost, cfg["stages"])
    best = min(0, *(v[1]["rd"] for v in measurements.values()))
    return dict(family=next((r["family"] for r in cache[sampled_key][0].trace if r["applied"]), "Keep"),
                trace=cache[sampled_key][0].trace, proposals=[p.trace for p, _ in entries[1:]],
                proposal_probability=[float(p.logp.detach().exp()) for p, _ in entries[1:]],
                selector_probability=probs.detach().tolist(), keys=keys,
                loss=None if grad is None else float(loss.detach()), pg=float(proposal.detach()),
                scorer=float(selector.detach()), replay_loss=float(retain.detach()), grad=grad,
                axis_loss=float(calibration.detach()),
                clip=int(grad is not None and grad > 2), epsilon=eps, temperature=temp, entropy=float(entropy.detach()),
                new_plans=novel, new_success=successful, proposed_candidates=len(keys)-1,
                new_actual=corpus.budget.used-before, mean_candidate_rd=float(expectation.detach()),
                measured_rd=value["rd"], reward=-value["rd"], com=value["com"], geom=value["geom"],
                rd_status=value["status"], regret=value["rd"]-best if cfg["measure_all"] else None,
                bits=row["bits"], d1=row["d1_psnr"], d2=row["d2_psnr"],
                proposal_seconds=proposed-start, preview_seconds=previewed-proposed,
                actual_seconds=actual_done-previewed)


def plot_run(root):
    plot(root, episode_averages=True, extra_groups=(("com", "geom", "measured_rd"),
         ("proposal_seconds", "preview_seconds", "actual_seconds"), ("new_success", "regret"),
         ("replay_loss", "axis_loss")))


def train(args, root, corpus, model, opt, rng, saved):
    cfg = corpus.cfg
    history, archive = saved["history"], saved["archive"]
    repair_log(root, history)
    save_csv(root / "training.csv", history)
    if not (root / "initial.pth").exists():
        checkpoint(root/"initial.pth", model, opt, rng, cfg, saved)
    records = {n: r for n, r in corpus.groups["train"].items() if not cfg["series"] or n in cfg["series"]}
    total = args.episodes * cfg["steps"]

    def episode_end(step):
        episode = step // cfg["steps"]
        if cfg["validate_every"] and episode % cfg["validate_every"] == 0:
            valid = evaluate(root/"validation"/f"{episode:04d}", model, corpus, "internal",
                             ["longdress", "sarah"], rng)
            if valid["strict_mean"] and not any(row["step"] == step for row in saved["validation"]):
                a, b = valid["strict_mean"]
                val = dict(step=step, d1=a, d2=b, valid=valid["strict_count"])
                saved["validation"].append(val)
                save_csv(root/"validation.csv", saved["validation"])
                best = saved.get("best")
                if best is None or (a <= best["d1"] and b <= best["d2"] and (a,b) != (best["d1"], best["d2"])):
                    saved["best"] = val
                    checkpoint(root/"best_internal.pth", model, opt, rng, cfg, saved)
        checkpoint(root/f"episode_{episode:04d}.pth", model, opt, rng, cfg, saved)
        checkpoint(root/"latest.pth", model, opt, rng, cfg, saved)
        save_csv(root/"episodes.csv", episodes(history, cfg["steps"], extra_metrics=EXTRA))
        plot_run(root)

    done = len(history)
    if done > total:
        raise ValueError("--episodes is a cumulative limit")
    if done and done % cfg["steps"] == 0 and not (root/f"episode_{done//cfg['steps']:04d}.pth").exists():
        episode_end(done)
    for step in range(done, total):
        start = time.perf_counter()
        name, width = task(records, step, cfg["seed"], cfg["widths"])
        state = corpus.state("train", name, width)
        key = f"{name}/{width}"
        memory = archive.setdefault(key, dict(ema=0., seen={}))
        value = update(model, opt, corpus, state, memory, rng, step)
        row = dict(step=step+1, episode=step//cfg["steps"]+1, episodes=args.episodes,
                   episode_step=step%cfg["steps"]+1, episode_steps=cfg["steps"],
                   series=name, q=width, seconds=time.perf_counter()-start, **value)
        json.dumps(row, allow_nan=False)
        history.append(row)
        checkpoint(root/"latest.pth", model, opt, rng, cfg, saved)
        log(root, row)
        save_csv(root/"training.csv", history)
        if (step+1) % cfg["steps"] == 0:
            episode_end(step+1)


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    legacy = "--from-unedited" in argv
    for i, token in enumerate(argv):
        if token == "--run-root" and i + 1 < len(argv):
            config = Path(argv[i + 1]) / "config.json"
        elif token.startswith("--run-root="):
            config = Path(token.split("=", 1)[1]) / "config.json"
        else:
            continue
        legacy |= config.is_file() and json.loads(config.read_text()).get("schema") == SCHEMA
    if not legacy:
        from .inherited_run import main as inherited_main

        return inherited_main(argv)
    return unedited_main([arg for arg in argv if arg != "--from-unedited"])


def unedited_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "evaluate", "infer", "plot"), default="train")
    parser.add_argument("--resume", action="store_true")
    for name in ("run-root", "output", "checkpoint", "input-ply"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--log-root", type=Path, default=Path("/data/maejima/log"))
    parser.add_argument("--reuse-run", type=Path, action="append", default=[])
    parser.add_argument("--bootstrap-bank", type=Path, help="Bounded Actual search CSV on training inputs")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps-per-episode", type=int, default=16)
    parser.add_argument("--schedule-steps", type=int)
    parser.add_argument("--seed", type=int, default=247)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--series", nargs="+")
    parser.add_argument("--train-widths", type=float, nargs="+", default=[2.25, 3., 4.])
    parser.add_argument("--width", type=float, default=3.)
    parser.add_argument("--group", choices=("internal", "train", "fixed", "development", "calibration"), default="internal")
    parser.add_argument("--stages", type=int, choices=(1,2,3,4), default=3)
    parser.add_argument("--proposals", type=int, choices=(1,2,3), default=2)
    parser.add_argument("--measure-all", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--joint", action="store_true", help="Enable a sampled structure-plus-Count branch")
    parser.add_argument("--occupancy-context", action="store_true",
                        help="Condition proposal logits on the input's X0/X1/X2 fill ratios")
    parser.add_argument("--pareto-scorer", action="store_true",
                        help="Calibrate separate D1 and D2 RD costs on measured proposals")
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--exploration", type=float, default=.55)
    parser.add_argument("--replay", type=float, default=.15)
    parser.add_argument("--near-search", type=float, default=0.,
                        help="Training-only mixture around measured successes")
    parser.add_argument("--preview", choices=("cheap", "exact"), default="cheap")
    parser.add_argument("--objective", choices=("worst", "mean", "mse"), default="worst")
    parser.add_argument("--validate-every", type=int, default=0)
    parser.add_argument("--backend", choices=("hybrid", "cpu"), default="hybrid")
    args = parser.parse_args(argv)
    if (min(args.episodes, args.steps_per_episode, args.schedule_steps or 1) < 1 or
            not 0 <= args.exploration <= 1 or not 0 <= args.near_search < 1 or not np.isfinite(args.lr) or args.lr <= 0 or
            not np.isfinite(args.replay) or args.replay < 0 or args.validate_every < 0):
        parser.error("Invalid training limits or exploration")
    if not set(args.train_widths) <= {1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 3., 4.}:
        parser.error("Unsupported training Voxel Size")
    continuing = args.resume or args.mode != "train"
    if continuing and (not args.run_root or not (args.run_root/"config.json").exists()):
        parser.error("Provide the path of a saved Route11 run")
    if args.mode in ("evaluate", "infer") and not args.output:
        parser.error("--output is required")
    if args.input_ply and (args.mode != "infer" or args.series or not args.input_ply.is_file()):
        parser.error("--input-ply requires infer mode and an existing PLY")
    if args.run_root is None:
        now = datetime.now(JST)
        parent = args.log_root / now.strftime("%Y%m%d") / "MyNetwork_train/SparsePCGC"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=now.strftime("%H%M%S_route11_"), dir=parent))
    else:
        root = args.run_root.resolve()
        root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    torch.set_num_threads(2)
    with lock(root):
        config = root / "config.json"
        if continuing:
            cfg = json.loads(config.read_text())
            if cfg["schema"] != SCHEMA:
                parser.error("Incompatible Route11 configuration")
        else:
            if config.exists():
                parser.error("Specify a new run directory")
            cfg = dict(schema=SCHEMA, **{k: getattr(args, k) for k in
                       ("seed", "series", "stages", "proposals", "backend", "preview", "objective",
                        "measure_all", "local_only", "joint", "occupancy_context", "pareto_scorer", "lr", "exploration", "replay", "near_search",
                        "frozen", "validate_every")},
                       steps=args.steps_per_episode, widths=args.train_widths, proxy="quantized" if args.preview == "exact" else "rate",
                       horizon=args.schedule_steps or args.episodes * args.steps_per_episode)
            if args.bootstrap_bank:
                if cfg["frozen"] or cfg["local_only"] or cfg["preview"] != "cheap":
                    parser.error("Bootstrap requires an unrestricted trainable policy and cheap preview")
                cfg["bootstrap"] = dict(path=str(args.bootstrap_bank.resolve()), sha256=sha256(args.bootstrap_bank))
            atomic_json(config, cfg)
        if args.mode == "plot":
            return plot_run(root)
        if cfg["backend"] != "hybrid" and args.mode == "train" and cfg["validate_every"]:
            parser.error("Scheduled training validation requires the hybrid Native contract")
        torch.manual_seed(cfg["seed"])
        rng = torch.Generator().manual_seed(cfg["seed"])
        model = Policy(cfg.get("pareto_scorer", False))
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        state = dict(history=[], archive={}, validation=[], best=None)
        if continuing:
            path = args.checkpoint or root/"latest.pth"
            if args.resume and path.resolve() != (root/"latest.pth").resolve():
                parser.error("Resume from the current run's latest checkpoint")
            if args.resume and not path.exists():
                path = root/"initial.pth"
                if not path.exists() and cfg.get("bootstrap"):
                    path = root/"before_bootstrap.pth"
            data = torch.load(path, map_location="cpu")
            if data["config"] != cfg:
                parser.error("Checkpoint configuration does not match this run")
            model.load_state_dict(data["model"])
            opt.load_state_dict(data["optimizer"])
            rng.set_state(data["rng"])
            state = {k:data[k] for k in state}
        print(f"Route11 logs={root} config={config} checkpoint={root/'latest.pth'}", flush=True)
        print(json.dumps(cfg), flush=True)
        if cfg["backend"] == "cpu" and args.mode == "train":
            print("CPU pilot uses archived hybrid reference curves. Final evaluation uses hybrid.", flush=True)
        budgetfile = root/"actual_budget.json"
        used = json.loads(budgetfile.read_text())["used"] if budgetfile.exists() else 0
        budget = args.budget if args.budget is not None else used + args.episodes*cfg["steps"]*cfg["proposals"] + 72
        runtime = dict(cfg, backend="hybrid") if args.mode == "evaluate" else cfg
        corpus = Corpus(root, budget, runtime, args.reuse_run, registered=args.input_ply is None)
        try:
            if args.mode == "train":
                if cfg["series"] and not set(cfg["series"]) <= set(corpus.groups["train"]):
                    parser.error("--series must belong to the training split")
                if cfg.get("bootstrap") and not (root/"initial.pth").exists():
                    from .bootstrap import fit

                    path = Path(cfg["bootstrap"]["path"])
                    if sha256(path) != cfg["bootstrap"]["sha256"]:
                        raise ValueError("Bootstrap bank changed")
                    checkpoint(root/"before_bootstrap.pth", model, opt, rng, cfg, state)
                    history, seeds = fit(path, model, corpus, rng, cfg)
                    save_csv(root/"bootstrap.csv", history)
                    if cfg["near_search"]:
                        state["archive"].update(seeds)
                train(args, root, corpus, model, opt, rng, state)
            elif args.mode == "evaluate":
                names = args.series or list(corpus.groups[args.group])
                args.output.mkdir(parents=True, exist_ok=True)
                request = args.output/"checkpoint.json"
                meta = dict(sha256=sha256(path), group=args.group, names=names)
                if request.exists() and json.loads(request.read_text()) != meta:
                    parser.error("Output directory belongs to a different evaluation")
                atomic_json(request, meta)
                print(evaluate(args.output, model, corpus, args.group, names, rng)["strict_mean"], flush=True)
            else:
                args.output.mkdir(parents=True, exist_ok=False)
                if args.input_ply:
                    state = corpus.prepare_ply(args.input_ply, args.width, args.output/"baseline")
                else:
                    if not args.series or len(args.series) != 1:
                        parser.error("Specify one registered --series or --input-ply")
                    state = corpus.state(args.group, args.series[0], args.width)
                with torch.no_grad():
                    entries = options(model, corpus, state, rng, greedy=True)
                    keys, data, probs = selection(model, corpus, state, entries)
                    key = keys[int(probs.argmax())]
                    plan, features = data[key]
                    if args.input_ply:
                        rate, _ = corpus.base_rate(plan.points, args.output/"selected_rate")
                        actual = corpus.encode_choice(state, (plan, plan.points, key, np.log(rate/state.anchor["bits"])), args.output)
                        row = dict(bits=actual["bits"], actual=actual)
                    else:
                        row, _ = measure(corpus, state, key, plan, features)
                    atomic_json(args.output/"choice.json", dict(id=key, trace=plan.trace,
                                checkpoint_sha256=sha256(path), bits=row["bits"]))
                    export_inference(args.output, {"row": row})
        except LimitReached:
            print(f"Actual budget exhausted at {corpus.budget.used}/{budget}. Latest checkpoint retained.", flush=True)
            atomic_json(root/"run_status.json", dict(status="budget_paused", actual_used=corpus.budget.used))
        else:
            atomic_json(root/"run_status.json", dict(status="completed", actual_used=corpus.budget.used))
        finally:
            corpus.close()
