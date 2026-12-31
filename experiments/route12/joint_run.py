"""Experimental inherited Plan emitter + projected structural features; intermediate Native previews remain."""

import argparse
from datetime import datetime
import json
import hashlib
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch

from experiments.route8.rd import curves
from experiments.route9.fast_environment import digest
from experiments.route9.log_paths import JST
from experiments.route9.run import atomic_json
from experiments.route9_online.run import LimitReached, lock
from experiments.route9_precision.study import execute, snapshot
from experiments.route9_rd_explore.run import get_grid
from experiments.route9_selector.candidates import SUPPORTED, ViewFeatures
from experiments.route9_count_joint.collect import signature
from experiments.route10.evaluation import candidates, export_inference, pair
from experiments.route10.learning import task
from experiments.route10.data import State
from experiments.route10.monitor import repair_log, save_csv
from .joint_monitor import episodes
from experiments.route10.preview import Preview
from experiments.route10.unified_replay import REFERENCE
from utils.bdrate.io import json_safe, sha256

from .shared_input import Corpus
from experiments.route11.inherited_policy import Decisions
from .shared_policy import Models
from experiments.route11.inherited_training import outcome
from .joint_training import update
from .shared_runtime import publish, record


SCHEMA = "route12-staged-joint-v1"
ORIGINAL = REFERENCE / "frozen_candidate/route10_000016.pth"
WIDTHS = (1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 3., 4.)
METRICS = ("com", "geom", "measured_rd", "first_rd", "policy_first", "policy_second",
           "grad_first", "grad_second", "new_plans", "new_success", "regret",
           "first_seconds", "candidate_actual_seconds", "candidate_features_seconds",
           "candidate_preview_seconds", "optimizer_seconds", "root_kl", "anchor_loss",
           "d1_cost", "d2_cost", "keep", "update_first", "update_second", "backward_seconds",
           "expected_selection_rd", "terminal_cost_variance", "actor_conditional_kl", "advantage_first", "advantage_second", "native_seconds", "n0", "n1",
           "cf_loss", "cf_risk", "cf_kl", "cf_fit", "cf_mean_rd", "cf_best_rd", "cf_candidates", "cf_backward_seconds", "behavior_pg_loss")


class AnchorPreview(Preview):
    def features(self, state, points, identity):
        # The same output may receive different relative SR features once the
        # first-stage anchor changes. Scope the old cache by both inputs.
        if not hasattr(state, "anchor_id"):
            state.anchor_id = digest(get_grid(state.anchor))
        return super().features(state, points, state.anchor_id + "_" + identity)


def state_for(model, corpus, name, q, seed):
    env = corpus.environment(name)
    root, anchor, info = model.first_forward(env, q, Decisions(None, 0., 1., False))
    return corpus.state_from(name, q, seed, root, anchor), info


def fingerprint(row):
    actual = row["actual"]
    return dict(grid=digest(get_grid(row)), x2=sha256(actual["low"]),
                side=[sha256(f) for f in actual["streams"]],
                recon=sha256(actual["decoded_path"]), counts=signature(row)["counts"],
                bits=row["bits"], d1=row["d1_psnr"], d2=row["d2_psnr"])


def reference_path(name, q):
    if "/" in name:
        group = name.split("/")[0]
        return REFERENCE / f"final_{group}/points" / name / str(q) / "network"
    return REFERENCE / "final_allseries/points" / name / str(q) / "network"


@torch.no_grad()
def result_row(corpus, preview, model, name, q, seed, verify=False, fresh=False):
    state, stage1 = state_for(model, corpus, name, q, seed)
    options, choice = model.second_forward(corpus, preview, state)
    stage_check = {}
    if verify:
        env = corpus.environment(name)
        root, pool, selected = model.foundation.setup(env, q)
        shortlist = []
        if pool is not None and q in SUPPORTED:
            view = ViewFeatures(pool, selected)
            try:
                shortlist = view.shortlist(model.selector.actor)
            finally:
                view.close()
            selected, _ = model.selector.choose(pool, selected)
        reference = execute(env, snapshot(env), selected)
        old_base = corpus.base(name, q)
        stage_check.update(
            root_forward=fingerprint(root) == fingerprint(state.root),
            first_forward=fingerprint(reference) == fingerprint(state.anchor),
            first_shortlist=json_safe(shortlist) == json_safe(stage1["shortlist"]),
            root_published=fingerprint(old_base["root"]) == fingerprint(state.root),
            first_published=fingerprint(old_base["anchor"]) == fingerprint(state.anchor),
        )
        if stage_check["first_published"] and stage_check["root_published"]:
            # A read-only old Route10 state is only used on the verification arm.
            old_state = State(name, state.record, q, old_base, state.gt, seed)
            old_options = candidates(corpus, preview, old_state, model.second["actor"])
            stage_check["stage2_options"] = [
                (v["id"], v["plan"], v["probability"]) for v in old_options
            ] == [(v["id"], v["plan"], v["probability"]) for v in options]
    final, _, _ = (
        corpus.measure(state, choice["points"], choice["features"])
        if choice else corpus.measure(state, None, None)
    )
    # Candidate arrays above are virtual Codec previews. Only the selected
    # original-input Plan determines this output array.
    output_plan=(state.actions().compiled[hashlib.sha256(choice['points'].tobytes()).hexdigest()]
                 if choice else state.first_plan)
    output_points=output_plan.apply(state.original)
    if not np.array_equal(output_points,get_grid(final)):
        raise RuntimeError('Selected original-input Plan does not match the Codec input')
    if fresh:
        env = corpus.environment(name)
        env.v = q
        dest = corpus.root / "fresh_actual" / state.record["entry"]["source_sha256"] / str(q)
        dest = dest / digest(get_grid(final))
        dest.mkdir(parents=True, exist_ok=True)
        final = env._encode_one(get_grid(final), dest)
    checked = {}
    current = choice["id"] if choice else "Keep"
    if verify:
        old = reference_path(name, q)
        r = json.loads((old / "result.json").read_text())["row"]
        p = json.loads((old / "chosen.json").read_text())
        before, after = fingerprint(r), fingerprint(final)
        checked = {key: after[key] == before[key] for key in before}
        checked["chosen"] = p["id"] == current
        checked.update(stage_check)
    return dict(row=final, root=state.root, anchor=state.anchor, first=stage1,
                final_plan=dict(remove=output_plan.remove.tolist(),add=output_plan.add.tolist()),
                output_plan_applications=1,
                intermediate_native_previews_retained=True,
                options=[dict(id=o["id"], plan=o["plan"],
                              scores=model.second["scorer"](o["features"], o["x"]).tolist())
                         for o in options], chosen=current, checked=checked,
                **outcome(state, final))


from .validation_guard import preserve

@preserve
@torch.no_grad()
def evaluate(model, corpus, preview, out, names, seed, *, verify=False, fresh=False):
    summary = {}
    rows = []
    for name in names:
        base, anchors, finals = [], [], []
        for q in corpus.records[name]["entry"]["voxels"]:
            print(f"ROUTE12 EVAL {name} q={q:g}", flush=True)
            val = result_row(corpus, preview, model, name, q, seed, verify, fresh)
            base.append(next(r for r in corpus.native_curve(name) if r["voxel_size"] == q))
            anchors.append(val["anchor"])
            finals.append(val["row"])
            point = out / "points" / name / str(q) / "result.json"
            point.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(point, val)
            rows.append(dict(series=name, q=q, chosen=val["chosen"], bits=val["row"]["bits"],
                             d1=val["row"]["d1_psnr"], d2=val["row"]["d2_psnr"],
                             equality=val["checked"]))
            save_csv(out / "rd_points.csv", rows)
        summary[name] = dict(anchor=curves(base, anchors), full=curves(base, finals))
    valid = [pair(r["full"], "akima") for r in summary.values()]
    scores = np.mean(valid, axis=0).tolist() if valid and all(v is not None for v in valid) else None
    info = dict(series=summary, strict_mean=scores,
                checked_points=sum(bool(r["equality"]) for r in rows),
                equal_points=sum(bool(r["equality"]) and all(r["equality"].values()) for r in rows))
    atomic_json(out / "summary.json", info)
    return info


def checkpoint(path, cfg, models, opts, rng, saved):
    tmp = path.with_suffix(".tmp")
    payload=dict(saved)
    if cfg.get('storage_version',1)>=2:
        from .joint_storage import event_file
        refs=saved.setdefault('history_files',[])
        for row in saved['history'][len(refs):]:refs.append(event_file(path.parent,row))
        payload.pop('history',None);payload['history_files']=list(refs)
    torch.save(dict(config=cfg, model=models.state_dict(), optimizer={k: v.state_dict() for k,v in opts.items()},
                    rng=rng.get_state(), torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                    python_rng=random.getstate(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None, **payload), tmp)
    tmp.replace(path)


def train(args, cfg, model, corpus, preview, opts, rng, saved):
    root = corpus.root
    history = saved["history"]
    repair_log(root, history)
    if cfg.get('storage_version',1)>=2:
        from .joint_storage import rebuild_csv
        rebuild_csv(root/'training.csv',history)
    else:save_csv(root / "training.csv", history)
    target = args.episodes * cfg["steps"]
    if len(history) > target:
        raise ValueError("--episodes specifies the cumulative target")
    names = {n:r for n,r in corpus.groups["train"].items() if not cfg["series"] or n in cfg["series"]}
    if not names or (cfg["series"] and set(names) != set(cfg["series"])):
        raise ValueError("--series must select training data only")
    if not (root / "initial.pth").exists():
        checkpoint(root / "initial.pth", cfg, model, opts, rng, saved)
    def probe(step):
        if cfg.get('probe_every'):
            from .fixed_monitor import record as record_probe
            result=record_probe(root,model,corpus,preview,cfg,names,step)
            if result and step:
                initial=json.loads((root/'policy_probe/00000000.json').read_text())
                reference={(p['series'],p['seed']):p for p in initial['points']}
                no_worse=all(p[m]<=reference[(p['series'],p['seed'])][m]+1e-12
                    for p in result['points'] for m in ('d1_cost','d2_cost'))
                mark=root/'best_probe.json'
                previous=json.loads(mark.read_text())['measured_rd'] if mark.exists() else initial['measured_rd']
                if no_worse and result['measured_rd']<previous-1e-12:
                    checkpoint(root/'best_probe.pth',cfg,model,opts,rng,saved)
                    atomic_json(mark,dict(step=step,measured_rd=result['measured_rd'],
                        diagnostic_only=True,scope='fixed training states; not formal BD-rate best'))
    if not history:probe(0)

    def end_episode(step):
        episode = step // cfg["steps"]
        if saved.get('last_closed_episode',0)>=episode:return
        checkpoint(root / f"episode_{episode:04d}.pth", cfg, model, opts, rng, saved)
        save_csv(root / "episodes.csv", episodes(history, cfg["steps"], extra_metrics=METRICS))
        if cfg.get('probe_every') and episode % cfg['probe_every']==0:probe(step)
        if cfg["validate_every"] and episode % cfg["validate_every"] == 0:
            if any(v["step"] == step for v in saved["validation"]):
                render(root);saved['last_closed_episode']=episode
                checkpoint(root/'latest.pth',cfg,model,opts,rng,saved)
                return
            out = root / "validation" / f"{step:06d}"
            validation_started=time.perf_counter();validation_budget=corpus.budget.used
            val=evaluate(model,corpus,preview,out/'development',corpus.formal['development'],cfg['seed'])
            score=val['strict_mean']
            row=dict(step=step,dev_d1=score[0] if score else None,dev_d2=score[1] if score else None,validation_seconds=time.perf_counter()-validation_started,validation_actual_used=corpus.budget.used-validation_budget)
            saved['validation'].append(row);save_csv(root/'validation.csv',saved['validation'])
            previous=saved['best'] or cfg['formal'][2:]
            if score and all(a<=b+1e-10 for a,b in zip(score,previous)) and any(a<b-1e-10 for a,b in zip(score,previous)):
                saved['best']=score;checkpoint(root/'best.pth',cfg,model,opts,rng,saved)
            checkpoint(root / "latest.pth", cfg, model, opts, rng, saved)
        render(root)
        saved['last_closed_episode']=episode
        checkpoint(root/'latest.pth',cfg,model,opts,rng,saved)

    if not history and not cfg.get("skip_initial_evaluation"):
        evaluate(model,corpus,preview,root/"initial_development",corpus.formal["development"],cfg["seed"])
    if history and len(history) % cfg["steps"] == 0:
        end_episode(len(history))
    elapsed_before = sum(r["seconds"] for r in history)
    limit=min(target,args.max_updates) if args.max_updates is not None else target
    for step in range(len(history), limit):
        started = time.monotonic()
        name, q = task(names, step, cfg["seed"], cfg["widths"])
        key = f"{name}/{q}"
        selected_update=update
        if cfg.get("update_design")=="inherited":
            from .integrated_training import update as selected_update
        elif cfg.get("update_design")=="counterfactual":
            from .counterfactual import update as selected_update
        result = selected_update(model, opts, corpus, preview, name, q, cfg["seed"], cfg, rng,
                        saved["archive"].setdefault(key, {}), step)
        t = time.monotonic() - started
        event = dict(step=step+1, episode=step//cfg["steps"]+1, episodes=args.episodes,
                     episode_step=step%cfg["steps"]+1, episode_steps=cfg["steps"],
                     series=name, q=q, seconds=t, **result)
        event["optimizer_step_calls"]=result.get("optimizer_step_calls",len(opts))
        event["optimizer_calls_cumulative"]=(history[-1].get("optimizer_calls_cumulative",0) if history else 0)+event["optimizer_step_calls"]
        elapsed_before += t
        event.update(elapsed_seconds=elapsed_before,
                     eta_seconds=elapsed_before/(step+1)*(target-step-1))
        event = json_safe(event)
        json.dumps(event, allow_nan=False)
        history.append(event)
        tick=time.perf_counter()
        checkpoint(root / "latest.pth", cfg, model, opts, rng, saved)
        checkpoint_seconds=time.perf_counter()-tick
        if cfg.get('storage_version',1)>=2:
            from .joint_storage import append_csv
            light={k:v for k,v in event.items() if not isinstance(v,(dict,list))}
            record(root,light)
            append_csv(root/'training.csv',event)
            from .joint_storage import compact
            history[-1]=compact(event)
        else:
            record(root,event);save_csv(root/'training.csv',history)
        with (root/'io_profile.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=step+1,checkpoint_seconds=checkpoint_seconds,total_io_seconds=time.perf_counter()-tick))+'\n')
        if (step+1) % cfg["steps"] == 0:
            end_episode(step+1)


def render(root):
    from .joint_monitor import render as safe_render
    safe_render(root)


def names_for(args, corpus):
    if args.group in corpus.formal:
        names = corpus.formal[args.group]
    else:
        names = list(corpus.groups[args.group])
    if args.series:
        selected = [n for n in names if n in args.series or n.split("/")[-1] in args.series]
        if len(selected) != len(set(args.series)):
            raise ValueError("Requested series does not belong to the requested split")
        return selected
    return names


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-fixed-observation",action="store_true",help="Exact run-local memoization of frozen 42 outputs; trainable decisions remain live")
    p.add_argument("--legacy-joint-io",action="store_true",help="Diagnostic legacy history serialization comparison")
    p.add_argument("--input",type=Path,help="Unregistered PLY, infer mode only")
    p.add_argument("--peak",type=float,default=1023.)
    p.add_argument("--joint-boundaries", type=float,nargs=2,default=(.2,.4))
    p.add_argument("--joint-core-after",type=float,default=.1)
    p.add_argument("--joint-second-kl",type=float,default=.02)
    p.add_argument("--skip-initial-evaluation",action="store_true",help="Diagnostic only; formal runs evaluate initial development")
    p.add_argument("--mode", choices=("train", "evaluate", "infer", "plot", "probe"), default="train")
    p.add_argument("--run-root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--log-root", type=Path, default=Path("/data/maejima/log"))
    p.add_argument("--reuse-run", type=Path, action="append", default=[])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--steps-per-episode", type=int, default=100)
    p.add_argument("--schedule-steps", type=int)
    p.add_argument("--max-updates",type=int)
    p.add_argument("--learn", choices=("none", "first", "second", "joint"), default="joint")
    p.add_argument("--seed", type=int, default=247)
    p.add_argument("--first-lr", type=float, default=0.00001)
    p.add_argument("--first-credit", choices=("anchored", "legacy"), default="anchored")
    p.add_argument("--second-lr", type=float, default=0.0001)
    p.add_argument("--exploration", type=float, default=.45)
    p.add_argument("--exploration-mode",choices=("conditional","stage"),default="stage")
    p.add_argument("--intermediate-quality", choices=("deferred", "full"), default="deferred")
    p.add_argument("--pipeline", choices=("shared", "legacy"), default="shared")
    p.add_argument("--curriculum", choices=("route10", "inherited"), default="route10")
    p.add_argument("--replay", type=float, default=.04)
    p.add_argument("--root-anchor", type=float, default=.1)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--validate-every", type=int, default=1)
    p.add_argument("--second-baseline",choices=("state","anchor"),default="anchor")
    p.add_argument("--credit-estimator",choices=("sampled","expected"),default="sampled")
    p.add_argument("--basic-weight", type=float, choices=(0., .25, .5, .75), default=0.)
    p.add_argument("--clip-mode", choices=("module","stage"), default="module")
    p.add_argument("--freeze-observer", action="store_true")
    p.add_argument("--update-design",choices=("shared","inherited","counterfactual"),default="shared")
    p.add_argument("--cf-branches",type=int,choices=(2,3,4),default=3)
    p.add_argument("--cf-learn",choices=("actor","scorer","joint"),default="joint")
    p.add_argument("--cf-kl",type=float,default=.02)
    p.add_argument("--cf-temperature",type=float,default=1.)
    p.add_argument("--cf-adapter",action='store_true')
    p.add_argument("--cf-core-trainable",action='store_true')
    p.add_argument("--cf-isolated-heads",action='store_true')
    p.add_argument("--cf-estimator",choices=('expected','sampled'),default='expected')
    p.add_argument("--cf-basis",choices=('raw','trunk'),default='raw')
    p.add_argument("--cf-width-support",action='store_true',help='Apply residual only at saved training widths')
    p.add_argument("--cf-greedy-teacher",action='store_true',help='Explore executed proposals while teaching on an inference-consistent prefix')
    p.add_argument("--behavior-pg",type=float,default=0.,help='On-policy RD gradient for the actual sampled proposal set (stage exploration only)')
    p.add_argument("--cf-greedy-prefix",action='store_true')
    p.add_argument("--cf-sampled-prefix",dest='cf_greedy_prefix',action='store_false')
    p.set_defaults(cf_greedy_prefix=False)
    p.add_argument("--schedule-profile",choices=('legacy','half'),default='legacy')
    p.add_argument("--exploration-settle",type=float,default=.5)
    p.add_argument("--epsilon-floor",type=float,default=.08)
    p.add_argument("--lock-first-exploration",action='store_true')
    p.add_argument("--explore-first",dest='lock_first_exploration',action='store_false')
    p.set_defaults(lock_first_exploration=False)
    p.add_argument("--probe-every",type=int,default=0,help='Fixed Actual monitor interval in Episodes; 0 disables')
    p.add_argument("--probe-width",type=float,default=3.)
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--cpu-diagnostic", action="store_true")
    p.add_argument("--observer-every", type=int, default=0)
    p.add_argument("--observer-lr-scale", type=float, default=.1)
    p.add_argument("--budget", type=int)
    p.add_argument("--train-widths", type=float, nargs="+", default=(1.75, 2.25, 3.))
    p.add_argument("--series", nargs="+")
    p.add_argument("--group", choices=("internal", "fixed", "development", "train", "calibration"),
                   default="internal")
    p.add_argument("--width", type=float, default=3.)
    p.add_argument("--verify-initial", action="store_true")
    p.add_argument("--fresh-final", action="store_true")
    p.add_argument("--probe-seeds", nargs="+", type=int, default=(247, 248))
    args = p.parse_args(argv)
    if args.input and (args.mode!="infer" or not args.input.is_file()):p.error("--input requires infer and an existing PLY")
    if not 0<=args.joint_core_after<=args.joint_boundaries[0]<args.joint_boundaries[1]<1:p.error("Require 0 <= core-after <= first boundary < second boundary < 1")
    if args.observer_every or args.pipeline!="shared" or args.update_design!="shared":p.error("Staged joint requires fixed observer and shared updater")
    if args.max_updates is not None and args.max_updates<1:p.error("--max-updates must be positive")
    if args.cpu_diagnostic and args.cache_only:p.error("Choose one backend")
    if args.cpu_diagnostic and args.mode=="train" and args.validate_every:p.error("CPU diagnostic training requires --validate-every 0; do not compare to hybrid formal thresholds")
    if args.cpu_diagnostic and args.group in ("fixed","development"):p.error("CPU diagnostic cannot certify hybrid formal Validation")
    if (min(args.episodes, args.steps_per_episode, args.schedule_steps or 1) < 1
            or min(args.validate_every, args.observer_every) < 0 or not np.isfinite(args.exploration)
            or not 0 < args.observer_lr_scale <= 1
            or not np.isfinite(args.root_anchor) or args.root_anchor < 0
            or not 0 <= args.exploration < 1 or not np.isfinite(args.replay) or args.replay < 0
            or any(not np.isfinite(v) or v <= 0 for v in (args.first_lr, args.second_lr, args.clip))):
        p.error("Invalid learning/schedule settings")
    if (not set(args.train_widths) <= set(WIDTHS)
            or (args.learn == "second" and min(args.train_widths) < 1.75)):
        p.error("The second stage has no trainable decisions below 1.75")
    if args.mode in ("evaluate", "infer", "probe") and not args.output:
        p.error("--output is required")
    if args.mode == "plot" and not args.run_root:
        p.error("--run-root is required for plot")
    if args.resume and (args.mode != "train" or not args.run_root or args.checkpoint):
        p.error("--resume requires --run-root and uses its latest checkpoint")
    if args.mode == "train" and args.checkpoint:
        p.error("A new training run is initialized from the protected Route10 weights")
    if args.run_root is None:
        now = datetime.now(JST)
        parent = args.log_root / now.strftime("%Y%m%d/MyNetwork_train/SparsePCGC")
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=now.strftime("%H%M%S") + "_route12_", dir=parent))
    else:
        root = args.run_root.resolve()
    if args.resume and not (root / "config.json").is_file():
        p.error("Missing saved run configuration")
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(root):
        config_path = root / "config.json"
        if args.mode == "plot":
            plotting=root
            if args.output:
                plotting=args.output.resolve()
                if plotting==root:p.error("--output must be an independent folder")
                plotting.mkdir(parents=True,exist_ok=True)
                for filename in ("training.csv","episodes.csv","validation.csv","config.json"):
                    if (root/filename).is_file():shutil.copy2(root/filename,plotting/filename)
            elif not config_path.is_file() or json.loads(config_path.read_text()).get("schema")!=SCHEMA:
                p.error("Plotting a legacy run requires an independent --output")
            else:publish(root,args.log_root)
            return render(plotting)
        read_checkpoint = args.checkpoint
        if args.resume:
            read_checkpoint = root / "latest.pth"
            if not read_checkpoint.is_file():
                read_checkpoint = root / "initial.pth"
        elif args.mode != "train" and not read_checkpoint and (root / "latest.pth").exists():
            read_checkpoint = root / "latest.pth"
        data = torch.load(read_checkpoint, map_location="cpu") if read_checkpoint else None
        if data and 'history' not in data:
            from .joint_storage import load_history
            data['history']=load_history(read_checkpoint.parent,data.get('history_files',[]))
            if args.mode=='train':
                from .joint_storage import compact
                data['history']=[compact(r) for r in data['history']]
        if args.resume and data and data.get('evaluation_only'):
            p.error('Diagnostic weight-swap checkpoint is evaluation-only')
        if data and data.get("config", {}).get("schema") != SCHEMA:
            p.error("This checkpoint is not an inherited Route12 checkpoint")
        if args.verify_initial and data and data["history"]:
            p.error("--verify-initial requires update zero")
        if config_path.exists():
            cfg = json.loads(config_path.read_text())
            if cfg.get("schema") != SCHEMA or (data and data["config"] != cfg):
                p.error("Checkpoint and run configuration differ")
            if not args.resume and args.mode == "train":
                p.error("Use --resume or a new run directory")
        elif data:
            cfg = data["config"]
            atomic_json(config_path, cfg)
        else:
            reference = json.loads((ORIGINAL.parent / "manifest.json").read_text())
            formal = [v for group in ("fixed", "development")
                      for v in reference["evaluations"][group]["strict_mean_akima"]]
            cfg = dict(cache_fixed_observation=args.cache_fixed_observation,joint_control_version=2,monitor_version=2,storage_version=1 if args.legacy_joint_io else 2,cf_adapter=True,cf_isolated_heads=True,cf_basis='trunk',cf_core_trainable=True,joint_boundaries=list(args.joint_boundaries),joint_core_after=args.joint_core_after,joint_second_kl=args.joint_second_kl,skip_initial_evaluation=args.skip_initial_evaluation,schema=SCHEMA,reuse_roots=[str(p.resolve()) for p in args.reuse_run], native_backend="cpu-diagnostic" if args.cpu_diagnostic else "hybrid", learn=args.learn, seed=args.seed,
                       pipeline=args.pipeline, curriculum=args.curriculum,
                       intermediate_quality=args.intermediate_quality,
                       steps=args.steps_per_episode, horizon=args.schedule_steps or args.episodes*args.steps_per_episode,
                       widths=list(args.train_widths), exploration=args.exploration,exploration_mode=args.exploration_mode, first_lr=args.first_lr,
                       first_credit=args.first_credit,
                       second_lr=args.second_lr, replay=args.replay, root_anchor=args.root_anchor,
                       clip=args.clip, series=args.series,
                       validate_every=args.validate_every, formal=formal,
                       observer_every=args.observer_every,
                       second_baseline=args.second_baseline,credit_estimator=args.credit_estimator,basic_weight=args.basic_weight,clip_mode=args.clip_mode,freeze_observer=args.freeze_observer,update_design=args.update_design,
                       observer_lr_scale=args.observer_lr_scale)
            if args.update_design=='counterfactual':
                if args.cf_kl<0 or not np.isfinite(args.cf_kl) or args.cf_temperature<=0 or not np.isfinite(args.cf_temperature):
                    p.error('Invalid counterfactual objective settings')
                if args.cf_isolated_heads and not args.cf_adapter:p.error('--cf-isolated-heads requires --cf-adapter')
                cfg.update(cf_branches=args.cf_branches,cf_learn=args.cf_learn,cf_kl=args.cf_kl,cf_temperature=args.cf_temperature,
                           cf_adapter=args.cf_adapter,cf_core_trainable=args.cf_core_trainable,cf_isolated_heads=args.cf_isolated_heads,cf_estimator=args.cf_estimator)
                if args.cf_basis!='raw':
                    if not(args.cf_adapter and args.cf_isolated_heads):p.error('trunk basis requires independent adapter heads')
                    cfg['cf_basis']=args.cf_basis
                if args.cf_width_support:
                    if not args.cf_adapter:p.error('--cf-width-support requires an adapter')
                    cfg['cf_width_support']=True
                if args.cf_greedy_teacher:
                    cfg['cf_greedy_teacher']=True
                if args.behavior_pg:
                    if args.behavior_pg<0 or not np.isfinite(args.behavior_pg) or args.exploration_mode!='stage':
                        p.error('behavior-pg requires a finite positive weight and stage exploration')
                    cfg['behavior_pg']=args.behavior_pg
                if args.schedule_profile=='half':
                    if not 0<args.exploration_settle<1 or not 0<=args.epsilon_floor<=args.exploration or args.probe_every<0 or args.probe_width not in WIDTHS:
                        p.error('Invalid half schedule settings')
                    cfg.update(schedule_profile='half',exploration_settle=args.exploration_settle,epsilon_floor=args.epsilon_floor,
                        lock_first_exploration=args.lock_first_exploration,probe_every=args.probe_every,probe_width=args.probe_width,
                        cf_greedy_prefix=args.cf_greedy_prefix)
            atomic_json(config_path, cfg)
        if (cfg.get("native_backend","hybrid")=="cpu-diagnostic")!=args.cpu_diagnostic:
            p.error("Resume/evaluate with the same --cpu-diagnostic backend")
        args.reuse_run=list(dict.fromkeys([Path(p) for p in cfg.get("reuse_roots",[])]+args.reuse_run))
        pinned = root / "route10_initial.pth"
        expected = json.loads((ORIGINAL.parent / "manifest.json").read_text())["sha256"]
        if not pinned.exists():
            tmp = pinned.with_suffix(".tmp")
            shutil.copyfile(ORIGINAL, tmp)
            tmp.chmod(0o444)
            tmp.replace(pinned)
        if sha256(pinned) != expected:
            raise ValueError("Protected Route10 checkpoint checksum mismatch")
        saved = dict(last_closed_episode=0,history=[], archive={}, validation=[], best=None, best_axes={"d1":None,"d2":None})
        rng = torch.Generator().manual_seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        random.seed(cfg["seed"])
        print(f"Route12 shared-two-proposal logs={root} checkpoint={root/'latest.pth'}", flush=True)
        print(json.dumps(cfg), flush=True)
        boundaries=(.2*cfg.get('exploration_settle',.5),.6*cfg.get('exploration_settle',.5),cfg.get('exploration_settle',.5)) if cfg.get('schedule_profile')=='half' else (.2,.5,.8)
        print(f"Phase starts (update)={[math.ceil(max(1,cfg['horizon']-1)*r)+1 for r in boundaries]} "
              f"target_updates={args.episodes*cfg['steps']}", flush=True)
        if args.mode == "train" and cfg["horizon"]*.2 >= args.episodes*cfg["steps"]:
            print("The requested target ends in Phase 1. Set --schedule-steps at new-run startup "
                  "to match the intended full training length.", flush=True)
        print(f"Route12 dated log={publish(root, args.log_root)}", flush=True)
        planned_budget=5*args.episodes*cfg['steps']+256
        if cfg.get('schedule_profile')=='half':
            probes=1+args.episodes//max(1,cfg.get('probe_every',0)) if cfg.get('probe_every') else 0
            validations=args.episodes//cfg['validate_every'] if cfg['validate_every'] else 0
            planned_budget=8*args.episodes*cfg['steps']+18*probes+432*validations+512
        budget = args.budget if args.budget is not None else planned_budget
        if args.cache_only:
            from .cache_only import factory
            from experiments.route10.data import Corpus as BaseCorpus
            BaseCorpus.__init__.__kwdefaults__["worker_factory"] = factory
        CorpusType=Corpus
        if args.cpu_diagnostic:
            from .cpu_diagnostic import factory as cpu_factory, Corpus as CorpusType
            if cfg.get('update_design')=='counterfactual':
                from .counterfactual_input import Corpus as CorpusType
            from experiments.route10.data import Corpus as BaseCorpus
            BaseCorpus.__init__.__kwdefaults__["worker_factory"] = cpu_factory
        if cfg.get('cache_fixed_observation'):
            from .joint_fixed_cache import cached_corpus
            CorpusType=cached_corpus(CorpusType)
        corpus = CorpusType(root, budget, args.reuse_run)
        corpus.envs.keep = 3
        preview = AnchorPreview(root)
        if args.cpu_diagnostic:
            from .cpu_diagnostic import Preview as CPUPreview
            preview=CPUPreview(root,corpus)
        if args.cache_only:
            from .cache_only import Preview as CachedPreview
            preview=CachedPreview(root,corpus,args.reuse_run)
            from .cache_only import guard
            guard(corpus)
        try:
            learn_observer = cfg.get("observer_every", 0) > 0
            model = Models(corpus, torch.load(pinned, map_location="cpu"), learn_observer)
            if cfg.get('cf_adapter'):
                from .adaptive_actor import AdaptiveActor
                if cfg.get('cf_isolated_heads'):
                    from .adaptive_actor import IsolatedActor as AdaptiveActor
                if cfg.get('cf_basis')=='trunk':
                    from .adaptive_actor import ContextActor as AdaptiveActor
                model.second['actor']=AdaptiveActor.inherit(model.second['actor'],cfg.get('cf_core_trainable',False))
                if cfg.get('cf_width_support'):
                    model.second['actor'].support_widths=tuple(cfg['widths'])
            if cfg.get('update_design')=='counterfactual':
                corpus.cf_initial_actor={k:v.clone() for k,v in model.second['actor'].state_dict().items()}

            source_now={str(f.relative_to(Path(__file__).resolve().parents[2])):sha256(f) for f in Path(__file__).parent.glob("*.py") if f.name in ('joint_run.py','joint_entry.py','joint_training.py','joint_trace.py','joint_ply.py','joint_monitor.py','joint_control.py','joint_storage.py','joint_fixed_cache.py','shared_policy.py','first_planner.py','plan.py','planning_input.py')}
            source_file=root/'source_manifest.json'
            if args.resume and source_file.exists():
                previous=json.loads(source_file.read_text())
                if any(previous.get(k)!=v for k,v in source_now.items()):
                    raise ValueError('Training source differs from saved manifest; use an explicit independently audited migration, not silent resume')
            if not source_file.exists():
                for relative in source_now:
                    target=root/'source_snapshot'/relative
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if target.exists():raise FileExistsError(target)
                    shutil.copyfile(Path(__file__).resolve().parents[2]/relative,target)
                atomic_json(source_file,source_now)
            from .joint_trace import install
            install(model)
            import copy
            model.second["actor"]._joint_reference=(copy.deepcopy(model.second["actor"]).eval().requires_grad_(False),)
            initial_weights = (
                {k: v.clone() for k, v in model.state_dict().items()} if args.mode == "probe" else None
            )
            opts = {}
            for k in ("first", "second"):
                active = cfg["learn"] in (k, "joint")
                part = getattr(model, k)
                for name, mod in part.items():
                    if name != "observation":
                        mod.requires_grad_(active)
                    if k=='second' and name=='actor' and cfg.get('cf_adapter') and not cfg.get('cf_core_trainable'):
                        for pname,param in mod.named_parameters():param.requires_grad_(active and (pname=='delta' or pname.startswith('delta.')))
                    if k=='second' and cfg.get('update_design')=='counterfactual':
                        if (name=='scorer' and cfg.get('cf_learn')=='actor') or (name=='actor' and cfg.get('cf_learn')=='scorer'):
                            mod.requires_grad_(False)
                if k=="first":
                    part["root"].decision.requires_grad_(False)
                    part["root"].count.dual.requires_grad_(False)
                if active:
                    if "observation" in part and "observer_lr_scale" in cfg:
                        groups = [
                            dict(params=[p for name, mod in part.items() if name != "observation"
                                         for p in mod.parameters() if p.requires_grad]),
                            dict(params=[p for p in part["observation"].parameters() if p.requires_grad and not cfg["freeze_observer"]],
                                 lr_scale=cfg["observer_lr_scale"]),
                        ]
                    else:
                        groups = [p for p in part.parameters() if p.requires_grad]
                    opts[k] = torch.optim.AdamW(groups, lr=cfg[k+"_lr"], weight_decay=0.)
            if cfg.get('update_design')=='counterfactual':
                receipt={stage+'.'+name:dict(total=sum(p.numel() for p in mod.parameters()),
                    trainable=sum(p.numel() for p in mod.parameters() if p.requires_grad),structure=str(mod))
                    for stage in ('first','second') for name,mod in getattr(model,stage).items()}
                atomic_json(root/'learning_modules.json',dict(modules=receipt,initial_sha256=expected,
                    objective='measured finite-subset conditional RD'+(' + on-policy sampled-proposal RD' if cfg.get('behavior_pg') else ''),config=cfg))
                print('CF learning: measured RD; estimator='+cfg.get('cf_estimator','expected')+
                      '; inference=unchanged greedy two proposals; modules='+str({k:v['trainable'] for k,v in receipt.items()}),flush=True)
            if data:
                model.load_state_dict(data["model"], strict=True)
                for k,opt in opts.items():
                    opt.load_state_dict(data["optimizer"][k])
                saved = {k:data.get(k,v) for k,v in saved.items()}
                rng.set_state(data["rng"])
                torch.set_rng_state(data["torch_rng"])
                np.random.set_state(data["numpy_rng"])
                random.setstate(data["python_rng"])
                if data.get("cuda_rng") is not None:torch.cuda.set_rng_state_all(data["cuda_rng"])
                if learn_observer and any(row.get("observer_credit") for row in saved["history"]):
                    corpus.refresh_observer()
            if args.mode == "train":
                try:
                    saved['history_files']=data.get('history_files',[]) if data else []
                    train(args, cfg, model, corpus, preview, opts, rng, saved)
                    if len(saved["history"])>=args.episodes*cfg["steps"] and not cfg.get("skip_initial_evaluation"):
                        evaluate(model,corpus,preview,root/"final_development",corpus.formal["development"],cfg["seed"])
                except LimitReached as exc:
                    print(f"ROUTE12 PAUSE: {exc}. Resume with a larger --budget.", flush=True)
                    render(root)
                except BaseException as exc:
                    atomic_json(root/"interruption.json",
                                dict(error=repr(exc), completed=len(saved["history"])))
                    save_csv(root/"training.csv", saved["history"])
                    save_csv(root/"episodes.csv",
                             episodes(saved["history"], cfg["steps"], extra_metrics=METRICS))
                    render(root)
                    raise
            else:
                if args.input:
                    from .joint_ply import infer
                    return infer(corpus,preview,model,args.input,args.width,args.peak,args.output.resolve())
                out = args.output.resolve()
                out.mkdir(parents=True, exist_ok=True)
                names = names_for(args, corpus)
                request = dict(mode=args.mode, checkpoint=sha256(read_checkpoint or pinned),
                               names=names, verify=args.verify_initial, fresh=args.fresh_final)
                if args.mode in ("infer", "probe"):
                    request["width"] = args.width
                if args.mode == "probe":
                    request["probe_seeds"] = list(args.probe_seeds)
                meta = out / "request.json"
                if meta.exists() and json.loads(meta.read_text()) != request:
                    raise ValueError("Evaluation output already belongs to a different request")
                atomic_json(meta, request)
                if args.mode == "evaluate":
                    evaluate(model, corpus, preview, out, names, cfg["seed"],
                             verify=args.verify_initial, fresh=args.fresh_final)
                elif args.mode == "probe":
                    from .shared_probe import compare

                    compare(model, initial_weights, corpus, preview, names, [args.width],
                            args.probe_seeds, out / "probe.json", cfg)
                else:
                    if len(names) != 1 or args.width not in corpus.records[names[0]]["entry"]["voxels"]:
                        p.error("Select exactly one registered series and one valid --width")
                    with torch.no_grad():
                        result = result_row(corpus, preview, model, names[0], args.width, cfg["seed"],
                                            args.verify_initial, args.fresh_final)
                    atomic_json(out / "result.json", result)
                    export_inference(out, result)
        finally:
            preview.close()
            corpus.close()


if __name__ == "__main__":
    main()
