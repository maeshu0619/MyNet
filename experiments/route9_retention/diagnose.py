"""Actorだけの固定seed Actual対照と、各候補枠の被覆診断。"""
import argparse
import os
from collections import Counter
from pathlib import Path
from statistics import mean, median
import time

import torch

from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.run import atomic_json
from experiments.route9_actor.probe import measured, SETTINGS
from experiments.route9_integrated.learning import key
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.study import execute, snapshot
from experiments.route9_selector.evaluate import Selector
from experiments.route9_stability.proposal import Proposer
from utils.bdrate.io import sha256

from .policy import action, distribution, rank_indices
from .run import AUDIT, CACHES, CASES, planner_for, read_checkpoint

HOLDOUT = (
    ("8i_soldier_soldier_vox10_0611_713632ad", 2.25),
    ("8i_longdress_longdress_vox10_1251_977114fd", 1.5),
)
SEEDS = (317, 911)


def fit_audit(view, baseline, state, models, warm, settings):
    known = {key(view.anchor): baseline}
    start = view.anchor
    slate0 = warm.shortlist(view)
    choices = {arm: m.shortlist(view) for arm, m in models.items()}
    draws = {}
    for arm, m in models.items():
        rows = []
        items, x, logits = m.pool(view, start, warm.reference_rows(view)[2], 3)
        _, prior = m.values(x[:, :m.model.width]) if len(items) else (None, logits)
        ordering = {items[j].fingerprint: i+1 for i,j in enumerate(rank_indices(logits))}
        prior_rank = {items[j].fingerprint: i+1 for i,j in enumerate(rank_indices(prior))}
        dist = distribution(logits, settings["epsilon"]) if len(items) else None
        for seed in SEEDS:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                for draw in range(2):
                    if arm == "reference":
                        plan, _, audit = m.reference.propose(view, start, settings)
                        if not audit["realized"]:
                            continue
                        p = action(start, plan)
                        where = tuple(audit["where"]) in p.where if audit.get("where") else None
                        amount = audit.get("actual_amount", 0) == audit["amount"]
                    else:
                        if dist is None:
                            continue
                        j = int(dist.sample())
                        p = items[j]
                        plan = p.plan
                        where = amount = True
                    rows.append((plan, seed, draw, where, amount, p, ordering.get(p.fingerprint), prior_rank.get(p.fingerprint)))

        draws[arm] = rows
    # すべての候補集合を確定してからActualを測る。
    output = {}
    expected_keys = {key(x) for x in slate0}
    positive = set()
    for plan in slate0:
        _, reward, _ = measured(view.env, state, baseline, known, plan)
        if reward is not None and reward > 0:
            positive.add(key(plan))

    for arm, m in models.items():
        deployed = choices[arm]
        keep = {key(p) for p in deployed}
        rows = []
        for plan, seed, draw, where, amount, p, student_rank, frozen_rank in draws[arm]:
            rd, reward, axes = measured(view.env, state, baseline, known, plan)
            rows.append(dict(seed=seed, draw=draw, key=p.fingerprint, where_exact=where, amount_exact=amount,
                             family=p.family, amount=p.amount, where=p.where, bits=rd["bits"],
                             reward=reward, axes=axes, novel=p.fingerprint not in expected_keys,
                             student_rank=student_rank, frozen_rank=frozen_rank))
        choices_rd, draws_rd = [], rows
        for plan in deployed:
            rd, reward, axes = measured(view.env, state, baseline, known, plan)
            choices_rd.append(dict(key=key(plan), family=plan.get("proposal"), reward=reward, axes=axes,
                                   bits=rd["bits"], d1=rd["d1_psnr"], d2=rd["d2_psnr"],
                                   novel=key(plan) not in expected_keys))
        legacy = set(key(p) for p in warm.reference_rows(view)[1])
        output[arm] = dict(sampling=draws_rd, shortlist=choices_rd, reference_positive=len(positive),
                           retained=len(positive & keep), actor_slots=sum(key(x) not in legacy for x in deployed))
    return output


def stats(data, label):
    final = {}
    arms = data[0]
    for arm in arms:
        states = [row[arm] for row in data]
        select = [d for x in states for d in x[label]]
        valid = [r for r in select if r["reward"] is not None]
        scores = [r["reward"] for r in valid]
        pos = [r for r in valid if r["reward"] > 0]
        where = [r["where_exact"] for r in select if r.get("where_exact") is not None]
        final[arm] = dict(
            n=len(select), valid=len(valid), positive=len(pos), novel_positive=sum(r["novel"] for r in pos),
            mean=mean(scores) if scores else None, median=median(scores) if scores else None,
            best=max(scores,default=None), retained=sum(r["retained"] for r in states),
            reference_positive=sum(r["reference_positive"] for r in states),
            where_exact=sum(where), where_total=len(where),
            amount_exact=sum(r.get("amount_exact", False) for r in select),
            distinct=sum(len({r["key"] for r in x[label]}) for x in states),
            families=dict(Counter(r["family"] for r in select)),
        )
    return final


@torch.no_grad()
def drift(f, envs, output):
    cases = (("fixed", "1195", 1.75), ("fixed", "0731", 1.5),
             ("development", "1152", 1.25))
    settings = dict(SETTINGS, epsilon=0.0, temperature=1.0, archive_local=True)
    actors = {}
    for step in (64, 96, 128):
        p = torch.load(AUDIT/"protected_originals/steps"/f"{step:06d}.pth", map_location="cpu")
        assert p["bundle"] == f.bundle
        actor = Proposer().eval()
        actor.load_state_dict(p["actor"], strict=True)
        actors[step] = actor
    result = []
    for group, token, q in cases:
        record = next(r for r in f.groups[group] if token in r["entry"]["id"])
        frame = record["entry"]["id"]
        env = envs.get(record)
        view, _, _ = env.training_view(f, q)
        measured = read_json(AUDIT/"matrix"/group/frame/f"q_{q}.json")
        target = measured["selections"]["A64_S64"]["selected_key"]
        rows = {}
        for step, actor in actors.items():
            labels = []
            for rank in range(7):
                plan, _, a = actor.propose(view, view.anchor, settings, rank)
                labels.append(dict(rank=rank, key=key(plan), family=a["family"],
                                   where=a.get("where"), amount=a.get("amount"),
                                   p_family=a.get("p_family"), p_where=a.get("p_where"),
                                   p_amount=a.get("p_amount"), same=key(plan)==target))
            rows[step] = dict(raw=labels, shortlist=[key(x) for x in view.shortlist(actor)])
        result.append(dict(group=group, frame=frame, q=q, target=target, old_actor=rows))
    atomic_json(output/"drift.json",result)


@torch.no_grad()
def run(a, f):
    models = {}
    cp0 = read_checkpoint(a.reference)
    warm, _ = planner_for(a.run, f, cp0["config"], cp0)
    models["reference"] = warm
    for param in a.arm:
        name, raw = param.split("=", 1)
        cp = read_checkpoint(raw)
        cfg = dict(cp["config"], keep_reference=not name.endswith("_pure"))
        models[name], _ = planner_for(a.run, f, cfg, cp)
        # 学習前の合法候補生成を独立因子として測る。
        models[name].updates = max(1, models[name].updates)
    worker = worker_for(a.run / f"native_{time.time_ns()}")
    budget = Budget(a.run / "budget.json", a.actual_budget)
    envs = Environments(a.run, worker, budget, [*CACHES, *a.cache_from])
    actual = []
    try:
        roster = {r["entry"]["id"]: r for r in f.groups["train"]}
        if a.drift:
            drift(f,envs,a.run)
            return
        if a.verify_zero:
            folder = AUDIT/"protected_originals"/"validation"/"d1e9e9f80f8eb9e1"
            case = next(r for r in f.groups["fixed"] if "1195" in r["entry"]["id"])
            q = 1.75
            env = envs.get(case)
            _, pool, anchor = f.setup(env, q)
            legacy = Selector(AUDIT/"protected_originals/exports"/cp0["reference"]/"selector.pth", f)
            old, previous = legacy.choose(pool, anchor)
            new, current = warm.choose(pool, anchor)
            assert key(old) == key(new) and previous == current
            stored = read_json(folder/"fixed"/case["entry"]["id"]/f"q_{q}.json")
            assert previous["index"] is not None
            state = snapshot(env)
            env.encode = FastEnvironment.encode.__get__(env, FastEnvironment)
            rd = execute(env, state, new)
            old = stored["final"]
            assert all(rd[k] == old[k] for k in ("bits","d1_psnr","d2_psnr","n0","n1","n2"))
            hashes = dict()
            for k,old_path,new_path in zip(("main","side","decoded"),
                     [*old["actual"]["streams"],old["actual"]["decoded_path"]],
                     [*rd["actual"]["streams"],rd["actual"]["decoded_path"]]):
                assert sha256(old_path) == sha256(new_path)
                hashes[k] = sha256(new_path)
            atomic_json(a.run/"update0.json",dict(choice=previous["index"],bits=rd["bits"],
                                                d1=rd["d1_psnr"],d2=rd["d2_psnr"],hashes=hashes,
                                                native=rd["native_contract"]))
            return
        for i,(frame,q) in enumerate((*CASES[:2], *HOLDOUT)):
            dest = a.run/f"case_{i}.json"
            if not dest.exists():
                env = envs.get(roster[frame])
                view, base, _ = env.training_view(f,q)
                _, _, _, state = env.prepared
                data = fit_audit(view,base,state,models,warm,
                                 dict(SETTINGS, archive_local=True))
                atomic_json(dest,data)
                print("CASE",i,frame,q,budget.used,flush=True)
            actual.append(read_json(dest))
        summary = {name: {label: stats(rows,label) for label in ("sampling","shortlist")}
                   for name,rows in (("all",actual),("trained",actual[:2]),("holdout",actual[2:]))}
        atomic_json(a.run/"summary.json",dict(summary,actual=budget.used))
    finally:
        envs.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--arm",action="append",default=[])
    p.add_argument("--cache-from",type=Path,action="append",default=[])
    p.add_argument("--actual-budget", type=int, default=75)
    p.add_argument("--verify-zero",action="store_true")
    p.add_argument("--drift",action="store_true")
    a = p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB","6144")
    with lock(a.run):
        run(a,Foundation(a.run))


if __name__ == "__main__":
    main()
