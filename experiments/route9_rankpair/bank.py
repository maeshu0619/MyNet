"""訓練分割だけで旧採択Planと新しい合法候補のActual差を測る。"""
import argparse
import os
from pathlib import Path
import time

import torch

from experiments.route9_actor.probe import measured
from experiments.route9_integrated.learning import key
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_retention.policy import action, distribution, rank_indices
from experiments.route9_retention.run import CASES, CACHES, LOG, planner_for, read_checkpoint
from utils.bdrate.io import sha256

RETENTION = LOG / "route9_retention_20261214"
SOURCES = [
    *CACHES,
    *(RETENTION / path for path in (
        "paired", "diagnostic", "calibration_diagnostic", "calibrated", "pg",
    )),
]
REFERENCE = RETENTION / "paired/steps/000000.pth"
HOLDOUT = (
    ("8i_soldier_soldier_vox10_0611_713632ad", 2.25),
    ("8i_longdress_longdress_vox10_1251_977114fd", 1.5),
    ("8i_loot_loot_vox10_1075_2f11215f", 1.75),
    ("8i_redandblack_redandblack_vox10_1650_ad13fd7e", 1.25),
)
SEEDS = (317, 911)


def reference(run, f):
    data = read_checkpoint(REFERENCE)
    return planner_for(run, f, data["config"], data)[0]


def context(view, ref):
    slate, fixed, old_actor = ref.reference_rows(view)
    x = view.vectors(slate)
    predicted, scores = ref.values(x)
    selected = rank_indices(scores)[0] if len(slate) else None
    if selected is not None and float(scores[selected]) <= 0.04:
        selected = None
    incumbent = slate[selected] if selected is not None else view.anchor
    actual_items, features, _ = ref.pool(view, view.anchor, old_actor, 3)
    pool = list(actual_items)
    # 旧固定候補も採点器の分布差を測る対照へ含める。
    present = {a.fingerprint for a in pool}
    from experiments.route9_retention.policy import features as encode
    extra = [action(view.anchor, r) for r in fixed if key(r) not in present]
    if extra:
        features = torch.cat((features, encode(view, view.anchor, extra)))
        pool.extend(extra)
    inc_feat = encode(view, view.anchor, [action(view.anchor, incumbent)])[0] if selected is not None else features.new_zeros(features.shape[1])
    prediction, logits = ref.values(features[:, :ref.model.width])
    prior = predicted[selected] if selected is not None else prediction.new_zeros(2)
    return dict(
        incumbent=incumbent, incumbent_key=key(incumbent), incumbent_features=inc_feat,
        incumbent_prediction=prior, slate=slate, old_actor=old_actor,
        pool=pool, features=features, prediction=prediction, logits=logits,
        legal_count=len(actual_items), selected=selected,
    )


def task_record(condition, group, f, envs, ref):
    frame, q = condition
    env = envs.get(next(r for r in f.groups["train"] if r["entry"]["id"] == frame))
    view, base, _ = env.training_view(f, q)
    _, _, _, state = env.prepared
    c = context(view, ref)
    pool, legal_count = c["pool"], c["legal_count"]
    old_keys = {key(r) for r in c["slate"]}
    novel = [i for i in rank_indices(c["logits"][:legal_count])
             if pool[i].fingerprint not in old_keys]
    targets = set(novel[:2])
    if legal_count:
        dist = distribution(c["logits"][:legal_count], 0.135)
        for seed in SEEDS:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                targets.update(int(dist.sample()) for _ in range(2))
    targets.update(i for i, a in enumerate(pool) if a.fingerprint in old_keys)
    # 同じ編集量のWhere差を実際に測る対照を一つ加える。
    if novel:
        top = pool[novel[0]]
        peer = next((i for i in novel[2:] if pool[i].family == top.family
                     and pool[i].amount == top.amount and pool[i].where != top.where), None)
        if peer is not None:
            targets.add(peer)
    known = {key(view.anchor): base}
    inc_rd, inc_gain, inc_axes = measured(env, state, base, known, c["incumbent"])
    obs = {}
    for i in sorted(targets):
        item = pool[i]
        rd, gain, axes = measured(env, state, base, known, item.plan)
        obs[i] = dict(
            gain=gain, axes=axes,
            delta=None if axes is None or inc_axes is None else [a-b for a,b in zip(axes,inc_axes)],
            bits=rd["bits"], d1=rd["d1_psnr"], d2=rd["d2_psnr"],
        )
    return dict(
        group=group, frame=frame, voxel=q, source_hash=env.entry["source_sha256"],
        source=c["incumbent_key"], old_keys=sorted(old_keys),
        old_actor=[key(r) for r in c["old_actor"]], old_top=c["selected"],
        old_gain=inc_gain, old_axes=inc_axes, old_bits=inc_rd["bits"],
        keys=[a.fingerprint for a in pool],
        geometry=[dict(where=a.where,amount=a.amount,x0=a.x0_changed,family=a.family) for a in pool],
        legal_count=legal_count, x=c["features"], incumbent_x=c["incumbent_features"],
        incumbent_prediction=c["incumbent_prediction"], prediction=c["prediction"],
        logits=c["logits"], obs=obs,
    )


def collect(run, limit):
    f = Foundation(run)
    ref = reference(run, f)
    w = worker_for(run / f"native_{time.time_ns()}")
    budget = Budget(run / "bank_actual.json", limit)
    envs = Environments(run, w, budget, SOURCES)
    try:
        for group, cases in (("fit", CASES), ("holdout", HOLDOUT)):
            for i, condition in enumerate(cases):
                path = run / group / f"{i}.pth"
                if not path.exists():
                    path.parent.mkdir(exist_ok=True)
                    content = task_record(condition, group, f, envs, ref)
                    temp = path.with_suffix(".tmp")
                    torch.save(content,temp)
                    temp.replace(path)
                else:
                    content = torch.load(path,map_location="cpu")
                print(group, condition, len(content["keys"]), len(content["obs"]), budget.used, sha256(path)[:12], flush=True)
    finally:
        envs.close()
        w.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--actual-budget",type=int,default=80)
    a = p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB","6144")
    with lock(a.run), torch.no_grad():
        collect(a.run,a.actual_budget)


if __name__ == "__main__":
    main()
